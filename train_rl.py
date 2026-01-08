# ~/ancproject/train_rl.py
# Enhanced PPO Training with:
# - Curriculum Learning
# - Multi-Objective RL  
# - Frequency-Band RL
# - Contextual Bandit (noise-type conditioning)

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.distributions import Categorical
import argparse
import numpy as np

from models.model import TinyUNetSpec
from models.ppo_agent import PPOAgentEnhanced
from scripts.dataset import AudioPairDataset
from scripts.utils import snr

SR = 16000

# Aggressiveness levels for frequency band control (shared across bands)
AGGR_LIST = [0.8, 1.0, 1.3, 1.7, 2.0, 2.5, 3.0]
NUM_ACTIONS = len(AGGR_LIST)

# Frequency band boundaries (bin indices for n_fft=256)
# 0-500 Hz: bins 0-8, 500-2000 Hz: bins 8-32, 2000-8000 Hz: bins 32-129
FREQ_BANDS = [
    (0, 8),      # Low Frequency (0-500 Hz)
    (8, 32),     # Mid Frequency (500-2000 Hz)  
    (32, 129),   # High Frequency (2000-8000 Hz)
]

NOISE_TYPES = [
    "babble", "cafe", "cafeteria", "car", "kitchen", "living",
    "meeting", "metro", "restaurant", "ssn", "station", "traffic", "bus",
]

CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 '.,!?"
CHAR2IDX = {c: i + 1 for i, c in enumerate(CHARS)}


# ---------------------- Text Encoder ---------------------- #
class TextEncoder(nn.Module):
    """
    Encodes transcript text into a fixed-size vector using a GRU.
    Used to provide semantic context (e.g., spoken content) to the RL agent.
    """
    def __init__(self, vocab_size: int, emb_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(input_size=emb_dim, hidden_size=hidden_dim, batch_first=True)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            token_ids: (B, L) LongTensor of character indices.
        Returns:
            (B, hidden_dim) Tensor representing the final hidden state.
        """
        emb = self.emb(token_ids)
        _, h = self.gru(emb)
        return h.squeeze(0)


def encode_text_batch(text_list, device, max_len: int = 80) -> torch.Tensor:
    """Converts a list of text strings into a padded tensor of indices."""
    B = len(text_list)
    ids = torch.zeros(B, max_len, dtype=torch.long, device=device)
    for i, txt in enumerate(text_list):
        txt = (txt or "").lower()
        seq = [CHAR2IDX[ch] for ch in txt if ch in CHAR2IDX][:max_len]
        if seq:
            ids[i, :len(seq)] = torch.tensor(seq, device=device)
    return ids


# ---------------------- STFT helpers ---------------------- #
def stft_mag_phase_batch(x: torch.Tensor, n_fft: int = 256, hop: int = 128):
    """
    Computes STFT magnitude and phase.
    Args:
        x: (B, T) or (B, 1, T) Time-domain signal.
    Returns:
        mag: (B, F, T) Magnitude spectrogram.
        phase: (B, F, T) Phase variations.
        win: Window tensor used.
    """
    if x.dim() == 3:
        x = x.squeeze(1)
    win = torch.hann_window(n_fft, device=x.device)
    X = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                   window=win, return_complex=True, center=True)
    return X.abs(), torch.angle(X), win


def build_teacher(ckpt_path: str, device: str):
    """Loads the pre-trained supervised Tiny-U-Net (Teacher) model."""
    model = TinyUNetSpec(in_ch=1, base=16).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Handle nested state dicts if present
    state = ckpt.get("model", ckpt.get("state", ckpt))
    model.load_state_dict(state)
    model.eval()
    # Freeze teacher parameters
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_noise_features(noise_type, snr_db, device: str):
    """
    Constructs a feature vector conditioned on noise type and SNR.
    Used for Contextual Bandit formulation.
    """
    idx_list = []
    for nt in noise_type:
        nt_lower = nt.lower() if nt else ""
        if nt_lower in NOISE_TYPES:
            idx_list.append(NOISE_TYPES.index(nt_lower))
        else:
            idx_list.append(0)  # default/unknown
    noise_idx = torch.tensor(idx_list, device=device, dtype=torch.long)
    noise_onehot = F.one_hot(noise_idx, num_classes=len(NOISE_TYPES)).float()
    
    # Normalize SNR (assuming typical range 0-20 dB)
    snr_vals = torch.tensor([float(s) for s in snr_db], device=device).unsqueeze(1)
    snr_norm = snr_vals / 20.0
    
    return torch.cat([noise_onehot, snr_norm], dim=1)


def compute_audio_features(nmag: torch.Tensor) -> torch.Tensor:
    """Extracts a compact embedding from the magnitude spectrogram."""
    feat = nmag.unsqueeze(1)
    # Downsample to fixed size (16x16) to create a fixed-length vector
    feat_small = F.adaptive_avg_pool2d(feat, (16, 16))
    return feat_small.view(feat_small.size(0), -1)


# ---------------------- Curriculum Learning ---------------------- #
def get_curriculum_snr_threshold(epoch: int, total_epochs: int) -> float:
    """
    Determines the minimum SNR required for data samples at the current epoch.
    Strategy: Start with easy samples (high SNR), gradually introduce harder (low SNR) ones.
    """
    progress = epoch / total_epochs
    if progress < 0.3:
        return 10.0   # Easy: Only SNR >= 10 dB
    elif progress < 0.6:
        return 5.0    # Medium: SNR >= 5 dB
    elif progress < 0.8:
        return 0.0    # Hard: SNR >= 0 dB
    else:
        return -999.0  # All samples
    

def filter_batch_by_snr(noisy, clean, utt_id, transcript, noise_type, snr_db, min_snr: float):
    """Filters the current batch to exclude samples below the SNR threshold."""
    mask = torch.tensor([float(s) >= min_snr for s in snr_db])
    if mask.sum() == 0:
        return None  # Drop batch if all samples are too hard
    
    idx = mask.nonzero(as_tuple=True)[0]
    return (
        noisy[idx], clean[idx],
        [utt_id[i] for i in idx],
        [transcript[i] for i in idx],
        [noise_type[i] for i in idx],
        [snr_db[i] for i in idx],
    )


# ---------------------- Multi-Objective Reward ---------------------- #
def compute_reward(clean_i, noisy_i, out_i, snr_before, snr_after):
    """
    Calculates the reward for the RL agent based on multiple objectives:
    1. SNR Improvement: Validates noise reduction performance.
    2. Distortion Penalty: Penalizes modification of the clean speech component.
    """
    # Objective 1: SNR Gain
    snr_gain = snr_after - snr_before
    
    # Objective 2: Speech Distortion (L1 distance)
    # Ensures the output doesn't deviate too much from the ground truth clean signal
    distortion = torch.mean(torch.abs(out_i - clean_i)).item()
    
    # Weighted Sum
    alpha = 1.0   # Weight for SNR gain
    beta = 5.0    # Weight for distortion penalty (higher priority to preserve quality)
    
    reward = alpha * snr_gain - beta * distortion
    return reward


# ---------------------- Apply Frequency-Band Aggr ---------------------- #
def apply_frequency_band_aggr(mask_sup, actions_low, actions_mid, actions_high, device):
    """
    Applies band-specific aggressiveness factors to the supervised mask.
    The agent modifies the mask power-law: mask_final = mask_sup ^ aggressiveness
    
    Args:
        mask_sup: (B, F, T) Base mask from U-Net.
        actions_*: (B) Indices corresponding to AGGR_LIST values.
    """
    B, F, T = mask_sup.shape
    mask_final = mask_sup.clone()
    
    for i in range(B):
        aggr_low = AGGR_LIST[actions_low[i].item()]
        aggr_mid = AGGR_LIST[actions_mid[i].item()]
        aggr_high = AGGR_LIST[actions_high[i].item()]
        
        # Apply Low Band Aggressiveness
        mask_final[i, FREQ_BANDS[0][0]:FREQ_BANDS[0][1], :] = \
            mask_sup[i, FREQ_BANDS[0][0]:FREQ_BANDS[0][1], :] ** aggr_low
        
        # Apply Mid Band Aggressiveness  
        mask_final[i, FREQ_BANDS[1][0]:FREQ_BANDS[1][1], :] = \
            mask_sup[i, FREQ_BANDS[1][0]:FREQ_BANDS[1][1], :] ** aggr_mid
            
        # Apply High Band Aggressiveness
        mask_final[i, FREQ_BANDS[2][0]:FREQ_BANDS[2][1], :] = \
            mask_sup[i, FREQ_BANDS[2][0]:FREQ_BANDS[2][1], :] ** aggr_high
    
    return mask_final


# ---------------------- PPO Train (Enhanced) ---------------------- #
def train_rl(
    noisy_dir: str = "data/noisy",
    clean_dir: str = "data/clean",
    meta_path: str | None = "data/noise_log.txt",
    sup_ckpt: str = "checkpoints/sup_stft_best.pt",
    segment_len: int = 32000,
    batch_size: int = 16,
    rl_epochs: int = 40,
    ppo_epochs: int = 6,
    gamma: float = 1.0,
    clip_eps: float = 0.2,
    lr: float = 3e-4,
    use_curriculum: bool = True,
    use_freq_bands: bool = True,
):
    """
    Main training loop for the PPO RL Agent.
    Orchestrates data loading, Teacher inference, Agent decision making,
    reward calculation, and policy updates.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO][RL] Device: {device}")
    print(f"[INFO][RL] Curriculum: {use_curriculum}, Freq-Bands: {use_freq_bands}")
    torch.backends.cudnn.benchmark = True

    # 1. Initialize Dataset
    ds = AudioPairDataset(
        noisy_dir=noisy_dir,
        clean_dir=clean_dir,
        sample_rate=SR,
        meta_path=meta_path,
        segment_len=segment_len,
    )
    dl = DataLoader(
        ds, batch_size=batch_size, shuffle=True,
        num_workers=8, pin_memory=(device == "cuda"), drop_last=True,
    )

    # 2. Load Frozen Teacher Model
    teacher = build_teacher(sup_ckpt, device)

    # 3. Initialize Agent components
    vocab_size = len(CHARS) + 1
    text_enc = TextEncoder(vocab_size=vocab_size, emb_dim=32, hidden_dim=64).to(device)

    # Observation space: Audio features + Noise/SNR info + Text context
    obs_dim = 256 + (len(NOISE_TYPES) + 1) + 64
    
    if use_freq_bands:
        # Multi-Head Agent for Low/Mid/High bands
        agent = PPOAgentEnhanced(
            obs_dim=obs_dim, hidden_dim=128, 
            num_actions=NUM_ACTIONS, num_heads=3
        ).to(device)
    else:
        # Single-Head Agent
        agent = PPOAgentEnhanced(
            obs_dim=obs_dim, hidden_dim=128,
            num_actions=NUM_ACTIONS, num_heads=1
        ).to(device)

    optim = torch.optim.Adam(
        list(agent.parameters()) + list(text_enc.parameters()), lr=lr
    )

    best_reward = float('-inf')
    
    # 4. Training Loop
    for epoch in range(1, rl_epochs + 1):
        agent.train()
        text_enc.train()

        # Update Curriculum Threshold
        snr_threshold = get_curriculum_snr_threshold(epoch, rl_epochs) if use_curriculum else -999.0
        
        obs_buf, act_buf, logp_buf, val_buf, rew_buf = [], [], [], [], []
        skipped_batches = 0

        for noisy, clean, utt_id, transcript, noise_type, snr_db in dl:
            # Apply Curriculum Filter
            if use_curriculum:
                filtered = filter_batch_by_snr(
                    noisy, clean, utt_id, transcript, noise_type, snr_db, snr_threshold
                )
                if filtered is None:
                    skipped_batches += 1
                    continue
                noisy, clean, utt_id, transcript, noise_type, snr_db = filtered
            
            noisy = noisy.to(device)
            clean = clean.to(device)

            # A. Get Teacher Prediction (Base Mask)
            nmag, phase, win = stft_mag_phase_batch(noisy)
            with torch.no_grad():
                m_sup = teacher(nmag.unsqueeze(1))
                # Resize if necessary to match spectrogram dims
                m_sup = F.interpolate(m_sup, size=nmag.shape[-2:], mode="bilinear", align_corners=False)
                mask_sup = m_sup.squeeze(1)

            # B. Prepare State/Observation
            audio_feat = compute_audio_features(nmag)
            noise_feat = build_noise_features(noise_type, snr_db, device=device)
            txt_ids = encode_text_batch(transcript, device=device, max_len=80)
            text_feat = text_enc(txt_ids)

            obs = torch.cat([audio_feat, noise_feat, text_feat], dim=1)

            # C. Agent Action Selection
            if use_freq_bands:
                logits_list, values = agent(obs)
                
                # Sample independent actions for each band
                actions_low = Categorical(logits=logits_list[0]).sample()
                actions_mid = Categorical(logits=logits_list[1]).sample()
                actions_high = Categorical(logits=logits_list[2]).sample()
                
                log_probs = (
                    Categorical(logits=logits_list[0]).log_prob(actions_low) +
                    Categorical(logits=logits_list[1]).log_prob(actions_mid) +
                    Categorical(logits=logits_list[2]).log_prob(actions_high)
                )
                
                mask_agent = apply_frequency_band_aggr(
                    mask_sup, actions_low, actions_mid, actions_high, device
                )
                actions = torch.stack([actions_low, actions_mid, actions_high], dim=1)
            else:
                logits_list, values = agent(obs)
                dist = Categorical(logits=logits_list[0])
                actions = dist.sample()
                log_probs = dist.log_prob(actions)
                
                aggr_vals = torch.tensor(
                    [AGGR_LIST[a.item()] for a in actions], device=device
                ).view(-1, 1, 1)
                mask_agent = mask_sup ** aggr_vals

            # D. Apply Mask and Reconstruct Audio
            pmag_agent = (nmag * mask_agent).clamp(min=0.0)
            X_hat = torch.polar(pmag_agent, phase)
            y_agent = torch.istft(
                X_hat, n_fft=256, hop_length=128, win_length=256,
                window=win, length=noisy.shape[-1]
            )

            # E. Calculate Rewards
            rewards = []
            for i in range(noisy.size(0)):
                clean_i = clean[i]
                noisy_i = noisy[i]
                out_i = y_agent[i].unsqueeze(0)

                snr_before = snr(clean_i, noisy_i)
                snr_after = snr(clean_i, out_i)
                
                r = compute_reward(clean_i, noisy_i, out_i, snr_before, snr_after)
                rewards.append(r)

            rewards = torch.tensor(rewards, device=device, dtype=torch.float32)

            # Store experience
            obs_buf.append(obs.detach())
            act_buf.append(actions.detach())
            logp_buf.append(log_probs.detach())
            val_buf.append(values.squeeze(-1).detach())
            rew_buf.append(rewards.detach())

        if len(obs_buf) == 0:
            print(f"[RL] Epoch {epoch}: No valid batches (curriculum too strict)")
            continue

        # F. PPO Update Step
        obs_all = torch.cat(obs_buf, dim=0)
        act_all = torch.cat(act_buf, dim=0)
        logp_all = torch.cat(logp_buf, dim=0)
        val_all = torch.cat(val_buf, dim=0)
        rew_all = torch.cat(rew_buf, dim=0)

        # Advantage Estimation
        returns = rew_all
        adv = returns - val_all
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        for _ in range(ppo_epochs):
            if use_freq_bands:
                logits_list, values = agent(obs_all)
                new_logp = (
                    Categorical(logits=logits_list[0]).log_prob(act_all[:, 0]) +
                    Categorical(logits=logits_list[1]).log_prob(act_all[:, 1]) +
                    Categorical(logits=logits_list[2]).log_prob(act_all[:, 2])
                )
                entropy = sum(
                    Categorical(logits=logits_list[i]).entropy().mean()
                    for i in range(3)
                ) / 3
            else:
                logits_list, values = agent(obs_all)
                dist = Categorical(logits=logits_list[0])
                new_logp = dist.log_prob(act_all)
                entropy = dist.entropy().mean()

            ratio = torch.exp(new_logp - logp_all)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values.squeeze(-1), returns)
            
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

            optim.zero_grad()
            loss.backward()
            optim.step()

        avg_rew = rew_all.mean().item()
        curriculum_info = f"SNR>={snr_threshold:.0f}" if use_curriculum else "all"
        print(f"[RL] Epoch {epoch}/{rl_epochs} | reward={avg_rew:.3f} | {curriculum_info} | skipped={skipped_batches}")

        # Checkpointing
        if avg_rew > best_reward:
            best_reward = avg_rew
            torch.save({
                "agent": agent.state_dict(),
                "text_enc": text_enc.state_dict(),
                "aggr_list": AGGR_LIST,
                "freq_bands": FREQ_BANDS,
                "use_freq_bands": use_freq_bands,
                "noise_types": NOISE_TYPES,
            }, "checkpoints/ppo_agent_best.pt")

    # Final Save
    os.makedirs("checkpoints", exist_ok=True)
    torch.save({
        "agent": agent.state_dict(),
        "text_enc": text_enc.state_dict(),
        "aggr_list": AGGR_LIST,
        "freq_bands": FREQ_BANDS,
        "use_freq_bands": use_freq_bands,
        "noise_types": NOISE_TYPES,
    }, "checkpoints/ppo_agent.pt")
    print(f"[OK][RL] Enhanced PPO agent saved -> checkpoints/ppo_agent.pt")
    print(f"[OK][RL] Best reward: {best_reward:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--noisy", default="data/noisy")
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--meta", default="data/noise_log.txt")
    ap.add_argument("--sup_ckpt", default="checkpoints/sup_stft_best.pt")
    ap.add_argument("--segment_len", type=int, default=32000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--rl_epochs", type=int, default=40)
    ap.add_argument("--ppo_epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--clip_eps", type=float, default=0.2)
    ap.add_argument("--no_curriculum", action="store_true")
    ap.add_argument("--no_freq_bands", action="store_true")
    args = ap.parse_args()

    train_rl(
        noisy_dir=args.noisy,
        clean_dir=args.clean,
        meta_path=args.meta,
        sup_ckpt=args.sup_ckpt,
        segment_len=args.segment_len,
        batch_size=args.batch_size,
        rl_epochs=args.rl_epochs,
        ppo_epochs=args.ppo_epochs,
        lr=args.lr,
        clip_eps=args.clip_eps,
        use_curriculum=not args.no_curriculum,
        use_freq_bands=not args.no_freq_bands,
    )
