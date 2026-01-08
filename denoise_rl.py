# ~/ancproject/denoise_rl.py
# Enhanced RL Denoise with Frequency-Band Support
import argparse
import torch
import torchaudio
import torch.nn.functional as F

from models.model import TinyUNetSpec  # Custom: Teacher model generating noise masks
from models.ppo_agent import PPOAgent, PPOAgentEnhanced  # Custom: RL Agent determining aggressiveness

SR = 16000

# Default frequency bands (same as train_rl.py)
DEFAULT_FREQ_BANDS = [
    (0, 8),      # Low (0-500 Hz)
    (8, 32),     # Mid (500-2000 Hz)  
    (32, 129),   # High (2000-8000 Hz)
]


def stft_mag_phase(x: torch.Tensor, n_fft: int = 256, hop: int = 128, device: str = "cpu"):
    """Computes STFT magnitude and phase."""
    if x.dim() == 2:
        x = x.squeeze(0)
    win = torch.hann_window(n_fft, device=device)
    X = torch.stft(x, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                   window=win, return_complex=True, center=True)
    return X.abs(), torch.angle(X), win


def build_teacher(ckpt_path: str, device: str):
    """Loads the pre-trained Teacher model (TinyUNetSpec)."""
    model = TinyUNetSpec(in_ch=1, base=16).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt.get("state", ckpt))
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def apply_frequency_band_aggr(mask_sup, aggr_low, aggr_mid, aggr_high, freq_bands):
    """Apply different aggressiveness to different frequency bands."""
    mask_final = mask_sup.clone()
    
    # Low band
    mask_final[freq_bands[0][0]:freq_bands[0][1], :] = \
        mask_sup[freq_bands[0][0]:freq_bands[0][1], :] ** aggr_low
    
    # Mid band  
    mask_final[freq_bands[1][0]:freq_bands[1][1], :] = \
        mask_sup[freq_bands[1][0]:freq_bands[1][1], :] ** aggr_mid
        
    # High band
    mask_final[freq_bands[2][0]:freq_bands[2][1], :] = \
        mask_sup[freq_bands[2][0]:freq_bands[2][1], :] ** aggr_high
    
    return mask_final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to noisy .wav file")
    ap.add_argument("--sup_ckpt", default="checkpoints/sup_stft_best.pt", help="Path to Supervised model checkpoint")
    ap.add_argument("--agent_ckpt", default="checkpoints/ppo_agent.pt", help="Path to RL Agent checkpoint")
    ap.add_argument("--output", default="denoised_rl.wav", help="Output filename")
    ap.add_argument("--noise_type", default=None, help="Optional: noise type hint (e.g., fan, street)")
    ap.add_argument("--snr", type=float, default=5.0, help="Estimated SNR (default: 5.0)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load noisy wav
    wav, sr = torchaudio.load(args.input)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    x = wav.squeeze(0).to(device)

    # 2. Compute STFT
    nmag, phase, win = stft_mag_phase(x, device=device)

    # 3. Load Teacher Mask
    teacher = build_teacher(args.sup_ckpt, device)
    with torch.no_grad():
        m_sup = teacher(nmag.unsqueeze(0).unsqueeze(0))
        m_sup = F.interpolate(m_sup, size=nmag.shape[-2:], mode="bilinear", align_corners=False)
        mask_sup = m_sup.squeeze(0).squeeze(0)

    # 4. Load RL Agent
    ckpt = torch.load(args.agent_ckpt, map_location=device, weights_only=False)
    aggr_list = ckpt.get("aggr_list", [0.8, 1.0, 1.3, 1.7, 2.0, 2.5, 3.0])
    freq_bands = ckpt.get("freq_bands", DEFAULT_FREQ_BANDS)
    use_freq_bands = ckpt.get("use_freq_bands", True)
    noise_types = ckpt.get("noise_types", [])

    obs_dim = 256 + (len(noise_types) + 1) + 64
    num_heads = 3 if use_freq_bands else 1

    agent = PPOAgentEnhanced(
        obs_dim=obs_dim, hidden_dim=128, 
        num_actions=len(aggr_list), num_heads=num_heads
    ).to(device)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()

    # 5. Build Observation and Infer Action
    with torch.no_grad():
        # Audio features (Global Avg Pooling of Spectrogram)
        feat = nmag.unsqueeze(0).unsqueeze(0)
        feat_small = F.adaptive_avg_pool2d(feat, (16, 16))
        audio_feat = feat_small.view(1, -1)

        # Noise type features (use provided hint or zeros)
        noise_feat = torch.zeros(1, len(noise_types) + 1, device=device)
        if args.noise_type and args.noise_type.lower() in [nt.lower() for nt in noise_types]:
            idx = [nt.lower() for nt in noise_types].index(args.noise_type.lower())
            noise_feat[0, idx] = 1.0
        noise_feat[0, -1] = args.snr / 20.0  # normalized SNR

        # Text features (not available at inference, use zeros)
        text_feat = torch.zeros(1, 64, device=device)

        obs = torch.cat([audio_feat, noise_feat, text_feat], dim=1)

        # Policy - get actions
        logits_list, value = agent(obs)
        
        if use_freq_bands:
            # Get best action for each frequency band
            action_low = torch.argmax(torch.softmax(logits_list[0], dim=-1), dim=-1).item()
            action_mid = torch.argmax(torch.softmax(logits_list[1], dim=-1), dim=-1).item()
            action_high = torch.argmax(torch.softmax(logits_list[2], dim=-1), dim=-1).item()
            
            aggr_low = aggr_list[action_low]
            aggr_mid = aggr_list[action_mid]
            aggr_high = aggr_list[action_high]
            
            print(f"[RL] Frequency-band aggr: Low={aggr_low:.2f}, Mid={aggr_mid:.2f}, High={aggr_high:.2f}")
            
            # Apply frequency-band specific aggr
            mask_agent = apply_frequency_band_aggr(mask_sup, aggr_low, aggr_mid, aggr_high, freq_bands)
        else:
            # Single global aggr
            action = torch.argmax(torch.softmax(logits_list[0], dim=-1), dim=-1).item()
            aggr = aggr_list[action]
            print(f"[RL] Selected aggr={aggr:.2f}")
            mask_agent = mask_sup ** aggr

        pmag = (nmag * mask_agent).clamp(min=0.0)

        # iSTFT to Reconstruct Audio
        X_hat = torch.polar(pmag, phase)
        y = torch.istft(X_hat, n_fft=256, hop_length=128, win_length=256,
                        window=win, length=x.shape[-1])

        # Peak normalize
        peak = y.abs().max()
        if peak > 0:
            y = y * (0.9 / peak)

    y = y.unsqueeze(0).cpu()
    torchaudio.save(args.output, y, SR)
    print(f"[OK] RL-denoised audio saved -> {args.output}")


if __name__ == "__main__":
    main()
