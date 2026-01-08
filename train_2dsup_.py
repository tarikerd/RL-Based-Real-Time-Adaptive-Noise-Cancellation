# ~/ancproject/train_2dsup_.py
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
import math

from models.model import TinyUNetSpec
from scripts.dataset import AudioPairDataset
from scripts.utils import save_checkpoint

#######################################################################
# Supervised Training (STFT Mask)
# ---------------------------------------------------
# Features:
#   - Spectral Convergence Loss
#   - Weighted Frequency Bands (Emphasizing human speech consistency)
#   - Cosine Annealing LR Schedule + Warmup
#   - Gradient Clipping
#   - Early Stopping
#   - Mixed Precision Training (FP16)
#   - SpecAugment (Data Augmentation)
#   - Random Gain Augmentation
#######################################################################


def stft_complex(x: torch.Tensor, n_fft: int = 256, hop: int = 128):
    """
    Computes STFT and returns complex tensor.
    Args:
        x: [B, 1, T] or [B, T] input waveform.
    Returns:
        X: [B, F, T_frames] Complex STFT tensor.
        win: Window tensor used.
    """
    if x.dim() == 3:
        x = x.squeeze(1)  # [B,T]
    win = torch.hann_window(n_fft, device=x.device)
    X = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        return_complex=True,
        center=True,
    )
    return X, win


def multi_res_stft_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    configs=((256, 64), (512, 128), (1024, 256)),
) -> torch.Tensor:
    """
    Multi-Resolution STFT Loss.
    Computes spectral distance across multiple FFT resolutions to capture
    both fine-grained and coarse spectral details.
    """
    if pred.dim() == 2:
        p = pred
        t = target
    else:
        p = pred.squeeze(1)
        t = target.squeeze(1)

    total = 0.0
    for n_fft, hop in configs:
        win = torch.hann_window(n_fft, device=p.device)
        P = torch.stft(p, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                       window=win, return_complex=True, center=True)
        T = torch.stft(t, n_fft=n_fft, hop_length=hop, win_length=n_fft,
                       window=win, return_complex=True, center=True)
        total += torch.mean(torch.abs(P.abs() - T.abs()))
    return total / len(configs)


def spectral_convergence_loss(pred_mag: torch.Tensor, target_mag: torch.Tensor) -> torch.Tensor:
    """Spectral Convergence Loss: Normalized Frobenius norm of the spectral magnitude difference."""
    return torch.norm(target_mag - pred_mag, p='fro') / (torch.norm(target_mag, p='fro') + 1e-8)


def weighted_frequency_loss(pred_mag: torch.Tensor, target_mag: torch.Tensor, 
                            sr: int = 16000, n_fft: int = 256) -> torch.Tensor:
    """
    Weighted Frequency Loss.
    Assigns higher importance to speech frequencies (300-3400 Hz).
    """
    freq_bins = pred_mag.shape[-2]
    freq_per_bin = sr / n_fft
    
    # Frequency band indices
    low_speech = int(300 / freq_per_bin)
    high_speech = int(3400 / freq_per_bin)
    
    # Create weight matrix
    weights = torch.ones(freq_bins, device=pred_mag.device)
    weights[low_speech:high_speech] = 2.0  # Double weight for speech band
    
    # Reshape for broadcasting
    weights = weights.view(1, -1, 1)
    
    weighted_diff = weights * torch.abs(pred_mag - target_mag)
    return weighted_diff.mean()


def spec_augment(mag: torch.Tensor, freq_mask_param: int = 10, time_mask_param: int = 20) -> torch.Tensor:
    """
    SpecAugment: Applies random time and frequency masking to the spectrogram.
    Args:
        mag: [B, F, T] Magnitude spectrogram.
    """
    B, F, T = mag.shape
    
    # Frequency Masking
    f = torch.randint(0, min(freq_mask_param, F), (1,)).item()
    f0 = torch.randint(0, max(1, F - f), (1,)).item()
    mag[:, f0:f0+f, :] = 0
    
    # Time Masking
    t = torch.randint(0, min(time_mask_param, T), (1,)).item()
    t0 = torch.randint(0, max(1, T - t), (1,)).item()
    mag[:, :, t0:t0+t] = 0
    
    return mag


def random_gain(audio: torch.Tensor, min_gain: float = 0.5, max_gain: float = 1.5) -> torch.Tensor:
    """Random Gain Augmentation."""
    gain = torch.empty(audio.shape[0], 1, 1, device=audio.device).uniform_(min_gain, max_gain)
    return audio * gain


class CosineWarmupScheduler:
    """Cosine Annealing Learning Rate Scheduler with Linear Warmup."""
    
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, 
                 min_lr: float = 1e-6, base_lr: float = 1e-3):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lr = base_lr
    
    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            # Linear Warmup
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine Annealing
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr


def train_sup(
    noisy_dir: str = "data/noisy",
    clean_dir: str = "data/clean",
    meta_path: str | None = "data/noise_log.txt",
    batch_size: int = 256,       # High batch size for GPU efficiency
    num_epochs: int = 100,     
    lr: float = 1e-3,          # Learning Rate
    alpha: float = 0.5,        # Weight for Multi-Resolution STFT Loss
    warmup_epochs: int = 5,    
    patience: int = 15,        # Early Stopping Patience
    use_amp: bool = True,      # Mixed Precision Flag
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Mixed Precision: {use_amp}")

    # Dataset + DataLoader
    ds = AudioPairDataset(
        noisy_dir=noisy_dir,
        clean_dir=clean_dir,
        sample_rate=16000, # Hz    
        meta_path=meta_path,
        segment_len=32000,  # 2 Seconds (Matches file properties)
    )
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=16,                 # Optimized for Ryzen 6800H (16 threads)
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    # Model + Optimizer
    model = TinyUNetSpec(in_ch=1, base=16).to(device)  # Lightweight model for STM32
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Scheduler
    scheduler = CosineWarmupScheduler(opt, warmup_epochs, num_epochs, min_lr=1e-6, base_lr=lr)
    
    # Mixed Precision Scaler
    scaler = GradScaler('cuda', enabled=use_amp)
    
    # Early Stopping Tracking
    best_loss = float('inf')
    patience_counter = 0

    # Parameter Count
    params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model Parameters: {params:,}")

    for epoch in range(1, num_epochs + 1):
        model.train()
        run_loss = 0.0
        
        # Update LR
        current_lr = scheduler.step(epoch - 1)

        for noisy, clean, utt_id, transcript, noise_type, snr_db in dl:
            noisy = noisy.to(device)  # [B,1,T]
            clean = clean.to(device)  # [B,1,T]
            
            # Apply Random Gain Augmentation
            noisy = random_gain(noisy, 0.7, 1.3)

            with autocast('cuda', enabled=use_amp):
                # 1. Compute STFT -> Magnitude + Phase
                N_complex, win = stft_complex(noisy, n_fft=256, hop=128)
                C_complex, _ = stft_complex(clean, n_fft=256, hop=128)

                nmag = N_complex.abs()  # [B,F,Tf]
                cmag = C_complex.abs()
                
                # Apply SpecAugment (Training Only)
                nmag_aug = spec_augment(nmag.clone(), freq_mask_param=8, time_mask_param=15)

                # 2. Forward Pass: Magnitude -> Mask
                m = model(nmag_aug.unsqueeze(1))  # [B,1,F',Tf']
                m = F.interpolate(m, size=nmag.shape[-2:], mode="bilinear", align_corners=False)
                mask = m.squeeze(1)  # [B,F,Tf]

                # Estimated Clean Magnitude
                pmag = (nmag * mask).clamp(min=0.0)

                # ---- 3. Log-Magnitude L1 Loss ----
                log_pmag = torch.log1p(pmag)
                log_cmag = torch.log1p(cmag)
                loss_mag = F.l1_loss(log_pmag, log_cmag)

                # ---- 4. Multi-Resolution STFT Loss ----
                phase = torch.angle(N_complex)
                X_hat = torch.polar(pmag, phase)
                pred = torch.istft(
                    X_hat, n_fft=256, hop_length=128, win_length=256,
                    window=win, length=noisy.shape[-1],
                )  # [B,T]

                clean_wav = clean.squeeze(1)  # [B,T]
                loss_mrstft = multi_res_stft_loss(pred, clean_wav)

                # ---- 5. Mask Smoothness (Total Variation) ----
                tv_t = torch.mean(torch.abs(mask[:, :, 1:] - mask[:, :, :-1]))
                tv_f = torch.mean(torch.abs(mask[:, 1:, :] - mask[:, :-1, :]))
                loss_smooth = tv_t + tv_f

                # ---- 6. Time-Domain L1 Loss ----
                time_loss = F.l1_loss(pred, clean_wav)
                
                # ---- 7. Spectral Convergence Loss ----
                loss_sc = spectral_convergence_loss(pmag, cmag)
                
                # ---- 8. Weighted Frequency Loss ----
                loss_wf = weighted_frequency_loss(pmag, cmag)

                # ---- 9. Total Combined Loss ----
                beta = 0.03    # Smoothness weight
                gamma = 0.1    # Time-domain weight
                delta = 0.2    # Spectral convergence weight
                epsilon = 0.1  # Weighted frequency weight
                
                loss = (
                    loss_mag + 
                    alpha * loss_mrstft + 
                    beta * loss_smooth + 
                    gamma * time_loss +
                    delta * loss_sc +
                    epsilon * loss_wf
                )

                # Low-SNR Boost (Focus simpler samples hard)
                snr_vals = torch.tensor([float(s) for s in snr_db], device=device)
                weights = torch.ones_like(snr_vals)
                weights[snr_vals <= 10] = 1.2
                weights[snr_vals <= 5] = 1.5
                loss = loss * weights.mean()

            # Mixed Precision Backward Pass
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            
            # Gradient Clipping
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(opt)
            scaler.update()

            run_loss += float(loss.detach())

        avg = run_loss / max(1, len(dl))
        print(f"[SUP] Epoch {epoch}/{num_epochs} | Loss={avg:.4f} | LR={current_lr:.2e}")

        if len(ds) > 0:
            print(f"      Sample: {utt_id[0]} | Range={noise_type[0]} | SNR={snr_db[0]}")

        # Check Early Stopping
        if avg < best_loss:
            best_loss = avg
            patience_counter = 0
            save_checkpoint(model, opt, epoch, "checkpoints/sup_stft_best.pt")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[INFO] Early stopping at epoch {epoch}")
                break

    print(f"[INFO] Training complete. Best loss: {best_loss:.4f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--noisy", default="data/noisy")
    ap.add_argument("--clean", default="data/clean")
    ap.add_argument("--meta", default="data/noise_log.txt")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--no_amp", action="store_true", help="Disable mixed precision")
    args = ap.parse_args()

    train_sup(
        noisy_dir=args.noisy,
        clean_dir=args.clean,
        meta_path=args.meta,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        lr=args.lr,
        patience=args.patience,
        use_amp=not args.no_amp,
    )
