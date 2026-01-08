# ~/ancproject/denoise_2dsup_.py
import argparse
import torch
import torchaudio
import torch.nn.functional as F

from models.model import TinyUNetSpec

SR = 16000

#######################################################################
# Supervised Denoise (STFT Mask) - Evaluation Script
# --------------------------------------------------
# Runs the pre-trained Unet model on a single noisy audio file.
# Steps:
#   1. Load Noisy WAV file.
#   2. Compute STFT (Magnitude + Phase).
#   3. Predict Mask using TinyUNetSpec.
#   4. Apply Mask (Magnitude = Mask * NoisyMagnitude).
#   5. Reconstruct Waveform using iSTFT (preserving noisy phase).
#######################################################################


def stft_mag_phase(
    x: torch.Tensor, n_fft: int = 256, hop: int = 128, device: str = "cpu"
):
    """Compute STFT Magnitude and Phase."""
    if x.dim() == 2:
        x = x.squeeze(0)  # [T]
    win = torch.hann_window(n_fft, device=device)
    X = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        return_complex=True,
        center=True,
    )
    mag = X.abs()
    phase = torch.angle(X)
    return mag, phase, win


def load_model(ckpt_path: str, device: str = "cpu") -> TinyUNetSpec:
    """Load the pre-trained TinyUNetSpec model for evaluation."""
    model = TinyUNetSpec(in_ch=1, base=16).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Support both "model" key and direct state_dict
    state = ckpt.get("model", ckpt.get("state", ckpt))
    model.load_state_dict(state)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input noisy .wav file")
    ap.add_argument("--ckpt", default="checkpoints/sup_stft_best.pt", help="Path to model checkpoint")
    ap.add_argument("--output", default="denoised_stft.wav", help="Output filename")
    ap.add_argument("--aggr", type=float, default=1.0, 
                    help="Mask aggressiveness control (1.0 = Normal, >1.0 = More aggressive)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    # 1. Load Audio
    # Re-sample to 16kHz if necessary
    wav, sr = torchaudio.load(args.input)  # [C,T]
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
        sr = SR
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)  # Convert to mono
    x = wav.squeeze(0).to(device)  # [T]

    # 2. Compute STFT
    nmag, phase, win = stft_mag_phase(x, device=device)  # [F, Tf]

    # 3. Model Inference
    model = load_model(args.ckpt, device)
    with torch.no_grad():
        # Add Batch and Channel dimensions for the model
        m = model(nmag.unsqueeze(0).unsqueeze(0))  # [1, 1, F, T]
        # Resize output mask to match input spectrogram dimensions if needed
        m = F.interpolate(m, size=nmag.shape[-2:], mode="bilinear", align_corners=False)
        mask = m.squeeze(0).squeeze(0)  # [F, Tf]

        # Apply Aggressiveness (Power Law)
        if args.aggr != 1.0:
            mask = mask ** args.aggr

        # Safety Floor
        # Prevent complete silence which can sound unnatural
        floor = 0.01
        mask = torch.clamp(mask, min=floor, max=1.0)
        
        # Low Frequency Preservation heuristic
        # Reducing aggressiveness for the bottom 10% frequency bins (Base/Low tones)
        F_bins, T_frames = mask.shape
        low = int(F_bins * 0.1)
        mask[:low, :] = mask[:low, :] ** 0.8  # Soften the mask 

        # Apply Mask to Magnitude
        pmag = (nmag * mask).clamp(min=0.0)

    # 4. Inverse STFT to get Time-Domain Signal
    X_hat = torch.polar(pmag, phase)
    y = torch.istft(
        X_hat,
        n_fft=256,
        hop_length=128,
        win_length=256,
        window=win,
        length=x.shape[-1],
    )

    # Peak Normalization
    # Ensures the output volume is maximized without clipping
    peak = y.abs().max()
    if peak > 0:
        y = y * (0.95 / peak)

    y = y.unsqueeze(0).cpu()  # [1, T]
    torchaudio.save(args.output, y, SR)

    print(f"[OK] Denoised audio saved to: {args.output}")


if __name__ == "__main__":
    main()
