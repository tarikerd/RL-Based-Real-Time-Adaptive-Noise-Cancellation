# ~/ancproject/scripts/utils.py
import os
import torch
import torch.nn.functional as F

#######################################################################
# Utility Functions
# -----------------
# Common helper functions for training and evaluation.
#   - Checkpoint saving/loading
#   - Signal-to-Noise Ratio (SNR) calculation
#######################################################################


def save_checkpoint(model, optimizer, epoch: int, path: str):
    """
    Saves the model and optimizer state to a file.
    Args:
        model: PyTorch model instance.
        optimizer: Optimizer instance.
        epoch (int): Current training epoch.
        path (str): Destination file path (e.g., "checkpoints/sup_epoch10.pt").
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "epoch": epoch,
        "model": model.state_dict(),
        "opt": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(ckpt, path)
    print(f"[OK] Saved Checkpoint -> {path}")


def load_checkpoint(model, optimizer, path: str, device: str = "cpu") -> int:
    """
    Loads model weights and optimizer state from a checkpoint file.
    Returns:
        epoch (int): The epoch number associated with the loaded state.
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("opt") is not None:
        optimizer.load_state_dict(ckpt["opt"])
    epoch = ckpt.get("epoch", 0)
    print(f"[OK] Loaded Checkpoint <- {path} (epoch={epoch})")
    return epoch


def snr(clean: torch.Tensor, noisy: torch.Tensor) -> torch.Tensor:
    """
    Computes Signal-to-Noise Ratio (SNR) in decibels (dB).
    Formula: SNR = 10 * log10( P_signal / P_noise )
    
    Args:
        clean: [B, T] Clean speech signal.
        noisy: [B, T] Noisy speech signal. (Should be aligned with clean)
    
    Returns:
        Scalar Tensor representing the SNR in dB.
    """
    # Ensure dimensions match by cropping to minimum length
    if clean.shape != noisy.shape:
        min_len = min(clean.shape[-1], noisy.shape[-1])
        clean = clean[..., :min_len]
        noisy = noisy[..., :min_len]

    # Noise is the difference between noisy and clean signal
    # Note: 'noisy' here usually refers to the processed/denoised signal in evaluation context,
    # but strictly SNR compares Signal vs Noise. 
    # If 'noisy' is the input mix, subtracting clean gives the noise component.
    noise = noisy - clean
    
    signal_power = (clean**2).mean()
    # Add epsilon to prevent division by zero
    noise_power = (noise**2).mean() + 1e-8
    
    return 10.0 * torch.log10(signal_power / noise_power)
