# ~/ancproject/scripts/metrics.py
import torch
import numpy as np

try:
    from torchmetrics.audio import ShortTimeObjectiveIntelligibility
    from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality
except ImportError:
    print("Module missing: Run `pip install torchmetrics[audio]` or `pip install pystoi pesq`")

class AudioMetrics:
    """
    Wrapper for calculating speech quality metrics (STOI, PESQ).
    """
    def __init__(self, fs=16000):
        self.fs = fs
        try:
            self.stoi = ShortTimeObjectiveIntelligibility(fs, extended=False)
            self.pesq = PerceptualEvaluationSpeechQuality(fs, 'wb')
            self.available = True
        except:
            print("WARNING: Torchmetrics/PESQ/STOI could not be loaded. Metrics will return -1.")
            self.available = False

    def calculate(self, clean: torch.Tensor, estimated: torch.Tensor):
        """
        Calculates STOI and PESQ scores.
        
        Args:
            clean: [B, T] Reference clean signal.
            estimated: [B, T] Denoised signal.
            
        Returns:
            dict {'stoi': float, 'pesq': float}
        """
        if not self.available:
            return {'stoi': -1.0, 'pesq': -1.0}
            
        with torch.no_grad():
            # Move to CPU (Torchmetrics typically requires CPU or compatible devices)
            c = clean.cpu()
            e = estimated.cpu()
            
            s_val = self.stoi(e, c)
            p_val = self.pesq(e, c)
            
            return {
                'stoi': float(s_val),
                'pesq': float(p_val)
            }

if __name__ == "__main__":
    # Test Block
    fs = 16000
    clean = torch.randn(1, 16000)
    est = clean + 0.1 * torch.randn(1, 16000)
    
    metrics = AudioMetrics(fs)
    res = metrics.calculate(clean, est)
    print(f"Test Result: {res}")
