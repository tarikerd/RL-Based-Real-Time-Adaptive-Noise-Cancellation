# ~/ancproject/demo_stream.py
# Real-Time Active Noise Cancellation Demo
# Features:
# - Minimal Latency Streaming
# - Hybrid AI Model (Tiny-U-Net + RL Agent)
# - Interactive Console Controls

import torch
import torch.nn.functional as F
import numpy as np
import threading
import queue
import sys

# Check PyAudio for real-time I/O
try:
    import pyaudio
except ImportError:
    print("Error: PyAudio is not installed! Please run 'pip install pyaudio'")
    sys.exit(1)

from models.model import TinyUNetSpec  # Teacher Model (Mask Generator)
from models.ppo_agent import PPOAgentEnhanced  # RL Agent (Adaptive Control)

# =============================================================================
# SETTINGS
# =============================================================================
# SR (Sample Rate): Set to 16000 Hz.
# NOTE: While 32000Hz might capture high-freq fan noise better, 16000Hz is standard for speech.
SR = 16000 

# CHUNK: Audio buffer size per processing step.
# Latency Trade-offs for SR=16000:
# 4096 samples  = ~256ms (Low latency, but risk of audio buffer underflow/clicks)
# 8192 samples  = ~512ms (Stable)
# 32768 samples = ~2.0s  (Very High latency, extremely stable)
# Current: 2048 (~128ms) for a balance of responsiveness and stability.
CHUNK = 2048


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"\n[START] SYSTEM INITIALIZING ({DEVICE})...")
print(f"[RATE] Sample Rate: {SR} Hz")
print(f"[LATENCY] Estimated Latency: ~{CHUNK/SR*1000:.1f} ms")


class StreamingDenoiser:
    """
    Advanced Streaming Denoiser Class.
    Implements Overlap-Add and Mask Smoothing to prevent audio artifacts
    (clicks, popping, sudden shifts) during real-time processing.
    """
    def __init__(self):
        self.device = DEVICE
        
        # --- 1. Load Teacher Model ---
        self.teacher = TinyUNetSpec(in_ch=1, base=16).to(self.device)
        try:
            ckpt = torch.load("checkpoints/sup_stft_best.pt", map_location=self.device, weights_only=False)
            self.teacher.load_state_dict(ckpt.get("model", ckpt.get("state", ckpt)))
        except Exception as e:
            print(f"Error: Model checkpoint not found! {e}")
            sys.exit(1)
        self.teacher.eval()

        # --- 2. Load RL Agent ---
        try:
            agent_ckpt = torch.load("checkpoints/ppo_agent.pt", map_location=self.device, weights_only=False)
            self.freq_bands = agent_ckpt.get("freq_bands", [(0,8), (8,32), (32,129)])
            self.use_freq_bands = agent_ckpt.get("use_freq_bands", True)
            noise_types = agent_ckpt.get("noise_types", [])
            
            obs_dim = 256 + (len(noise_types) + 1) + 64
            num_heads = 3 if self.use_freq_bands else 1
            
            self.agent = PPOAgentEnhanced(obs_dim=obs_dim, hidden_dim=128, num_actions=7, num_heads=num_heads).to(self.device)
            self.agent.load_state_dict(agent_ckpt["agent"])
            self.agent.eval()
        except:
            print("Warning: RL Agent not found, using default fallback settings.")
            self.use_freq_bands = False

        # Window Function: Hann Window (Essential to reduce spectral leakage)
        self.win = torch.hann_window(256, device=self.device)
        
        # Agent Input Placeholders
        # (In real deployment, these would come from a noise classifier and ASR system)
        self.noise_feat_t = torch.zeros(1, len(noise_types)+1, device=self.device)
        self.noise_feat_t[0, -1] = 0.25 # Assume 25% noise probability/intensity
        self.text_feat_t = torch.zeros(1, 64, device=self.device) 
        
        # --- 3. Streaming Buffers ---
        # Buffer to hold previous chunk for seamless overlap processing
        self.chunk_size = CHUNK
        self.context_len = self.chunk_size 
        self.input_buffer = torch.zeros(self.context_len, device=self.device)
        
        # Mask Smoothing (Optional - Set to None to disable)
        # Helps transition between frames smoothly
        self.prev_mask = None
        self.smooth_factor = 0.1
        
        # State Flags
        self.denoise_enabled = True
        self.manual_mode = False
        self.manual_aggr_val = 2.0

    def process(self, audio_np):
        if not self.denoise_enabled:
            return audio_np, "OFF"

        with torch.no_grad():
            # 1. Convert new chunk to Tensor
            new_data = torch.from_numpy(audio_np.copy()).float().to(self.device)
            
            # 2. Concatenate with previous buffer (Context)
            input_tensor = torch.cat([self.input_buffer, new_data])
            
            # 3. Compute STFT
            X = torch.stft(input_tensor, n_fft=256, hop_length=128, win_length=256, 
                          window=self.win, return_complex=True, center=True)
            nmag, phase = X.abs(), torch.angle(X)
            
            # 4. Teacher Model Inference (Mask Prediction)
            # Add batch/channel dims: [1, 1, F, T]
            m_sup = self.teacher(nmag.unsqueeze(0).unsqueeze(0))
            # Resize mask to match spectrogram exactly
            m_sup = F.interpolate(m_sup, size=nmag.shape[-2:], mode="bilinear", align_corners=False).squeeze()
            
            raw_mask = m_sup.clone()
            
            # 5. Temporal Smoothing (Pixel-wise)
            if self.prev_mask is not None:
                if self.prev_mask.shape == raw_mask.shape:
                    raw_mask = self.smooth_factor * self.prev_mask + (1 - self.smooth_factor) * raw_mask
            
            self.prev_mask = raw_mask.clone()
            mask = raw_mask.clone()

            # 6. Apply Aggressiveness Control (Manual vs Agent)
            if self.manual_mode:
                mask **= self.manual_aggr_val
                info = f"MANUAL | Power: {self.manual_aggr_val:.1f}"
            else:
                # RL Agent Logic
                # Extract features from spectrogram
                feat = F.adaptive_avg_pool2d(nmag.unsqueeze(0).unsqueeze(0), (16, 16)).view(1, -1)
                obs = torch.cat([feat, self.noise_feat_t, self.text_feat_t], dim=1)
                
                # Get Agent Action
                logits_list, _ = self.agent(obs)
                
                # Discrete action values map
                orig = [0.8, 1.0, 1.3, 1.7, 2.0, 2.5, 3.0]
                
                if self.use_freq_bands and len(logits_list) == 3:
                    i_low = torch.argmax(logits_list[0]).item()
                    i_mid = torch.argmax(logits_list[1]).item()
                    i_high = torch.argmax(logits_list[2]).item()
                    
                    # Enforce Minimum Aggressiveness (Safety floor of 0.8)
                    a1 = max(0.8, orig[i_low])
                    a2 = max(0.8, orig[i_mid])
                    a3 = max(0.8, orig[i_high])
                    
                    # Apply band-specific aggressiveness
                    mask[self.freq_bands[0][0]:self.freq_bands[0][1], :] **= a1
                    mask[self.freq_bands[1][0]:self.freq_bands[1][1], :] **= a2
                    mask[self.freq_bands[2][0]:self.freq_bands[2][1], :] **= a3
                    
                    info = f"AUTO | L:{a1:.1f} M:{a2:.1f} H:{a3:.1f}"
                else:
                    # Single Band Fallback
                    i = torch.argmax(logits_list[0]).item()
                    val = max(1.5, orig[i]) # Force minimum strength
                    mask **= val
                    info = f"AUTO | {val:.1f}"
            
            # 7. Reconstruct Audio (iSTFT)
            pmag = (nmag * mask).clamp(min=0.0)
            
            y_rec = torch.istft(torch.polar(pmag, phase), n_fft=256, hop_length=128, 
                               win_length=256, window=self.win, center=True, length=len(input_tensor))
            
            # 8. Update Buffer and Crop Output
            # Keep tail of this chunk as context for next chunk
            self.input_buffer = new_data[-self.context_len:].clone()
            
            # The valid output is the segment corresponding to 'New Data'
            y_out = y_rec[-self.chunk_size:]

            # Limiter: Prevent clipping artifacts
            if y_out.abs().max() > 1.0: 
                y_out = y_out / y_out.abs().max() * 0.9 # Soft clip to 0.9
            
            return y_out.cpu().numpy().astype(np.float32), info

denoiser = StreamingDenoiser()

# -----------------------------------------------------------------------------
# THREADING & QUEUE INFRASTRUCTURE
# -----------------------------------------------------------------------------
# Decouples Audio I/O from Neural Network Processing to check dropouts.
q_in = queue.Queue(maxsize=1)
q_out = queue.Queue(maxsize=1)
running = True

def input_thread_func(stream):
    """Captures microphone input and pushes to queue."""
    while running:
        try:
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio = np.frombuffer(data, dtype=np.float32)
            if not q_in.full(): 
                q_in.put(audio)
        except Exception as e:
            # print(f"Input Error: {e}")
            break

def process_thread_func():
    """Consumes raw audio, runs NN processing, pushes to output queue."""
    while running:
        try:
            audio = q_in.get(timeout=1) # Wait for audio
            processed, info = denoiser.process(audio)
            
            # Update status bar in terminal (uses carriage return \r)
            sys.stdout.write(f"\r{info:<50}")
            sys.stdout.flush()
            
            if not q_out.full(): 
                q_out.put(processed)
        except queue.Empty: 
            continue
        except Exception: 
            pass

def output_thread_func(stream):
    """Plays back processed audio to speakers."""
    while running:
        try:
            audio = q_out.get(timeout=1)
            stream.write(audio.tobytes())
        except queue.Empty:
            # Play silence on underflow to keep stream alive
            stream.write(np.zeros(CHUNK, dtype=np.float32).tobytes())
        except Exception: 
            break

# -----------------------------------------------------------------------------
# MAIN LOOP
# -----------------------------------------------------------------------------
def main():
    global running
    print("\n[DEMO] REAL-TIME NOISE CANCELLATION")
    print("=" * 40)
    print("CONTROLS:")
    print(" [ENTER]   : Toggle Denoising (ON/OFF)")
    print(" 'm'       : Toggle Mode (AUTO <-> MANUAL)")
    print(" '+' / '-' : Increase/Decrease Manual Power")
    print(" 'q'       : Quit")
    print("=" * 40)
    
    p = pyaudio.PyAudio()
    
    # Open Input and Output Streams
    try:
        stream_in = p.open(format=pyaudio.paFloat32, channels=1, rate=SR, 
                           input=True, frames_per_buffer=CHUNK)
        stream_out = p.open(format=pyaudio.paFloat32, channels=1, rate=SR, 
                            output=True, frames_per_buffer=CHUNK)
    except Exception as e:
        print(f"\nAudio Device Error: {e}")
        print("Please check your microphone and speaker settings.")
        return

    # Start Threads
    t_in = threading.Thread(target=input_thread_func, args=(stream_in,))
    t_proc = threading.Thread(target=process_thread_func)
    t_out = threading.Thread(target=output_thread_func, args=(stream_out,))

    t_in.start(); t_proc.start(); t_out.start()

    # User Input Loop
    try:
        while True:
            cmd = input().strip().lower()
            if cmd == 'q': 
                break
            elif cmd == 'm':
                denoiser.manual_mode = not denoiser.manual_mode
                print(f"\n---> MODE: {'MANUAL' if denoiser.manual_mode else 'AUTO'}")
            elif cmd == '+':
                if denoiser.manual_mode:
                    denoiser.manual_aggr_val += 0.5
                    print(f"\n---> POWER: {denoiser.manual_aggr_val}")
                else:
                    print("\n---> Error: Switch to Manual Mode ('m') first.")
            elif cmd == '-':
                if denoiser.manual_mode:
                    denoiser.manual_aggr_val = max(0.5, denoiser.manual_aggr_val - 0.5)
                    print(f"\n---> POWER: {denoiser.manual_aggr_val}")
                else:
                    print("\n---> Error: Switch to Manual Mode ('m') first.")
            else:
                denoiser.denoise_enabled = not denoiser.denoise_enabled
                print(f"\n---> STATE: {'ON' if denoiser.denoise_enabled else 'OFF'}")
                
    except KeyboardInterrupt: 
        print("\nStopping...")
    finally:
        running = False
        if t_in.is_alive(): t_in.join()
        if t_proc.is_alive(): t_proc.join()
        if t_out.is_alive(): t_out.join()
        
        stream_in.stop_stream(); stream_in.close()
        stream_out.stop_stream(); stream_out.close()
        p.terminate()
        print("Bye!")

if __name__ == "__main__":
    main()
