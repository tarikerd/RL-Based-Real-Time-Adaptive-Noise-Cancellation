# ~/ancproject/test_mic.py
# Simple Microphone Test Script
# Verifies PyAudio configuration and audio I/O latency.
import pyaudio
import sys
import time
import numpy as np

CHUNK = 2048
SR = 16000

p = pyaudio.PyAudio()

print("🎙️ SIMPLE MICROPHONE TEST")
print("-----------------------")
print(f"Sample Rate: {SR}")
print(f"Chunk Size: {CHUNK}")
print("Press Ctrl+C to stop...\n")

try:
    stream = p.open(format=pyaudio.paFloat32,
                    channels=1,
                    rate=SR,
                    input=True,
                    output=True,
                    frames_per_buffer=CHUNK)

    print("🔊 Speak now... (Audio is being looped back directly)")
    
    while True:
        # Read from microphone
        data = stream.read(CHUNK, exception_on_overflow=False)
        
        # Write to speakers (Loopback)
        stream.write(data)
        
        # Visual Feedback (Volume Bar)
        audio = np.frombuffer(data, dtype=np.float32)
        vol = np.abs(audio).mean()
        bars = "#" * int(vol * 100)
        sys.stdout.write(f"\rVolume Level: {bars:<50}")
        sys.stdout.flush()
        
except KeyboardInterrupt:
    print("\n\nTest finished.")
except Exception as e:
    print(f"\nError: {e}")
finally:
    try:
        stream.stop_stream()
        stream.close()
        p.terminate()
    except:
        pass
