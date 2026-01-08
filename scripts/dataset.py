# ~/ancproject/scripts/dataset.py
import os
import random
import torch
import torchaudio
from torch.utils.data import Dataset
import torch.nn.functional as F

#######################################################################
# AudioPairDataset
# ----------------
# Her örnek için 3 tip bilgi okur:
#   1) Noisy wav
#   2) Clean wav
#   3) Transcript (.txt)
#   4) Noise log dosyasından: noise_type + snr_db
#
# ÖNEMLİ:
#   - Noisy ve clean HER ZAMAN AYNI ZAMAN ARALIĞINDAN
#     alınacak şekilde CROP edilir.
#   - segment_len: sabit uzunluk (ör: 16000 = 1 saniye @16kHz)
#######################################################################


class AudioPairDataset(Dataset):
    def __init__(
        self,
        noisy_dir: str,
        clean_dir: str,
        sample_rate: int = 16000,
        transform=None,
        meta_path: str | None = None,
        segment_len: int = 16000,  # 1 saniye @16kHz
    ):
        super().__init__()
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.sample_rate = sample_rate
        self.transform = transform
        self.segment_len = segment_len

        # Sadece .wav dosyalarını topla
        self.files = sorted(
            [f for f in os.listdir(noisy_dir) if f.lower().endswith(".wav")]
        )

        # Noise log dosyası (opsiyonel)
        # id -> (noise_type, snr_db)
        self.meta = {}
        if meta_path is not None and os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 3:
                        continue
                    utt_id, noise_type, snr_str = parts
                    try:
                        snr = float(snr_str)
                    except ValueError:
                        snr = -100.0
                    self.meta[utt_id] = (noise_type, snr)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        wav_name = self.files[idx]              # "p270_001.wav"
        utt_id, _ = os.path.splitext(wav_name)  # "p270_001"

        noisy_path = os.path.join(self.noisy_dir, wav_name)
        clean_path = os.path.join(self.clean_dir, wav_name)

        # Transcript (opsiyonel) -> noisy_dir / p270_001.txt
        txt_path = os.path.join(self.noisy_dir, utt_id + ".txt")
        transcript = ""
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                transcript = f.read().strip()

        # wav oku
        noisy, sr_noisy = torchaudio.load(noisy_path)  # [1, Tn]
        clean, sr_clean = torchaudio.load(clean_path)  # [1, Tc]

        # 16 kHz'e resample
        if sr_noisy != self.sample_rate:
            noisy = torchaudio.functional.resample(noisy, sr_noisy, self.sample_rate)
        if sr_clean != self.sample_rate:
            clean = torchaudio.functional.resample(clean, sr_clean, self.sample_rate)

        # Uzunlukları eşitle (ikisini de minimuma kırp)
        Tn = noisy.shape[-1]
        Tc = clean.shape[-1]
        T = min(Tn, Tc)
        noisy = noisy[..., :T]
        clean = clean[..., :T]

        # Opsiyonel augmentation (noisy tarafına)
        if self.transform is not None:
            noisy = self.transform(noisy)

        # Sabit uzunluk: segment_len
        L = self.segment_len
        if L is not None:
            if T > L:
                # ORTAK start: noisy ve clean aynı yerden crop
                start = random.randint(0, T - L)
                end = start + L
                noisy = noisy[..., start:end]
                clean = clean[..., start:end]
            elif T < L:
                # Kısaysa ikisini de aynı şekilde pad'le
                pad_len = L - T
                noisy = F.pad(noisy, (0, pad_len))
                clean = F.pad(clean, (0, pad_len))
            # T == L ise zaten tamam

        # Meta bilgisi (noise_type + snr_db)
        noise_type, snr_db = self.meta.get(utt_id, ("unknown", -100.0))

        return noisy, clean, utt_id, transcript, noise_type, snr_db
