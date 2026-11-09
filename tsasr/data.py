import json
import random

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim

# Two zero mel frames become one encoder frame after conv2 (stride 2); TSWhisper overwrites it
# with the speaker embedding.
N_PLACEHOLDER_FRAMES = 2


def load_manifest(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_mel(audio_path):
    audio, sr = sf.read(audio_path, dtype="float32")
    assert sr == 16000
    mel = log_mel_spectrogram(torch.from_numpy(audio))
    mel = torch.cat([torch.zeros(mel.size(0), N_PLACEHOLDER_FRAMES), mel], dim=1)
    return pad_or_trim(mel, N_FRAMES)


def load_xvec(path):
    return torch.tensor(np.load(path), dtype=torch.float).reshape(-1)


class TSASRDataset(Dataset):
    """One item per (mixture, target speaker) query.

    negative: "same_mixture" uses the interfering speaker's x-vector as the RSM negative;
              "random" uses a random other speaker from the manifest (ablation).
    """

    def __init__(self, records, tokenizer, negative="same_mixture", seed=0):
        self.records = records
        self.tok = tokenizer
        self.negative = negative
        self.seed = seed
        self.epoch = 0
        self.spk2xvec = {}
        for r in records:
            self.spk2xvec[r["target_spk"]] = r["target_xvec"]
            self.spk2xvec[r["interf_spk"]] = r["interf_xvec"]

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        """Random negatives depend only on (seed, epoch, index), independent of workers and resumes."""
        self.epoch = epoch

    def __getitem__(self, i):
        r = self.records[i]
        tok = self.tok
        # TS-Whisper trains on lower-cased LibriSpeech text without timestamps.
        text_tokens = tok.encode(r["text"].lower())
        special = [tok.sot, tok.special_tokens["<|en|>"], tok.transcribe, tok.no_timestamps]
        y_in = special + text_tokens
        y_out = special[1:] + text_tokens + [tok.eot]
        text_mask = [0] * (len(special) - 1) + [1] * len(text_tokens) + [0]

        if self.negative == "same_mixture":
            neg_xvec = r["interf_xvec"]
        else:
            others = [s for s in self.spk2xvec if s not in (r["target_spk"], r["interf_spk"])]
            rng = random.Random(f"{self.seed}-{self.epoch}-{i}")
            neg_xvec = self.spk2xvec[rng.choice(others)]

        return {
            "mel": load_mel(r["audio_path"]),
            "xvec": load_xvec(r["target_xvec"]),
            "neg_xvec": load_xvec(neg_xvec),
            "y_in": torch.tensor(y_in),
            "y_out": torch.tensor(y_out),
            "text_mask": torch.tensor(text_mask, dtype=torch.float),
            "rsm_valid": float(r["text"] != r["interf_text"]),
        }


def collate(batch):
    return {
        "mel": torch.stack([b["mel"] for b in batch]),
        "xvec": torch.stack([b["xvec"] for b in batch]),
        "neg_xvec": torch.stack([b["neg_xvec"] for b in batch]),
        "y_in": pad_sequence([b["y_in"] for b in batch], batch_first=True, padding_value=0),
        "y_out": pad_sequence([b["y_out"] for b in batch], batch_first=True, padding_value=-100),
        "text_mask": pad_sequence([b["text_mask"] for b in batch], batch_first=True, padding_value=0),
        "rsm_valid": torch.tensor([b["rsm_valid"] for b in batch]),
    }
