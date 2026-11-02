"""Whisper + LoRA + x-vector speaker projection, following TS-Whisper (Ma et al., ICASSP 2024).

Adapted from https://github.com/Aisaka0v0/TS-Whisper (MIT): the projected x-vector overwrites the
first frame of the encoder's conv2 output (a frame reserved by prepending 2 zero mel frames), and
rank-4 LoRA (with biases) is applied to every attention query/value projection.
"""
import loralib as lora
import torch
import whisper
from torch import nn


def _add_lora(model: nn.Module, rank: int = 4):
    targets = [name for name, _ in model.named_modules() if name.endswith((".query", ".value"))]
    for name in targets:
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        old = getattr(parent, attr)
        new = lora.Linear(old.in_features, old.out_features, r=rank, bias=old.bias is not None,
                          merge_weights=False)
        new.weight = old.weight
        if old.bias is not None:
            new.bias = old.bias
        setattr(parent, attr, new)


class TSWhisper(nn.Module):
    def __init__(self, name: str = "small", xvec_dim: int = 512, lora_rank: int = 4, device="cpu"):
        super().__init__()
        self.whisper = whisper.load_model(name, device=device)
        for p in self.whisper.parameters():
            p.requires_grad = False
        _add_lora(self.whisper, lora_rank)
        lora.mark_only_lora_as_trainable(self.whisper, bias="lora_only")
        self.spk_proj = nn.Linear(xvec_dim, self.whisper.dims.n_audio_state)
        self._spk = None
        self.whisper.encoder.conv2.register_forward_hook(self._inject)
        self.to(device)

    def _inject(self, module, inputs, output):
        output[:, :, 0] = self._spk
        return output

    def set_speaker(self, xvec: torch.Tensor):
        """Must be called before every encoder forward (training or decoding)."""
        self._spk = self.spk_proj(xvec)

    def forward(self, mel, xvec, tokens):
        self.set_speaker(xvec)
        return self.whisper.decoder(tokens, self.whisper.encoder(mel))

    def trainable_state_dict(self):
        return {k: v for k, v in self.state_dict().items()
                if "lora_" in k or k.startswith("spk_proj") or
                (k.endswith(".bias") and any(s in k for s in (".query.", ".value.")))}
