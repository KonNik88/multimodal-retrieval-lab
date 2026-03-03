from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import torch
from PIL import Image

import open_clip


def _l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


@dataclass
class ClipEncoder:
    model_name: str
    pretrained: str
    device: str = "cpu"
    use_fp16: bool = False

    _model: Optional[torch.nn.Module] = None
    _preprocess: Optional[object] = None
    _tokenizer: Optional[object] = None
    _device_t: Optional[torch.device] = None

    def load(self) -> "ClipEncoder":
        if self._model is not None:
            return self

        dev = self.device.lower()
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"

        self._device_t = torch.device(dev)

        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name=self.model_name,
            pretrained=self.pretrained,
            device=self._device_t,
        )
        tokenizer = open_clip.get_tokenizer(self.model_name)

        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = tokenizer
        return self

    @property
    def embedding_dim(self) -> int:
        self.load()
        # encode a dummy to infer dim
        with torch.inference_mode():
            tokens = self._tokenizer(["test"]).to(self._device_t)
            feats = self._model.encode_text(tokens)
        return int(feats.shape[-1])

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        self.load()
        tokens = self._tokenizer([text]).to(self._device_t)

        use_amp = bool(self.use_fp16 and self._device_t.type == "cuda")
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            feats = self._model.encode_text(tokens)
            feats = _l2_normalize(feats)

        return feats.detach().cpu().to(torch.float32).numpy()[0]

    @torch.inference_mode()
    def encode_image_pil(self, img: Image.Image) -> np.ndarray:
        self.load()
        x = self._preprocess(img.convert("RGB")).unsqueeze(0).to(self._device_t)

        use_amp = bool(self.use_fp16 and self._device_t.type == "cuda")
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            feats = self._model.encode_image(x)
            feats = _l2_normalize(feats)

        return feats.detach().cpu().to(torch.float32).numpy()[0]

    def encode_image_bytes(self, raw: bytes) -> np.ndarray:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return self.encode_image_pil(img)