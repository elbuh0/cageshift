"""Frozen image backbones (CLIP / DINOv2) with an embedding cache."""
from __future__ import annotations
import hashlib, os
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

# Zero-shot prompts. Classification prompts are the Phase 0 baseline; scope prompts drive the OOD gate.
CLASS_PROMPTS = {
    1: ["a photo of a tank", "a photo of a main battle tank", "a drone video frame of a tank"],
    0: ["a photo of an armored personnel carrier", "a photo of an infantry fighting vehicle",
        "a photo of a mobile surface-to-air missile launcher", "a drone video frame of an armored vehicle"],
}
IN_SCOPE = ["a photo of an armored military vehicle", "a drone video frame of an armored military vehicle",
            "a photo of a military truck", "a photo of a rocket launcher vehicle",
            "a photo of a tank with a metal cage on top", "a photo of a destroyed armored vehicle"]
OUT_SCOPE = ["a photo of a civilian car", "a photo of a delivery van", "a photo of a tractor", "a photo of a person",
             "a photo of an animal", "a landscape photo", "a screenshot of text", "a photo of food",
             "a photo of a building", "a cartoon", "a toy model", "a blank image"]


def load_img(p) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")


class Backbone:
    def __init__(self, spec: str, device: str | None = None):
        import torch
        self.spec = spec
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        kind, mid = spec.split(":", 1)
        self.kind = kind
        if kind == "clip":
            from transformers import CLIPModel, CLIPProcessor
            self.model = CLIPModel.from_pretrained(mid, torch_dtype=self.dtype).to(self.device).eval()
            self.proc = CLIPProcessor.from_pretrained(mid)
        elif kind == "dino":
            from transformers import AutoImageProcessor, AutoModel
            self.model = AutoModel.from_pretrained(mid, torch_dtype=self.dtype).to(self.device).eval()
            self.proc = AutoImageProcessor.from_pretrained(mid)
        else:
            raise ValueError(f"unknown backbone kind '{kind}'")

    @property
    def has_text(self) -> bool:
        return self.kind == "clip"

    def embed_images(self, imgs: list[Image.Image], bs: int = 16) -> np.ndarray:
        import torch, torch.nn.functional as F
        out = []
        with torch.no_grad():
            for i in range(0, len(imgs), bs):
                x = self.proc(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
                if self.kind == "clip":
                    # explicit path: works whether get_image_features returns a tensor (transformers 4.x)
                    # or an output object (transformers 5.x)
                    f = self.model.visual_projection(self.model.vision_model(pixel_values=x).pooler_output)
                else:
                    f = self.model(pixel_values=x).pooler_output
                out.append(F.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, 0))

    def embed_texts(self, txts: list[str]) -> np.ndarray:
        import torch, torch.nn.functional as F
        if not self.has_text:
            raise RuntimeError("backbone has no text tower")
        with torch.no_grad():
            t = self.proc(text=txts, return_tensors="pt", padding=True).to(self.device)
            out = self.model.text_model(input_ids=t["input_ids"], attention_mask=t.get("attention_mask"))
            return F.normalize(self.model.text_projection(out.pooler_output).float(), dim=-1).cpu().numpy()

    def logit_scale(self) -> float:
        return float(self.model.logit_scale.exp().item()) if self.has_text else 100.0


class EmbeddingCache:
    """npz cache keyed by file path + mtime + size, one file per backbone."""

    def __init__(self, backbone: Backbone, cache_dir: str | Path):
        self.bb = backbone
        self.path = Path(cache_dir) / f"emb_{hashlib.md5(backbone.spec.encode()).hexdigest()[:8]}.npz"
        self.store = dict(np.load(self.path)) if self.path.exists() else {}

    @staticmethod
    def key(p) -> str:
        st = os.stat(p)
        return f"{p}|{int(st.st_mtime)}|{st.st_size}"

    def embed_paths(self, paths: list[str], bs: int = 16) -> np.ndarray:
        keys = [self.key(p) for p in paths]
        todo = [(p, k) for p, k in zip(paths, keys) if k not in self.store]
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]
            for (_, k), e in zip(chunk, self.bb.embed_images([load_img(p) for p, _ in chunk])):
                self.store[k] = e
        if todo:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(self.path, **self.store)
        return np.stack([self.store[k] for k in keys])
