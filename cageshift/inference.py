"""Single-image prediction with a scope (out-of-distribution) gate. Used by the service and the notebook."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image

from .backbone import IN_SCOPE, OUT_SCOPE, Backbone
from .probe import LinearProbe


def current_run_dir(artifacts: str | Path) -> Path | None:
    a = Path(artifacts); ptr = a / "current.json"
    if not ptr.exists():
        return None
    return a / "runs" / json.loads(ptr.read_text())["run_id"]


class Predictor:
    def __init__(self, backbone: Backbone, probe: LinearProbe, ood_threshold: float = 0.5):
        if probe.meta.get("backbone") and probe.meta["backbone"] != backbone.spec:
            raise ValueError(f"probe trained on {probe.meta['backbone']} but backbone is {backbone.spec}")
        self.bb, self.probe, self.ood_threshold = backbone, probe, ood_threshold
        self._scope = None
        if backbone.has_text:
            self._scope = (backbone.embed_texts(IN_SCOPE + OUT_SCOPE), len(IN_SCOPE), backbone.logit_scale())

    def in_scope_prob(self, emb: np.ndarray) -> float | None:
        if self._scope is None:
            return None
        T, n_in, scale = self._scope
        z = scale * (emb @ T.T); z = np.exp(z - z.max()); z /= z.sum()
        return float(z[:n_in].sum())

    def predict(self, img: Image.Image) -> dict:
        emb = self.bb.embed_images([img.convert("RGB")])[0]
        p_in = self.in_scope_prob(emb)
        p_tank = float(self.probe.p_tank(emb[None])[0])
        in_scope = p_in is None or p_in >= self.ood_threshold
        return {
            "label": ("tank" if p_tank >= 0.5 else "not_tank") if in_scope else "out_of_scope",
            "p_tank": round(p_tank, 4),
            "p_in_scope": None if p_in is None else round(p_in, 4),
            "in_scope": bool(in_scope),
            "model_run_id": self.probe.meta.get("run_id"),
        }
