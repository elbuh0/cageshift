import sys, zlib
from pathlib import Path
import numpy as np, pandas as pd, pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cageshift import load_config


class FakeBackbone:
    """Pixel-statistics 'embedding' so tests run on CPU in seconds without model downloads."""
    spec, kind, has_text = "fake:pixels", "fake", True

    def embed_images(self, imgs, bs=16):
        a = np.stack([np.asarray(im.convert("RGB").resize((8, 8))).astype(np.float32).ravel() for im in imgs]) - 128
        return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)

    def embed_texts(self, txts):
        v = np.stack([np.random.default_rng(zlib.crc32(t.encode())).normal(size=192) for t in txts])
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def logit_scale(self):
        return 100.0


def make_dataset(root: Path, seed=0, leak=False):
    rng = np.random.default_rng(seed); rows = []; n = 0
    root.mkdir(parents=True, exist_ok=True)
    for split, caged, cnt in [("train", False, 40), ("val", False, 12), ("test_clean", False, 20),
                              ("test_caged", True, 22), ("caged_ref", True, 20)]:
        for i in range(cnt):
            veh = ["tank", "apc", "ifv", "sam"][i % 4] if i % 4 else "tank"
            base = np.array([200, 60, 60]) if veh == "tank" else np.array([60, 60, 200])
            img = rng.normal(base, 90, (48, 48, 3))
            if caged:
                img[::3, :, 1] += 140; img[:, ::3, 1] += 140
            f = f"img{n:03d}.png"; Image.fromarray(np.clip(img, 0, 255).astype("uint8")).save(root / f)
            src = "train_vid0" if (leak and split == "test_caged" and i == 0) else f"{split}_vid{i // 3}"
            rows.append(dict(file=f, source=src, vehicle=veh, caged="yes" if caged else "no",
                             platform=["ground", "drone"][i % 2], angle=["front", "side", "top"][i % 3],
                             split=split, screen_type=("hedgehog" if i % 2 else "cage") if caged else ""))
            n += 1
    pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
    return root


@pytest.fixture
def cfg():
    c = load_config()
    c["experiment"].update(n_boot=200, n_repeats=3, k_shots=[5, 10])
    return c


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path / "dataset")


@pytest.fixture
def fake_bb():
    return FakeBackbone()
