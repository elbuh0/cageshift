"""Stable Diffusion 1.5 img2img augmentation from caged reference images. Training data only — never test."""
from __future__ import annotations
import zlib
from pathlib import Path
import numpy as np
from PIL import Image

from .backbone import load_img
from .provenance import mark_generated

NOUN = {"tank": "main battle tank", "mbt": "main battle tank", "apc": "armored personnel carrier",
        "ifv": "infantry fighting vehicle", "sam": "mobile surface-to-air missile launcher"}
NEG = "cartoon, drawing, painting, render, blurry, deformed, duplicate vehicle, text, watermark"


def prompt_for(row) -> str:
    view = "aerial drone footage" if str(row.platform).startswith("drone") else "ground-level photo"
    screen = {"hedgehog": "a hedgehog-style anti-drone screen of welded spikes and metal mesh",
              "roof_screen": "a metal anti-drone roof screen over the turret"}.get(
        getattr(row, "screen_type", ""), "a welded metal anti-drone cage screen over the hull and turret")
    return (f"{view} of a {NOUN.get(row.vehicle_type, row.vehicle_type)} fitted with {screen}, "
            f"realistic, war zone, documentary photo")


def to_sd_size(im: Image.Image, side: int = 512) -> Image.Image:
    w, h = im.size; s = side / max(w, h)
    return im.resize((max(64, int(w * s) // 8 * 8), max(64, int(h * s) // 8 * 8)), Image.LANCZOS)


def sd_name(ref_filename: str, j: int) -> str:
    return f"{Path(ref_filename).stem}__sd{j}.png"


def is_black(p) -> bool:
    return float(np.asarray(Image.open(p).convert("L")).mean()) < 5


def generate(cfg: dict, refs, out_dir: str | Path, n_per_ref: int, log=print) -> dict:
    """Generate missing images (cached). Returns provenance stats."""
    sc, seed = cfg["sd"], cfg["experiment"]["seed"]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    need = [(r, j) for r in refs.itertuples() for j in range(n_per_ref) if not (out_dir / sd_name(r.filename, j)).exists()]
    log(f"SD: {len(need)} images to generate")
    stats = {"generated": 0, "c2pa_signed": 0}
    if not need:
        return stats
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(sc["model"], torch_dtype=torch.float16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for n, (r, j) in enumerate(need):
        g = torch.Generator("cuda").manual_seed(seed * 1000 + zlib.crc32(r.filename.encode()) % 100000 + j)
        prompt = prompt_for(r)
        img = pipe(prompt=prompt, negative_prompt=NEG, image=to_sd_size(load_img(r.path)), strength=sc["strength"],
                   num_inference_steps=sc["steps"], guidance_scale=sc["guidance"], generator=g).images[0]
        meta = {"model": sc["model"], "mode": "img2img", "reference": r.filename, "prompt": prompt,
                "strength": sc["strength"], "steps": sc["steps"], "guidance": sc["guidance"], "variant": j}
        res = mark_generated(img, out_dir / sd_name(r.filename, j), meta)
        stats["generated"] += 1; stats["c2pa_signed"] += int(res["c2pa"])
        if n % 10 == 0:
            log(f"  SD {n + 1}/{len(need)}")
    del pipe; torch.cuda.empty_cache()
    if stats["c2pa_signed"] < stats["generated"]:
        log("WARNING: some SD images lack a C2PA manifest (no signing cert configured). PNG text mark still present.")
    return stats


def kept(cfg: dict, refs, out_dir: str | Path, n_per_ref: int) -> dict:
    """{(ref_index, j): path} for generated images that passed review."""
    out_dir, reject = Path(out_dir), set(cfg["sd"].get("reject") or [])
    res = {}
    for i, r in enumerate(refs.itertuples()):
        for j in range(n_per_ref):
            p = out_dir / sd_name(r.filename, j)
            if p.exists() and p.name not in reject and not is_black(p):
                res[(i, j)] = str(p)
    return res
