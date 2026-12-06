"""Modal deployment: one experiment job (GPU, batch) + one web service (FastAPI + Gradio).

  modal volume put cageshift-data ./dataset /dataset            # images + manifest.csv
  modal run modal_app.py::experiment                            # Phases 0-3, writes artifacts to the volume
  modal deploy modal_app.py                                     # live URL; picks up the latest run on container start
  modal app logs cageshift                                      # request logs (one JSON line per request)

Env vars read at deploy time (shell):
  CAGESHIFT_GPU=T4|none     GPU for the web service (default T4; "none" = CPU, cheaper, ~1-2 s/image)
  CAGESHIFT_MIN_CONTAINERS  0 (default; cold start on first request) or 1 (always warm — costs money every hour)
"""
from __future__ import annotations
import os
from pathlib import Path
import modal

HERE = Path(__file__).resolve().parent
VOL_PATH = "/vol"
DATA_ROOT, ARTIFACTS = f"{VOL_PATH}/dataset", f"{VOL_PATH}/artifacts"
HF_CACHE = "/models"

# config.yaml is read on your machine. Inside Modal's image-build steps the file is not there yet,
# so fall back to the values passed in through the environment / defaults (they are only used to define the image).
BACKBONE_ID = os.environ.get("CAGESHIFT_BACKBONE_ID", "openai/clip-vit-large-patch14")
SD_ID = os.environ.get("CAGESHIFT_SD_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
for _p in (HERE / "config.yaml", Path("/root/config.yaml")):
    if _p.exists():
        import yaml
        _cfg = yaml.safe_load(_p.read_text())
        BACKBONE_ID = _cfg["model"]["backbone"].split(":", 1)[1]
        SD_ID = _cfg["sd"]["model"]
        break

SERVE_GPU = os.environ.get("CAGESHIFT_GPU", "T4")
SERVE_GPU = None if SERVE_GPU.lower() == "none" else SERVE_GPU
MIN_CONTAINERS = int(os.environ.get("CAGESHIFT_MIN_CONTAINERS", "0"))

app = modal.App("cageshift")
vol = modal.Volume.from_name("cageshift-data", create_if_missing=True)


def _download_backbone(model_id: str):
    from transformers import AutoModel, AutoProcessor
    AutoModel.from_pretrained(model_id); AutoProcessor.from_pretrained(model_id)


def _download_sd(model_id: str):
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline
    StableDiffusionImg2ImgPipeline.from_pretrained(model_id, torch_dtype=torch.float16)


base = (modal.Image.debian_slim(python_version="3.11")
        .pip_install_from_requirements(str(HERE / "requirements.txt"))
        .env({"HF_HOME": HF_CACHE, "TOKENIZERS_PARALLELISM": "false"})
        .run_function(_download_backbone, kwargs={"model_id": BACKBONE_ID}))   # weights baked in -> faster cold start
serve_image = base.add_local_python_source("cageshift", "service").add_local_file(HERE / "config.yaml", "/root/config.yaml")
train_image = (base.run_function(_download_sd, kwargs={"model_id": SD_ID})
               .add_local_python_source("cageshift", "service").add_local_file(HERE / "config.yaml", "/root/config.yaml"))


# ---------------------------------------------------------------- experiment (batch job)
@app.function(image=train_image, gpu="T4", volumes={VOL_PATH: vol}, timeout=4 * 3600,
              secrets=[modal.Secret.from_name("cageshift-c2pa", required_keys=["C2PA_CERT_CHAIN_PEM", "C2PA_PRIVATE_KEY_PEM"])])
def experiment(force_phases_2_3: bool = False, skip_sd: bool = False) -> dict:
    """Run Phases 0-3 on /vol/dataset; write artifacts to /vol/artifacts; point the service at the new run."""
    from cageshift import load_config
    from cageshift.experiment import run
    cfg = load_config("/root/config.yaml")
    if force_phases_2_3:
        cfg["experiment"]["force_phases_2_3"] = True
    vol.reload()
    R = run(cfg, DATA_ROOT, ARTIFACTS, log=lambda m: print(m, flush=True), run_sd=not skip_sd)
    vol.commit()
    return {"run_id": R["run_id"], "phase1_drop": R["phase1"]["drop"], "served": {
        k: R["served"][k]["bal_acc"] for k in ("test_clean", "test_caged")}}


# ---------------------------------------------------------------- web service
@app.cls(image=serve_image, gpu=SERVE_GPU, volumes={VOL_PATH: vol}, timeout=60,
         min_containers=MIN_CONTAINERS, max_containers=1,     # 1 container: global rate limit + Gradio session stickiness + cost cap
         scaledown_window=300,
         secrets=[modal.Secret.from_name("cageshift-api")])    # holds CAGESHIFT_API_KEY ("" = API open)
@modal.concurrent(max_inputs=16)
class Service:
    @modal.enter()
    def load(self):
        import logging
        from cageshift import load_config
        from cageshift.backbone import Backbone
        from cageshift.inference import Predictor, current_run_dir
        from cageshift.probe import LinearProbe
        self.cfg = load_config("/root/config.yaml")
        vol.reload()
        self.run_dir, self.predictor = current_run_dir(ARTIFACTS), None
        if self.run_dir is None:
            logging.getLogger("cageshift").error("no artifacts/current.json — service starts degraded; run the experiment")
            return
        probe = LinearProbe.load(self.run_dir / "probe")
        self.predictor = Predictor(Backbone(probe.meta["backbone"]), probe, self.cfg["serve"]["ood_threshold"])
        print(f'{{"svc":"cageshift","event":"model_loaded","run_id":"{probe.meta["run_id"]}","gpu":"{SERVE_GPU}"}}', flush=True)

    @modal.asgi_app()
    def web(self):
        from service.app import build_app
        return build_app(self.predictor, self.cfg, run_dir=self.run_dir)


@app.local_entrypoint()
def main():
    print(experiment.remote())
