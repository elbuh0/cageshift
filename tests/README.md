# cageshift

**Do add-on anti-drone screens (welded cages, roof screens, hedgehog screens) break a frozen vision model's "tank vs. other military vehicle" call, and can a few real caged images, or Stable Diffusion 1.5 images made from them, fix it?**
Model: CLIP ViT-L/14 (frozen) + logistic-regression probe. **Live demo: https://elbuh0--cageshift-service-web.modal.run/ui** · API docs: [`/docs`](https://elbuh0--cageshift-service-web.modal.run/docs) · Model card: https://huggingface.co/ja-26/cageshift-probe

> Research demo for UCLA Extension COM SCI-X 455 (Generative AI). **Not for targeting or any operational use.** See [Limitations](#limitations).
> First request after idle takes ~30–60 s (serverless cold start); then ~1–2 s per image.

## Results
192 hand-annotated images (tank 99 / not-tank 93), split by source; the caged test set shares no source with any training image. Balanced accuracy, 95% CI from a bootstrap that resamples whole sources.

| model | clean test (n=34) | caged test (n=48) | drop clean→caged |
|---|---|---|---|
| CLIP zero-shot (baseline) | 79.4 [65.6, 91.2] | 81.2 [69.4, 91.0] | −1.8 pp [−19.0, +15.3] |
| **Probe, clean-only (served)** | **97.1** [90.5, 100.0] | **83.3** [66.7, 96.2] | **+13.7 pp** [−0.5, +30.9] |

| drop, controlled comparisons | pp [95% CI] |
|---|---|
| combat footage only (no archive photos) | +16.7 [+3.9, +33.5] |
| combat **drone** footage on both sides | +25.0 [0.0, +50.0] |
| tank + APC only (same vehicle types in both sets) | +7.1 [−5.3, +20.0] |

**Findings**
* Pre-registered rule (drop ≥ 10 pp with CI excluding 0): **not met** (+13.7, CI −0.5 to +30.9). The same-origin comparison shows a real drop (+16.7, CI +3.9 to +33.5).
* **All four missed caged tanks are drone frames** (3 videos); no ground-level caged tank and no clean drone tank was missed. Three further errors are caged Buk SAMs from one source.
* Exploratory: adding 20 real caged references raises caged accuracy by **+5.8 pp (10/10 draws)**, at a cost in clean accuracy.
* **SD 1.5 adds nothing beyond the real references.** 53% of 155 img2img images were rejected on review (most often the cage vanished; 85% rejected for drone references). With reviewed images, real+SD vs. real alone: −0.2 to +1.5 pp at k=5–10, **−5.6 pp at k=20 with 5 SD per reference** (0/10, p=0.002). Simple crop/flip/colour copies hurt as much (−8.1 pp).

## Architecture
```mermaid
flowchart LR
  subgraph Data["Modal Volume: cageshift-data"]
    M[manifest.csv + frames]:::d
    A[artifacts/runs/RUN_ID<br/>results.json · probe.npz · MODEL_CARD.md]:::d
  end
  subgraph Job["modal run ::experiment  (T4, batch)"]
    L[load + leakage check] --> E[CLIP embeddings<br/>cached]
    E --> P0[Phase 0 zero-shot]
    E --> P1[Phase 1 clean-only probe<br/>clean vs caged gap + CI]
    P1 -- gap / exploratory --> P2[Phase 2 + k real caged refs]
    P2 --> P3[Phase 3 + SD1.5 img2img<br/>C2PA-signed, reviewed<br/>vs. augmentation control]
  end
  subgraph Svc["modal deploy  (Service, 1 container)"]
    F[FastAPI: /v1/predict · /health · /v1/stats · /v1/model-card]
    G[Gradio UI /ui]
    O[scope gate: CLIP zero-shot<br/>'military vehicle?']
    F --> O --> PR[probe → tank / not_tank]
    G --> O
  end
  M --> L
  P3 --> A
  P1 --> A
  A -- container start --> F
  A -- scripts/push_to_hub.py --> HF[(HF Hub model card)]
  U((user / curl)) --> F
  U --> G
```
**Why a frozen backbone + linear probe:** with ~190 images, fine-tuning would overfit and turn noise into "effects"; a probe trains in milliseconds, so 10 repeats × 3 k × 5 conditions are cheap; the weights are one vector saved as plain numpy (no pickle from disk or Hub).

## Models and tools
| part | choice |
|---|---|
| backbone | `openai/clip-vit-large-patch14` (frozen; DINOv2 switchable in `config.yaml`) |
| classifier | scikit-learn logistic regression, class-balanced, C tuned on val |
| generator | `stable-diffusion-v1-5` img2img via diffusers (training augmentation only, never test) |
| provenance | C2PA manifest (`c2pa-python`) + PNG text mark on every generated image |
| serving | Modal (serverless GPU) · FastAPI · Gradio |
| stats | source-clustered bootstrap CIs, Fisher exact, paired Wilcoxon |

## Repo layout
```
cageshift/      experiment code (data, backbone, probe, stats, sd, provenance, experiment, inference, modelcard)
service/app.py  FastAPI + Gradio app (platform-agnostic)
modal_app.py    Modal: experiment job + web service
config.yaml     single config (data columns, thresholds, SD rejects, served model)
notebooks/      cageshift_colab.ipynb (runs everything: Colab or Modal path) · gapfill_v4.ipynb (Wikimedia gap-fill, no duplicates)
scripts/        build_manifest.py · prepare_drive.py · make_c2pa_certs.py · push_to_hub.py · report_tables.py
tests/          23 tests: stats, leakage, full run with a fake backbone, malformed/adversarial uploads, C2PA, no-GPU path
docs/           REPORT_OUTLINE.md · RESPONSIBLE_SHIPPING.md · SUBMISSION.md · manifest_template.csv
```

## Run it
Easiest: open `notebooks/cageshift_colab.ipynb` in Colab and run top to bottom (section 4A on a Colab GPU, or 4B on Modal if Colab has none). Command line:
```bash
pip install -r requirements.txt
export MODAL_TOKEN_ID=… MODAL_TOKEN_SECRET=…                # from modal.com → Settings → API tokens
python scripts/build_manifest.py /path/to/data              # annotations.xlsx -> manifest.csv (+ leakage check)
modal volume put cageshift-data /path/to/data/frames /dataset/frames
modal volume put cageshift-data /path/to/data/manifest.csv /dataset/manifest.csv
modal run modal_app.py::experiment --force-phases-2-3       # Phases 0-3 on a T4
modal deploy modal_app.py                                   # live app
curl -F file=@tank.jpg https://elbuh0--cageshift-service-web.modal.run/v1/predict
```
Secrets (never in code): `cageshift-c2pa` (signing key, see `scripts/make_c2pa_certs.py`) and `cageshift-api` (optional API key). Tests: `pytest -q` (CPU, no downloads).

**New data (e.g. hedgehog screens):** add rows to `annotations.xlsx`, rebuild the manifest, re-run. The leakage check refuses to run if a caged-test source appears in training; `data.screen_types: [hedgehog]` evaluates one screen type alone.

## Limitations
* **Small test sets** (34 clean / 48 caged, 31 / 23 sources): CIs are 30–50 pp wide; differences under ~15 pp are usually noise.
* **Confounds:** the clean test set is 65% drone vs. 31% for caged, and one-third archive (Wikimedia) photos; only the controlled comparisons above remove these.
* **Binary output, no "unknown vehicle" class.** The scope gate is a CLIP heuristic and can be fooled. Not adversarially robust.
* **Training data bias:** open-source imagery from one conflict, over-representing dramatic or damaged vehicles; all 13 gap-filled Wikimedia training tanks are T-72s.
* **SD 1.5 cannot draw anti-drone cages reliably,** especially from above.
* **What I would fix next:** collect more caged drone footage from more sources (the CI width is the main problem); adapt the generator to the concept (textual inversion / LoRA, ControlNet for cage geometry) and filter automatically (CLIP score + a vision-model judge validated against the 155 hand-labelled SD images); add an "other vehicle" class.

## Responsible shipping
Model card (HF Hub + `/v1/model-card`), C2PA provenance on generated images, rate limiting, one JSON log line per request (no images or raw IPs stored), adversarial-input tests, no keys in code. Mapping to the course checklist: [docs/RESPONSIBLE_SHIPPING.md](docs/RESPONSIBLE_SHIPPING.md). Images are not redistributed; the manifest keeps source references only.

## License
Code, probe weights and model card: MIT. Images: third-party, not included.
