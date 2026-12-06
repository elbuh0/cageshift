"""Render MODEL_CARD.md (Hugging Face format) from a run's results.json. Course Slide 9 + rubric 'Model card'."""
from __future__ import annotations


def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _row(name, m):
    lo, hi = m.get("ci95", [None, None])
    ci = f"[{_pct(lo)}, {_pct(hi)}]" if lo is not None else ""
    return (f"| {name} | {m['n']} | {_pct(m['bal_acc'])} {ci} | {_pct(m['tank_recall'])} | "
            f"{_pct(m['nontank_recall'])} |")


def render(R: dict) -> str:
    cfg, s, p1 = R["config"], R["served"], R["phase1"]
    contact = cfg["serve"].get("contact", "TBD")
    counts = R["data_check"]["counts"]
    count_lines = "\n".join(f"| {k} | {v.get('tank', 0)} | {v.get('not_tank', 0)} |" for k, v in counts.items())
    d = p1["drop"]
    p23 = R.get("phases_2_3", {})
    p23_text = "Not run (no meaningful clean→caged gap under the pre-registered rule)." if not p23.get("ran") else (
        ("**Exploratory** (forced despite no pre-registered gap). " if p23.get("exploratory") else "")
        + "See `summary_tests.csv`: paired Wilcoxon over reference draws for real-only, real+SD and real+augmentation conditions.")
    sd_line = ""
    if p23.get("sd_total"):
        sd_line = (f"- Stable Diffusion 1.5 img2img images: {p23.get('sd_kept')} kept of {p23.get('sd_total')} generated "
                   f"(manual review). All carry a PNG `ai_generated` mark and, where a signing key was configured, a C2PA "
                   f"manifest declaring `trainedAlgorithmicMedia`. Used for **training only**.\n")
    return f"""---
license: mit
library_name: numpy
pipeline_tag: image-classification
tags: [clip, linear-probe, distribution-shift, robustness, military-vehicles, research]
base_model: {cfg['model']['backbone'].split(':', 1)[1]}
---

# cageshift — tank vs. other-armored-vehicle probe under anti-drone-screen shift

A logistic-regression probe on frozen **{cfg['model']['backbone'].split(':', 1)[1]}** image embeddings.
It labels a photo of a military vehicle as **tank** or **not_tank** (APC / IFV, SAM launcher, MLRS, military truck).
It was built to **measure** how add-on anti-drone screens (welded cages, roof screens, hedgehog-style screens) shift a frozen
model's decision. It is not meant to be a capable recogniser.

- **Run:** `{R['run_id']}` · served condition: `{s['condition']}` · training images: {s['n_train']}
- **Weights:** `probe.npz` (one weight vector + bias, plain numpy, **no pickle**) + `probe_meta.json`
- **Contact:** {contact}

## Intended use
- Course research (UCLA Extension COM SCI-X 455): measuring robustness to an appearance shift, and teaching material on evaluation under distribution shift.
- Demonstrating a deployed, logged, rate-limited model service.

## Out of scope — do NOT use for
- Targeting, fire control, battle-damage assessment, or any operational or military decision. This includes "as one input among several".
- Identifying people, units, or locations. The model sees only vehicle appearance and gives no geolocation.
- Any setting where an error has safety consequences. On ~20–30 test images per condition the error bars are tens of points wide.

## Training data
Hand-collected open-source images (drone-footage frames, ground-level video frames, photo reporting) plus reviewed
gap-fill images from public archives. Each image is annotated with source, vehicle type, screen presence and type, platform
(ground/drone) and viewing angle. Splits are by **source**: the caged test set shares no source with any training image.

| split | tank | not_tank |
|---|---|---|
{count_lines}

{sd_line}- **Excluded:** images where the vehicle is unidentifiable, and close-ups of identifiable people. Image files are **not
redistributed** (third-party copyright); the manifest lists source references only.
- **Known biases:** open-source imagery over-represents dramatic, damaged and newsworthy vehicles. It is dominated by one
conflict and a few vehicle families. Ground photos outnumber drone frames.

## Evaluation (real images only)
Balanced accuracy with 95% bootstrap CI. Recall per class.

**Served model**

| test set | n | balanced acc [95% CI] | tank recall | not-tank recall |
|---|---|---|---|---|
{_row('clean (unseen sources)', s['test_clean'])}
{_row('caged (unseen footage)', s['test_caged'])}

**Phase 1 — clean-only probe (the robustness measurement)**

| test set | n | balanced acc [95% CI] | tank recall | not-tank recall |
|---|---|---|---|---|
{_row('clean', p1['test_clean'])}
{_row('caged', p1['test_caged'])}

Drop clean→caged (cluster bootstrap by source): **{100 * d['point']:+.1f} pp** (95% CI {100 * d['lo']:+.1f} to {100 * d['hi']:+.1f}); one-sided Fisher p = {d['fisher_p_one_sided']:.3f}.
Pre-registered threshold {d['threshold_pp']} pp → gap found: **{d['gap_found']}**.

**Phases 2–3 (closing the gap):** {p23_text}

## Limitations and failure modes
- **Small test sets.** Read the confidence intervals; differences under ~15 points are usually noise here.
- **Confounds.** The clean and caged sets differ in platform and angle mix as well as in screens. See `by_platform` and `by_angle` in `results.json`.
- **Binary output only.** There is no "unknown vehicle" class. Trucks, tractors and civilian vehicles can still be forced into tank/not_tank if they pass the scope gate.
- **Scope gate is heuristic.** The deployed service rejects images whose CLIP zero-shot P(armored vehicle) is below {cfg['serve']['ood_threshold']}. Adversarial or unusual photos can pass it, and real vehicles in odd views can fail it.
- **Not adversarially robust.** Crafted perturbations will flip predictions. No defence is implemented.
- **Screen taxonomy is coarse.** Cages, roof screens and hedgehog screens are pooled unless `data.screen_types` is set.

## How to reproduce
`modal run modal_app.py::experiment` (or the Colab notebook) with the same `config.yaml` and manifest. Seed {cfg['experiment']['seed']}.
"""
