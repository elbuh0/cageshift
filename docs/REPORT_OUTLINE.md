# Written report — outline (rubric: 1,500–2,500 words, 8 pts)

Target ~2,000 words. Each rubric item maps to a section; word budgets in brackets.

1. **Problem statement** [250]
   - Add-on anti-drone screens are now common. They change a vehicle's silhouette and texture.
   - Question: does a frozen open-source vision model lose its tank / not-tank call on screened vehicles from unseen footage? If so, do few real examples or SD 1.5 images from those examples recover it?
   - Why it matters: distribution shift in open-source imagery analysis; can cheap generative augmentation stand in for scarce real data?

2. **Data** [300]
   - Collection (drone frames, ground video, photo reporting, archive gap-fill), annotation fields, split-by-source design, counts table.
   - Leakage rule: no caged-test source appears in training. Biases (one conflict, damaged vehicles, ground-photo heavy).

3. **Architectural decisions** [400]
   - Frozen CLIP + linear probe vs. fine-tuning (data size, variance, cost). Zero-shot as a free baseline.
   - Balanced accuracy and per-class recall, because classes are unbalanced. Bootstrap CIs, because test sets are small.
   - Pre-registered drop threshold (`min_drop_pp`) and gated phases, so "no gap" is a valid result.
   - SD img2img (not txt2img) to preserve real cage geometry. Augmentation control to separate "SD" from "more copies".
   - Deployment: Modal (serverless GPU, scale-to-zero) vs. HF Spaces / Cloud Run. FastAPI + Gradio. Numpy probe (no pickle).

4. **Evaluation results** [450] ← paste `scripts/report_tables.py` output
   - Phase 0/1 table with CIs. State the verdict against the threshold.
   - Confounds: by platform / by angle.
   - If Phases 2–3 ran: plot + paired-comparison table. Was SD better than real-only? Better than the augmentation control?
   - Served-model numbers. Live-service stats (p50/p95 latency, cold start) from `/v1/stats`.

5. **Failure modes encountered and how you resolved them** [400] — rubric names this explicitly; give 4–6 concrete ones, e.g.
   - Caged SAM images unavailable → collapsed to binary tank / not-tank.
   - Source leakage risk → split by source + hard check.
   - SD failures (mangled vehicles, wrong class, black safety-checker outputs) → manual review + auto black filter; report the rejection rate.
   - Non-vehicle uploads get a confident tank / not-tank → CLIP scope gate; report its behaviour on your out-of-scope probe set.
   - Cold start on serverless GPU → weights baked into the image; `min_containers` trade-off.
   - Model errors you saw by eye (from the caged-error grid).

6. **Responsible deployment** [150] — model card, C2PA, rate limit, logging, dual-use scope (docs/RESPONSIBLE_SHIPPING.md).

7. **Limitations and next steps** [150] — CI width, confounds, what more data would buy.
