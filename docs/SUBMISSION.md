# Submission checklist — due Sunday 11:59 PM PT (Monday 08:59 Zurich)

Rubric (30 pts): deployed app 8 · GitHub repo 6 · written report 8 · model card on HF Hub 4 · technical quality 4.
Do the steps in order; each takes 5–15 minutes.

## 1. Fill the three placeholders (2 min)
| file | replace | with |
|---|---|---|
| `LICENSE` | `YOUR NAME` | your name |
| `config.yaml` → `serve.contact` | `YOUR NAME <you@example.com>` | your name + email shown in the model card |
| `README.md` (line 4) | `YOUR_HF_USER` | your Hugging Face username (after step 4) |
| `notebooks/cageshift_colab.ipynb` → section 1 | `YOUR_USER` in `GITHUB_REPO` | your GitHub username |

## 2. Deployed app — 8 pts (Colab, section 1 → 4B-1 → 8)
```python
os.environ["MODAL_TOKEN_ID"] = userdata.get("MODAL_TOKEN_ID")
os.environ["MODAL_TOKEN_SECRET"] = userdata.get("MODAL_TOKEN_SECRET")
%cd /content/cageshift
!modal deploy modal_app.py
```
Check in a browser (first load ≤ 60 s):
* https://elbuh0--cageshift-service-web.modal.run/health → `"status": "ok"`, `"model_loaded": true`
* https://elbuh0--cageshift-service-web.modal.run/ui → upload a photo, get tank / not_tank
* For the report (adversarial inputs, Slide 9): upload 10–20 non-vehicle photos (car, tractor, toy, screenshot) and note how many return `out_of_scope`.

**Keep it alive until grading:** the app scales to zero and wakes on the first request, so it needs no babysitting. Do not stop the app in Modal. Optional: `CAGESHIFT_MIN_CONTAINERS=1 modal deploy modal_app.py` keeps one GPU warm (no cold start, but it bills every hour). Undo with a plain `modal deploy`.

Screencast (if used instead of / in addition to the URL): ≤ 3 min, real inputs + outputs: `/ui` with a clean tank, a caged tank, an APC and one non-vehicle photo; then `/docs` → POST `/v1/predict`.

## 3. GitHub repository — 6 pts
**Web upload (no git):**
1. github.com → **New repository** → `cageshift`, Public, **no** README/.gitignore/license (they're included) → Create.
2. Unzip `cageshift.zip`. In the new repo click **uploading an existing file** and drag **everything inside** the unzipped `cageshift/` folder: `cageshift/ service/ scripts/ tests/ docs/ notebooks/ modal_app.py config.yaml requirements.txt README.md LICENSE .gitignore`. (Mac: Cmd + Shift + . shows the hidden `.gitignore`.)
3. **Commit changes.**

**Or git (Colab or terminal):**
```bash
cd cageshift
git init -b main && git add . && git commit -m "cageshift capstone"
git remote add origin https://github.com/YOUR_USER/cageshift.git
git push -u origin main          # password = a GitHub personal access token, not your password
```
Never commit: `secrets/` (C2PA key), images, `artifacts/`. `.gitignore` already excludes them. Before adding your own run of the notebook: Edit → Clear all outputs.

Rubric check: requirements.txt ✓ · .gitignore ✓ · README with problem statement, architecture diagram, model/tool list, demo URL ✓.

## 4. Model card on HF Hub — 4 pts
1. huggingface.co → Settings → Access Tokens → **New token** (type: Write). Add it as Colab secret `HF_TOKEN`.
2. In Colab (after section 1 and 4B-1):
```python
RUN_ID = sorted((OUT_DIR / "runs").iterdir())[-1].name        # 20261206T164447Z = the final run
!modal volume get --force cageshift-data artifacts/runs/$RUN_ID /content/release/
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
!python $REPO/scripts/push_to_hub.py /content/release/$RUN_ID YOUR_HF_USER/cageshift-probe "Your Name <you@example.com>"
```
It prints the model page URL. Put it in the README (line 4). It uploads the card, the probe weights (npz/json) and results; never images.

## 5. Written report — 8 pts (1,500–2,500 words)
Structure: `docs/REPORT_OUTLINE.md`. Numbers: `python scripts/report_tables.py artifacts/runs/<RUN_ID>/results.json`. Figures: `artifacts/caged_errors.png`, `artifacts/runs/<RUN_ID>/caged_acc_vs_k.png`, two or three rows of `artifacts/sd_review.pdf`.
Must contain: problem statement · architectural decisions (why frozen CLIP + probe, why img2img, why Modal) · evaluation with at least one metric (balanced accuracy + CIs, baseline = zero-shot CLIP) · failure modes and fixes (leakage by URL, disguised PNG/AVIF files, transformers 5 API change, Modal build order, Gradio schema bug, SD cage loss, drone-view errors).

## 6. Technical quality — 4 pts
* Fresh runtime: Runtime → Disconnect and delete runtime → run the notebook sections 1 → 2 → 5. They must run without errors.
* `pytest -q` passes (23 tests). No keys in code (Modal / HF / C2PA all in secrets).

## 7. Canvas
Submit: GitHub URL · live demo URL (+ screencast link if made) · HF model card URL · report (PDF or doc).
