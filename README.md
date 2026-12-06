# cageshift

**When armored vehicles carry add-on anti-drone screens (welded cages, roof screens, "hedgehog" spikes), can an off-the-shelf AI vision model still tell a tank from other military vehicles? And if it struggles, does showing it a few real photos of caged vehicles help, or do AI-generated (Stable Diffusion 1.5) pictures of them help more?**

Model: CLIP ViT-L/14 (an open-source image model, kept unchanged) + a simple classifier trained on top.
**Live demo: https://elbuh0--cageshift-service-web.modal.run/ui** · API: [`/docs`](https://elbuh0--cageshift-service-web.modal.run/docs) · Model card: https://huggingface.co/ja-26/cageshift-probe

> Research demo for UCLA Extension COM SCI-X 455 (Generative AI). **Not for targeting or any military or operational use.** See [Limitations](#limitations).
> The demo "sleeps" when unused. The first photo after a pause takes about 30–60 seconds; after that, about 1–2 seconds each.

## How to read the numbers
* **Accuracy** here is *balanced accuracy*: the average of "share of tanks recognised" and "share of non-tanks recognised", so the score is not skewed when one class has more photos.
* **pp** = percentage points, the plain difference between two percentages (97% vs. 83% = 14 pp).
* **Drop** = accuracy on photos *without* screens minus accuracy on photos *with* screens. Positive = the model does worse on screened vehicles.
* **[brackets]** = 95% confidence range. With this few test photos, the true value plausibly lies anywhere in that range. If the range includes 0, "no difference" cannot be ruled out.

## Results
**Data:** 192 photos (99 tanks, 93 other military vehicles), partly collected by hand from drone and ground footage and photo reporting, partly filled in from Wikimedia Commons and reviewed. They are split so that **no video or source used for testing ever appears in training**. That way the screened test vehicles really are "footage the model has never seen".

| model | photos without screens (34) | photos with screens (48) | drop |
|---|---|---|---|
| CLIP, no training (starting point) | 79% [66–91] | 81% [69–91] | −2 pp [−19 to +15] |
| **CLIP + trained classifier (used in the demo)** | **97%** [91–100] | **83%** [67–96] | **+14 pp** [−0.5 to +31] |

The test sets differ in more than the screens, so the drop was also measured on fairer, like-for-like subsets:

| like-for-like comparison | drop |
|---|---|
| combat footage only (Wikimedia archive photos left out) | +17 pp [+4 to +34] |
| drone footage on both sides | +25 pp [0 to +50] |
| tanks and APCs only (same vehicle types on both sides) | +7 pp [−5 to +20] |

**What we found**
1. **By the rule set before testing** (a drop of at least 10 pp whose range stays above 0), the drop is **not proven**: +14 pp, but the range starts just below 0 (−0.5). When only combat footage is compared, the drop (+17 pp) **is** clear: its range stays above 0.
2. **The misses have a pattern.** All 4 missed tanks with screens were filmed **from drones** (3 different videos). No screened tank filmed from the ground was missed, and no unscreened tank from a drone was missed. Seen from above, the screen seems to hide the turret and hull outline that mark a tank. With only 4 cases, this is a pattern, not proof. Three more misses were screened Buk air-defence launchers from a single news article, all called "tank".
3. **Real photos help a little (extra test).** Adding 20 real photos of screened vehicles to training raised accuracy on screened vehicles by **6 pp**, in all 10 random tries. Adding all 31 raised it to 90%, but accuracy on unscreened vehicles fell from 97% to 82%. So the demo uses the classifier trained without them.
4. **AI-generated pictures did not help.** Stable Diffusion made 155 variations of the screened photos. On review, **53% were unusable**, most often because the screen had disappeared. For drone photos, 85% were unusable. Even using only the good ones, adding them never clearly beat the real photos alone, and with many of them accuracy fell by 6 pp. Simple copies of the real photos (cropped, flipped, recoloured) hurt even more (−8 pp). So the harm comes from adding many near-copies of the same few vehicles, not only from bad AI images.

## How it works
```mermaid
flowchart LR
  subgraph Data["Stored on Modal"]
    M[photos + list of labels]
    A[results, trained classifier, model card]
  end
  subgraph Job["Experiment (runs once on a cloud GPU)"]
    L[load photos, check no test source is in training] --> E[CLIP turns each photo into numbers]
    E --> P0[Step 0: CLIP alone]
    E --> P1[Step 1: train classifier on unscreened photos, compare with/without screens]
    P1 --> P2[Step 2: add real screened photos]
    P2 --> P3[Step 3: add AI-generated screened photos, labelled as AI-made, reviewed by hand, compared with simple copies]
  end
  subgraph Svc["Live demo (always available)"]
    F[web API: /v1/predict, /health, /v1/stats, /v1/model-card]
    G[upload page /ui]
    O[check: is this a military vehicle at all?]
    F --> O --> PR[classifier: tank / not tank]
    G --> O
  end
  M --> L
  P3 --> A
  P1 --> A
  A -- loaded at start --> F
  A -- published --> HF[(Hugging Face model card)]
  U((user)) --> F
  U --> G
```
**Why this design:** with only ~190 photos, retraining the whole CLIP model would mostly memorise them. Keeping CLIP fixed and training a small classifier on top is quick (milliseconds), so the experiment can be repeated many times. The classifier is saved as plain numbers, not as a file that could run hidden code when loaded.

## Tools
| part | what is used |
|---|---|
| image model | CLIP ViT-L/14 by OpenAI (`openai/clip-vit-large-patch14`), unchanged |
| classifier | logistic regression (scikit-learn), trained on CLIP's numbers |
| image generator | Stable Diffusion 1.5, "image-to-image" mode: edits a real photo instead of drawing from scratch. Used only for training, never for testing |
| labelling AI images | C2PA content credentials + a text tag in every generated image, marking it as AI-made |
| hosting | Modal (cloud GPU that switches off when idle), FastAPI (web API), Gradio (upload page) |
| statistics | confidence ranges by resampling whole sources, Fisher and Wilcoxon tests |

## What's in this repo
```
cageshift/      the experiment code
service/app.py  the web API and upload page
modal_app.py    runs the experiment and the demo on Modal
config.yaml     all settings in one place (rejected AI images, which classifier the demo uses)
notebooks/      cageshift_colab.ipynb: runs everything step by step · gapfill_v4.ipynb: fetches extra Wikimedia photos without duplicates
scripts/        build the photo list, publish the model card, print the results tables
tests/          23 automatic checks (statistics, data leaks, bad uploads, AI labels)
docs/           report outline, responsible-release checklist, submission steps
```

## How to run it
Easiest: open `notebooks/cageshift_colab.ipynb` in Google Colab and run it top to bottom. It works with a Colab GPU, or hands the heavy part to Modal if Colab has none. Command line:
```bash
pip install -r requirements.txt
export MODAL_TOKEN_ID=… MODAL_TOKEN_SECRET=…                # from modal.com → Settings → API tokens
python scripts/build_manifest.py /path/to/data              # turns annotations.xlsx into the photo list, checks for leaks
modal volume put cageshift-data /path/to/data/frames /dataset/frames
modal volume put cageshift-data /path/to/data/manifest.csv /dataset/manifest.csv
modal run modal_app.py::experiment --force-phases-2-3       # the full experiment on a cloud GPU
modal deploy modal_app.py                                   # starts the live demo
curl -F file=@tank.jpg https://elbuh0--cageshift-service-web.modal.run/v1/predict
```
Passwords and keys are never in the code. They are stored as Modal / Colab "secrets". `pytest -q` runs the automatic checks.

**Adding new photos** (e.g. hedgehog screens): add rows to `annotations.xlsx`, rebuild the photo list, run again. The run stops if a test source also appears in training.

## Limitations
* **Few test photos.** The drop's confidence ranges are 25–50 pp wide; differences under about 15 pp are usually just chance.
* **The test sets differ in more than screens.** 65% of the unscreened test photos are drone shots, against 31% of the screened ones, and a third of the unscreened ones are Wikimedia archive photos. Only the like-for-like comparisons above correct for this.
* **Only two answers** (tank / not tank): no "unknown vehicle". The "is this a military vehicle?" check is a rough filter and can be fooled. The model is not protected against deliberately manipulated images.
* **Biased photos:** mostly from one conflict, with more dramatic or damaged vehicles than usual. All 13 Wikimedia tanks added to training are T-72s.
* **Stable Diffusion 1.5 cannot draw anti-drone screens reliably,** especially from above.
* **What I would fix next:** collect more drone footage of screened vehicles from more sources, because the wide ranges are the main weakness. Teach the image generator what screened vehicles look like before using it (e.g. textual inversion or LoRA fine-tuning, and ControlNet to keep the screen's shape). Check generated images automatically (CLIP scores plus an AI judge tested against the 155 hand-reviewed images). Add an "other vehicle" class.
* * **Sources:** UCLA CSX 455 course material and LLM.

## Responsible release
Model card on Hugging Face (also at `/v1/model-card`), AI-made images labelled with C2PA, a limit on requests per user, a log line for every request (no photos or IP addresses stored), tests with broken or misleading uploads, no keys in the code. Details: [docs/RESPONSIBLE_SHIPPING.md](docs/RESPONSIBLE_SHIPPING.md). The photos themselves are not published (third-party copyright); the photo list keeps only source references.

## License
Code, classifier and model card: MIT. Photos: belong to their owners, not included.
