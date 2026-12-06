"""FastAPI service (+ Gradio UI at /ui). Platform-agnostic: Modal wires it up in modal_app.py; tests use a fake predictor.

Production basics from the course slides: model loaded once, /health, request timeout (Modal), Pydantic
validation, a structured log line per request, rate limiting, no raw images or raw IPs stored.
"""
import hashlib, hmac, io, json, logging, os, sys, threading, time, uuid
from collections import Counter, defaultdict, deque

from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

log = logging.getLogger("cageshift")
if not log.handlers:
    h = logging.StreamHandler(sys.stdout); h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(h); log.setLevel(logging.INFO)

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
DISCLAIMER = ("Research demo. Classifies a photo of an armored vehicle as tank / not_tank and flags images that do not "
              "look like an armored vehicle. Not for targeting or any operational use. Uploaded images are not stored.")


class Prediction(BaseModel):
    label: str = Field(..., description="tank | not_tank | out_of_scope")
    p_tank: float = Field(..., ge=0, le=1)
    p_in_scope: float | None = Field(None, ge=0, le=1, description="CLIP zero-shot P(armored vehicle); gate input")
    in_scope: bool
    model_run_id: str | None
    request_id: str
    latency_ms: float
    disclaimer: str = DISCLAIMER


class RateLimiter:
    """Sliding-window limiter per client key. Per container; Modal max_containers=1 keeps it global."""

    def __init__(self, per_minute: int):
        self.n, self.hits, self.lock = per_minute, defaultdict(deque), threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.n:
                return False
            q.append(now); return True


class Stats:
    def __init__(self):
        self.lock, self.start = threading.Lock(), time.time()
        self.lat, self.labels, self.status = deque(maxlen=1000), Counter(), Counter()

    def add(self, status: int, latency_ms: float | None = None, label: str | None = None):
        with self.lock:
            self.status[status] += 1
            if latency_ms is not None: self.lat.append(latency_ms)
            if label: self.labels[label] += 1

    def snapshot(self) -> dict:
        with self.lock:
            lat = sorted(self.lat)
            q = lambda f: round(lat[min(len(lat) - 1, int(f * len(lat)))], 1) if lat else None
            n = sum(self.labels.values())
            return {"uptime_s": round(time.time() - self.start), "requests_by_status": dict(self.status),
                    "predictions": dict(self.labels), "out_of_scope_rate": round(self.labels["out_of_scope"] / n, 3) if n else None,
                    "latency_ms_p50": q(.5), "latency_ms_p95": q(.95), "window": len(lat)}


def _client(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    ip = fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")
    return hashlib.sha256(("cageshift" + ip).encode()).hexdigest()[:12]  # pseudonymised; raw IP never logged


def decode_image(raw: bytes, max_bytes: int, max_pixels: int) -> Image.Image:
    if not raw:
        raise HTTPException(400, "empty upload")
    if len(raw) > max_bytes:
        raise HTTPException(413, f"file larger than {max_bytes // 2**20} MB")
    Image.MAX_IMAGE_PIXELS = max_pixels  # decompression-bomb guard
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = probe.format; probe.verify()
        if fmt not in ALLOWED_FORMATS:
            raise HTTPException(415, f"unsupported image format {fmt}; use JPEG, PNG or WEBP")
        img = Image.open(io.BytesIO(raw))
        if img.width * img.height > max_pixels:
            raise HTTPException(413, "image has too many pixels")
        if min(img.size) < 32:
            raise HTTPException(422, "image too small (min side 32 px)")
        img.load()
        return img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError, ValueError) as e:
        raise HTTPException(400, f"not a valid image ({type(e).__name__})")


def build_app(predictor, cfg: dict, run_dir=None, api_key: str | None = None, with_ui: bool = True) -> FastAPI:
    sc = cfg["serve"]
    max_bytes, max_px = int(sc["max_upload_mb"] * 2**20), int(sc["max_pixels"])
    limiter, stats = RateLimiter(int(sc["rate_limit_per_minute"])), Stats()
    api_key = api_key if api_key is not None else os.environ.get("CAGESHIFT_API_KEY", "")
    results = json.loads((run_dir / "results.json").read_text()) if run_dir and (run_dir / "results.json").exists() else None
    card = (run_dir / "MODEL_CARD.md").read_text() if run_dir and (run_dir / "MODEL_CARD.md").exists() else None

    app = FastAPI(title="cageshift", version="1.0",
                  description="Tank vs. other-armored-vehicle classifier, measured under anti-drone-screen shift. " + DISCLAIMER)

    def logline(**kw):
        log.info(json.dumps({"ts": round(time.time(), 3), "svc": "cageshift", **kw}))

    def run_predict(img: Image.Image, client: str, rid: str, sha: str, source: str) -> dict:
        if predictor is None:
            raise HTTPException(503, "no trained model deployed yet — run the experiment first")
        if not limiter.allow(client):
            stats.add(429); logline(event="rate_limited", request_id=rid, client=client, source=source)
            raise HTTPException(429, f"rate limit: {sc['rate_limit_per_minute']} requests/minute")
        t0 = time.perf_counter()
        try:
            out = predictor.predict(img)
        except Exception as e:
            stats.add(500); logline(event="predict_error", request_id=rid, error=type(e).__name__, msg=str(e)[:200])
            raise HTTPException(500, "inference failed")
        ms = round((time.perf_counter() - t0) * 1000, 1)
        stats.add(200, ms, out["label"])
        logline(event="predict", request_id=rid, client=client, source=source, image_sha256=sha, size=list(img.size),
                label=out["label"], p_tank=out["p_tank"], p_in_scope=out["p_in_scope"], latency_ms=ms,
                model_run_id=out.get("model_run_id"))
        return {**out, "request_id": rid, "latency_ms": ms}

    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui" if with_ui else "/docs")

    @app.get("/health")
    def health():
        return {"status": "ok" if predictor is not None else "degraded", "model_loaded": predictor is not None,
                "model_run_id": getattr(getattr(predictor, "probe", None), "meta", {}).get("run_id") if predictor else None}

    @app.get("/v1/model")
    def model_info():
        if results is None:
            raise HTTPException(404, "no results for the deployed model")
        return {"run_id": results["run_id"], "backbone": results["config"]["model"]["backbone"],
                "served": results["served"], "phase1_drop": results["phase1"]["drop"],
                "phases_2_3_ran": results.get("phases_2_3", {}).get("ran"), "disclaimer": DISCLAIMER}

    @app.get("/v1/model-card", response_class=PlainTextResponse)
    def model_card():
        if card is None:
            raise HTTPException(404, "model card not found")
        return card

    @app.get("/v1/stats")
    def get_stats():
        return stats.snapshot()

    @app.post("/v1/predict", response_model=Prediction)
    async def predict(request: Request, file: UploadFile = File(...), x_api_key: str | None = Header(None)):
        rid = uuid.uuid4().hex[:12]; client = _client(request)
        if api_key and not (x_api_key and hmac.compare_digest(x_api_key, api_key)):
            stats.add(401); raise HTTPException(401, "missing or wrong X-API-Key")
        raw = await file.read(max_bytes + 1)
        try:
            img = decode_image(raw, max_bytes, max_px)
        except HTTPException as e:
            stats.add(e.status_code); logline(event="bad_input", request_id=rid, client=client, status=e.status_code, detail=e.detail)
            raise
        return await run_in_threadpool(run_predict, img, client, rid, hashlib.sha256(raw).hexdigest()[:16], "api")

    if with_ui:
        try:
            import gradio as gr
            import gradio_client.utils as _gcu          # workaround: gradio_client crashes on boolean JSON schemas
            if not getattr(_gcu, "_cageshift_patched", False):   # ("additionalProperties": true) with newer pydantic
                _orig = _gcu._json_schema_to_python_type
                def _safe(schema, defs=None):
                    return "Any" if isinstance(schema, bool) else _orig(schema, defs)
                _gcu._json_schema_to_python_type = _safe
                _gcu._cageshift_patched = True
        except ImportError:
            log.warning("gradio not installed; UI disabled")
        else:
            def ui_fn(img, request: gr.Request):
                if img is None:
                    return {}, "Upload an image."
                rid = uuid.uuid4().hex[:12]
                client = hashlib.sha256(("cageshift" + (request.client.host if request and request.client else "?")).encode()).hexdigest()[:12]
                try:
                    out = run_predict(img.convert("RGB"), client, rid, "ui-upload", "ui")
                except HTTPException as e:
                    return {}, f"**Error {e.status_code}:** {e.detail}"
                if out["label"] == "out_of_scope":
                    return {}, (f"**Out of scope.** This does not look like an armored military vehicle "
                                f"(P = {out['p_in_scope']:.2f} < {sc['ood_threshold']}). No tank / not-tank call made.")
                gate = "" if out["p_in_scope"] is None else f"  \nscope gate P(armored vehicle) = {out['p_in_scope']:.2f}"
                return ({"tank": out["p_tank"], "not_tank": 1 - out["p_tank"]},
                        f"model run `{out['model_run_id']}` · {out['latency_ms']} ms{gate}")

            ev = ""
            if results:
                s = results["served"]; d = results["phase1"]["drop"]
                ev = (f"**Held-out balanced accuracy (served model):** clean {100*s['test_clean']['bal_acc']:.0f}% "
                      f"(n={s['test_clean']['n']}), caged {100*s['test_caged']['bal_acc']:.0f}% (n={s['test_caged']['n']}).  \n"
                      f"**Clean-only model, clean → caged drop:** {100*d['point']:+.1f} pp "
                      f"(95% CI {100*d['lo']:+.1f} to {100*d['hi']:+.1f}).")
            with gr.Blocks(title="cageshift") as demo:
                gr.Markdown("# cageshift — does an anti-drone screen change a tank call?\n" + DISCLAIMER)
                with gr.Row():
                    inp = gr.Image(type="pil", label="Vehicle photo or video frame", sources=["upload", "clipboard"])
                    with gr.Column():
                        lab = gr.Label(num_top_classes=2, label="Prediction")
                        info = gr.Markdown()
                gr.Button("Classify", variant="primary").click(ui_fn, inp, [lab, info])
                gr.Markdown(ev + "\n\nAPI: `POST /v1/predict` (see `/docs`). Model card: `/v1/model-card`. "
                            "Known failure modes are listed in the model card.")
            app = gr.mount_gradio_app(app, demo, path="/ui")
    return app
