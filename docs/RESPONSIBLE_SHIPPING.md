# Responsible shipping — Slide 9 checklist, mapped to this repo

| Slide 9 item | Status | Where / how |
|---|---|---|
| **Model card** on HF Hub | ✅ generated per run | `cageshift/modelcard.py` → `MODEL_CARD.md`; publish with `scripts/push_to_hub.py`; served live at `/v1/model-card` |
| — training data, exclusions, biases | ✅ | card § Training data (counts by split filled automatically) |
| — intended use / NOT for | ✅ | card § Intended use / Out of scope (no targeting, no operational use); disclaimer in every API response and on the UI |
| — limitations / failure modes | ✅ | card § Limitations; README § Limitations |
| — evaluation results, test sets | ✅ | card § Evaluation (balanced acc + 95% CI, per-class recall, clean vs caged) |
| — contact | ⚠ edit | `config.yaml → serve.contact` |
| **Content watermarking (C2PA)** | ✅ | `cageshift/provenance.py`: every SD image gets a signed C2PA manifest (`trainedAlgorithmicMedia`) + PNG text mark. Generated images are training-only and never served. Dev CA cert, so validators report `signingCredential.untrusted` (expected without a C2PA-trust-list cert) |
| **Adversarial inputs tested** (system-prompt analogue for a vision model) | ✅ | `tests/test_api.py`: empty, garbage, truncated, wrong-format, tiny, oversized, decompression-bomb uploads; out-of-scope gate rejects non-vehicle images. **Add to report:** results of uploading 10–20 deliberate out-of-scope photos (cars, tractors, toys, a screenshot) to the live URL |
| **Rate limiting** | ✅ | sliding window per client (`serve.rate_limit_per_minute`), `max_containers=1` caps spend; optional API key (`cageshift-api` secret) |
| **Logging** | ✅ | one JSON line per request (request id, pseudonymised client, image SHA-256, label, probabilities, latency, model run id) → `modal app logs cageshift`; `/v1/stats` for p50/p95 latency, error and out-of-scope rates |
| **README limitations** | ✅ | README § Limitations, incl. "what I'd fix next" (Slide 11) |
| **No PII in training data or outputs** | ⚠ your check | Exclude frames with identifiable faces or name tapes when curating. Service stores no images and no raw IPs. Outputs carry no personal data. Manifest has source references, not people |
| No hardcoded API keys (rubric) | ✅ | Modal Secrets / Colab secrets / env vars only; `secrets/` and `.env` are git-ignored |
| Safe weight format | ✅ | probe stored as `.npz` + JSON, loaded with `allow_pickle=False` |
| Data licensing | ✅ | images not committed or uploaded to the Hub (`.gitignore`, `push_to_hub.py`) |

## Dual-use note for the report
The task (telling tank from other armored vehicles) sits next to military targeting. The project's contribution is a
**robustness measurement**, not a capable recogniser. Keep it that way in scope and wording: no geolocation, no
video-stream ingestion, no batch API, a binary output with a stated error rate, and an explicit "not for operational use" in every response.
