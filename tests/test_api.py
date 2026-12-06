"""Adversarial / malformed-input tests for the HTTP service (the vision analogue of Slide 9's
'system prompt tested against adversarial inputs')."""
import io
import numpy as np, pytest
from fastapi.testclient import TestClient
from PIL import Image


class FakePredictor:
    class probe: meta = {"run_id": "test"}
    def predict(self, img):
        return {"label": "tank", "p_tank": 0.9, "p_in_scope": 0.8, "in_scope": True, "model_run_id": "test"}


def png(size=(64, 64), fmt="PNG"):
    b = io.BytesIO(); Image.fromarray(np.random.randint(0, 255, (*size[::-1], 3), dtype=np.uint8)).save(b, fmt); return b.getvalue()


@pytest.fixture
def client(cfg):
    from service.app import build_app
    cfg["serve"]["rate_limit_per_minute"] = 5
    return TestClient(build_app(FakePredictor(), cfg, api_key="", with_ui=False))


def post(c, data, name="x.png", headers=None):
    return c.post("/v1/predict", files={"file": (name, data, "image/png")}, headers=headers or {})


def test_health(client):
    assert client.get("/health").json()["model_loaded"] is True


def test_valid(client):
    r = post(client, png()); assert r.status_code == 200, r.text
    j = r.json(); assert j["label"] == "tank" and "disclaimer" in j and j["request_id"]


@pytest.mark.parametrize("payload,code", [
    (b"", 400),                                   # empty
    (b"definitely not an image", 400),            # garbage bytes
    (b"\x89PNG\r\n\x1a\n" + b"\x00" * 100, 400),  # truncated PNG header
    (b"GIF89a" + b"\x00" * 50, 400),              # wrong format / corrupt
])
def test_malformed(client, payload, code):
    assert post(client, payload).status_code == code


def test_tiny_and_unsupported(client):
    assert post(client, png((8, 8))).status_code == 422
    b = io.BytesIO(); Image.new("RGB", (64, 64)).save(b, "BMP")
    assert post(client, b.getvalue(), "x.bmp").status_code == 415


def test_oversize_and_bomb(cfg):
    from service.app import build_app
    cfg["serve"].update(max_upload_mb=0.01, max_pixels=100_000)
    c = TestClient(build_app(FakePredictor(), cfg, api_key="", with_ui=False))
    assert post(c, png((200, 200))).status_code == 413          # > 10 KB
    cfg["serve"]["max_upload_mb"] = 8
    c = TestClient(build_app(FakePredictor(), cfg, api_key="", with_ui=False))
    b = io.BytesIO(); Image.new("RGB", (2000, 2000)).save(b, "PNG")  # tiny file, 4 MP > limit
    assert post(c, b.getvalue()).status_code in (400, 413)


def test_rate_limit(client):
    codes = [post(client, png()).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[-1] == 429
    assert client.get("/v1/stats").json()["requests_by_status"]["429"] >= 1


def test_api_key(cfg):
    from service.app import build_app
    c = TestClient(build_app(FakePredictor(), cfg, api_key="s3cret", with_ui=False))
    assert post(c, png()).status_code == 401
    assert post(c, png(), headers={"X-API-Key": "wrong"}).status_code == 401
    assert post(c, png(), headers={"X-API-Key": "s3cret"}).status_code == 200


def test_degraded_without_model(cfg):
    from service.app import build_app
    c = TestClient(build_app(None, cfg, api_key="", with_ui=False))
    assert c.get("/health").json()["status"] == "degraded"
    assert post(c, png()).status_code == 503


def test_ui_mounts(cfg):
    from service.app import build_app
    c = TestClient(build_app(FakePredictor(), cfg, api_key=""))
    assert c.get("/ui/").status_code == 200
