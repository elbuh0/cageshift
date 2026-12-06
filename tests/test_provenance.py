import os
from PIL import Image
from cageshift import provenance as pv


def test_png_and_c2pa(tmp_path, monkeypatch):
    chain, key = pv.make_dev_certs(tmp_path / "certs")
    monkeypatch.setenv("C2PA_CERT_CHAIN_FILE", str(chain)); monkeypatch.setenv("C2PA_PRIVATE_KEY_FILE", str(key))
    p = tmp_path / "g.png"
    assert pv.mark_generated(Image.new("RGB", (64, 64)), p, {"seed": 1}) == {"png_text": True, "c2pa": True}
    m = pv.read_c2pa(p)
    act = m["manifests"][m["active_manifest"]]["assertions"][0]["data"]["actions"][0]
    assert act["digitalSourceType"].endswith("trainedAlgorithmicMedia")
    assert Image.open(p).text["ai_generated"] == "true"


def test_no_creds_still_marks(tmp_path, monkeypatch):
    for k in ["C2PA_CERT_CHAIN_PEM", "C2PA_PRIVATE_KEY_PEM", "C2PA_CERT_CHAIN_FILE", "C2PA_PRIVATE_KEY_FILE"]:
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "g.png"
    assert pv.mark_generated(Image.new("RGB", (64, 64)), p, {})["c2pa"] is False
    assert Image.open(p).text["ai_generated"] == "true"
