import json
from cageshift.experiment import run
from cageshift.inference import Predictor, current_run_dir
from cageshift.probe import LinearProbe
from PIL import Image


def test_full_run_and_predictor(cfg, dataset, tmp_path, fake_bb):
    cfg["experiment"]["force_phases_2_3"] = True
    out = tmp_path / "artifacts"
    R = run(cfg, dataset, out, log=lambda m: None, backbone=fake_bb, run_sd=False)
    rd = current_run_dir(out)
    assert rd and (rd / "results.json").exists() and (rd / "MODEL_CARD.md").exists()
    assert (rd / "probe" / "probe.npz").exists() and not list(rd.rglob("*.pkl"))
    assert R["phases_2_3"]["ran"] and R["phases_2_3"]["exploratory"] in (True, False)
    assert "Out of scope" in (rd / "MODEL_CARD.md").read_text()
    json.loads((rd / "results.json").read_text())
    probe = LinearProbe.load(rd / "probe")
    pr = Predictor(fake_bb, probe, ood_threshold=0.0)
    out1 = pr.predict(Image.open(dataset / "img000.png"))
    assert out1["label"] in ("tank", "not_tank") and 0 <= out1["p_tank"] <= 1
    assert Predictor(fake_bb, probe, ood_threshold=1.01).predict(Image.open(dataset / "img000.png"))["label"] == "out_of_scope"


def test_phase3_path_with_stub_sd(cfg, dataset, tmp_path, fake_bb, monkeypatch):
    """Exercise SD + augmentation-control bookkeeping without a GPU: stub generation writes marked noise images."""
    import numpy as np
    from cageshift import sd as SD
    from cageshift.provenance import mark_generated

    def stub(cfg, refs, out_dir, n, log=print):
        out_dir.mkdir(parents=True, exist_ok=True)
        for r in refs.itertuples():
            for j in range(n):
                img = Image.open(r.path).convert("RGB") if j else Image.new("RGB", (48, 48))  # j=0 black -> auto-rejected
                mark_generated(img, out_dir / SD.sd_name(r.filename, j), {"stub": True})
        return {"generated": len(refs) * n, "c2pa_signed": 0}

    monkeypatch.setattr(SD, "generate", stub)
    import torch; monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cfg["experiment"]["force_phases_2_3"] = True
    cfg["serve"]["condition"] = "real_refs_sd"
    R = run(cfg, dataset, tmp_path / "a", log=lambda m: None, backbone=fake_bb, run_sd=True)
    p = R["phases_2_3"]
    assert p["sd_total"] == 20 * 5 and p["sd_kept"] == 20 * 4
    conds = {t["comparison"] for t in p["tests"]}
    assert "real+sd5 - real+aug5" in conds and "real+sd2 - real" in conds
    assert R["served"]["n_train"] == 52 + 20 + 80


def test_no_gpu_skips_sd(cfg, dataset, tmp_path, fake_bb, monkeypatch):
    import torch; monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg["experiment"]["force_phases_2_3"] = True
    R = run(cfg, dataset, tmp_path / "a", log=lambda m: None, backbone=fake_bb, run_sd=True)
    assert R["phases_2_3"]["ran"] and R["phases_2_3"].get("sd_skipped_no_gpu")
