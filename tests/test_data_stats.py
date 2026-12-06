import numpy as np, pytest
from cageshift import data as D, stats as S
from conftest import make_dataset


def test_manifest_loads_and_checks(cfg, dataset):
    df = D.load_manifest(cfg, dataset)
    rep = D.check(df)
    assert set(df.split) == {"train", "val", "test_clean", "test_caged", "caged_ref"}
    assert not rep["leaks"]["test_caged~train/val/caged_ref"]


def test_leak_is_fatal(cfg, tmp_path):
    root = make_dataset(tmp_path / "leaky", leak=True)
    with pytest.raises(D.DataError, match="unseen footage"):
        D.check(D.load_manifest(cfg, root))


def test_screen_type_filter(cfg, dataset):
    cfg["data"]["screen_types"] = ["hedgehog"]
    df = D.load_manifest(cfg, dataset)
    assert set(df[df.split.isin(["test_caged", "caged_ref"])].screen_type) == {"hedgehog"}
    assert (df.split == "train").sum() == 40  # clean splits untouched


def test_bad_columns(cfg, dataset):
    cfg["data"]["columns"]["vehicle_type"] = "nope"
    with pytest.raises(D.DataError, match="lacks columns"):
        D.load_manifest(cfg, dataset)


def test_stats_sane():
    y = np.array([1] * 10 + [0] * 10); p = y.copy(); p[:3] = 0
    assert abs(S.bacc(y, p) - 0.85) < 1e-9
    d, lo, hi = S.boot_diff(y, y, y, p, n=500)
    assert d > 0 and lo <= d <= hi
    assert S.wilcoxon_p(np.zeros(5)) == 1.0


def test_cluster_bootstrap_wider():
    rng = np.random.default_rng(0)
    y = np.repeat([1, 0] * 5, 6); p = y.copy()
    g = np.repeat(np.arange(10), 6)
    for k in [0, 3, 6]:               # whole clusters wrong -> correlated errors
        p[g == k] = 1 - p[g == k]
    lo_i, hi_i = S.boot_ci(y, p, n=1000)
    lo_c, hi_c = S.boot_ci(y, p, n=1000, groups=g)
    assert (hi_c - lo_c) > (hi_i - lo_i)
