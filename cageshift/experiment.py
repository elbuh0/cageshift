"""Phases 0-3 as one reproducible run. Same code path for Colab and `modal run`.

Artifacts (under out_dir/runs/<run_id>/):
  results.json          everything numeric, incl. verdict and served-model eval
  phase1_predictions.csv per-image predictions on both test sets
  runs.csv              every Phase 2/3 repeat
  summary_tests.csv     paired comparisons (Wilcoxon)
  caged_acc_vs_k.png
  probe/                served probe (npz + json, no pickle)
  MODEL_CARD.md         rendered from results.json
out_dir/current.json points the service at the latest run.
"""
from __future__ import annotations
import datetime as dt, json, platform as _pf
from pathlib import Path
import numpy as np, pandas as pd

from . import __version__, data as D, probe as P, sd as SD, stats as S
from .backbone import CLASS_PROMPTS, Backbone, EmbeddingCache, load_img


def _draw_refs(yref, k, rng):
    idx1, idx0 = np.where(yref == 1)[0], np.where(yref == 0)[0]
    n = len(yref); k = min(k, n)
    n1 = int(round(k * len(idx1) / n))
    if len(idx0) and len(idx1):
        n1 = min(max(n1, 1), k - 1)
    n1 = min(n1, len(idx1)); n0 = min(k - n1, len(idx0))
    return np.concatenate([rng.choice(idx1, n1, replace=False), rng.choice(idx0, n0, replace=False)]).astype(int)


def run(cfg: dict, data_root, out_dir, log=print, backbone: Backbone | None = None, run_sd: bool = True) -> dict:
    ex, mc = cfg["experiment"], cfg["model"]
    seed, nb = ex["seed"], ex["n_boot"]
    np.random.seed(seed)
    out_dir = Path(out_dir)
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    rdir = out_dir / "runs" / run_id; rdir.mkdir(parents=True, exist_ok=True)
    R: dict = {"run_id": run_id, "cageshift_version": __version__, "config": cfg, "python": _pf.python_version()}

    # ---------- data
    df = D.load_manifest(cfg, data_root, log)
    R["data_check"] = D.check(df, log)
    R["mix"] = {c: pd.crosstab(df.split, df[c], normalize="index").round(3).to_dict("index") for c in ["platform", "angle"]}

    bb = backbone or Backbone(mc["backbone"])
    cache = EmbeddingCache(bb, out_dir / "cache")
    X = cache.embed_paths(df.path.tolist()); df["row"] = np.arange(len(df))
    def XY(s):
        d = df[df.split == s]; return X[d.row.values], d.y.values, d

    Xtr, ytr, _ = XY("train"); Xva, yva, dva = XY("val")
    Xc, yc, dc = XY("test_clean"); Xg, yg, dg = XY("test_caged")
    gc, gg = dc.source.values, dg.source.values   # cluster bootstrap by source
    R["test_sources"] = {"test_clean": int(len(set(gc))), "test_caged": int(len(set(gg)))}

    # ---------- Phase 0: zero-shot
    if bb.has_text:
        T = {c: bb.embed_texts(ps).mean(0) for c, ps in CLASS_PROMPTS.items()}
        T = {c: v / np.linalg.norm(v) for c, v in T.items()}
        zs = lambda Z: (Z @ T[1] > Z @ T[0]).astype(int)
        R["phase0"] = {s: {**S.metrics(y, zs(Z)), "ci95": S.boot_ci(y, zs(Z), nb, seed, g)}
                       for s, (Z, y, g) in {"test_clean": (Xc, yc, gc), "test_caged": (Xg, yg, gg)}.items()}
        R["phase0"]["drop"] = dict(zip(["point", "lo", "hi"], S.boot_diff(yc, zs(Xc), yg, zs(Xg), nb, seed, gc, gg)))
        log(f"Phase 0 zero-shot drop: {100 * R['phase0']['drop']['point']:+.1f} pp")

    # ---------- Phase 1: clean-only probe
    if len(dva) and dva.y.nunique() > 1:
        C, cs = P.tune_c(Xtr, ytr, Xva, yva, mc["c_grid"])
    else:
        C, cs = 1.0, {}; log("WARNING: val split empty or single-class; using C=1.0")
    R["C"], R["val_scores"] = C, cs
    if mc["refit_on_train_plus_val"] and len(dva):
        BX, By = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    else:
        BX, By = Xtr, ytr
    m1 = P.fit(BX, By, C)
    pc, pg = m1.predict(Xc), m1.predict(Xg)
    R["phase1"] = {"test_clean": {**S.metrics(yc, pc), "ci95": S.boot_ci(yc, pc, nb, seed, gc)},
                   "test_caged": {**S.metrics(yg, pg), "ci95": S.boot_ci(yg, pg, nb, seed, gg)}}
    d, lo, hi = S.boot_diff(yc, pc, yg, pg, nb, seed, gc, gg)
    fp = S.fisher_greater(yc == pc, yg == pg)
    gap = (100 * d >= ex["min_drop_pp"]) and lo > 0
    R["phase1"]["drop"] = {"point": d, "lo": lo, "hi": hi, "fisher_p_one_sided": fp,
                           "threshold_pp": ex["min_drop_pp"], "gap_found": bool(gap)}
    log(f"Phase 1 drop: {100*d:+.1f} pp [{100*lo:+.1f}, {100*hi:+.1f}] fisher p={fp:.4f} -> gap={gap}")
    # Same-origin comparison: clean COMBAT frames vs caged (all combat). Removes the archive-vs-combat confound.
    if "origin" in dc and (dc.origin == "combat").sum() >= 4 and dc[dc.origin == "combat"].y.nunique() > 1:
        mk = (dc.origin == "combat").values
        d2, lo2, hi2 = S.boot_diff(yc[mk], pc[mk], yg, pg, nb, seed, gc[mk], gg)
        R["phase1"]["drop_combat_only"] = {"point": d2, "lo": lo2, "hi": hi2, "n_clean_combat": int(mk.sum()),
                                           "clean_combat": S.metrics(yc[mk], pc[mk])}
        log(f"Phase 1 drop, combat-only clean set (n={int(mk.sum())}): {100*d2:+.1f} pp [{100*lo2:+.1f}, {100*hi2:+.1f}]")
        # Tighter still: same origin AND same platform (drone vs drone, ground vs ground)
        R["phase1"]["drop_matched"] = {}
        for plat in ["drone", "ground"]:
            mc = mk & (dc.platform == plat).values; mg = (dg.platform == plat).values
            if mc.sum() >= 4 and mg.sum() >= 4 and len(set(yc[mc])) > 1 and len(set(yg[mg])) > 1:
                d4, lo4, hi4 = S.boot_diff(yc[mc], pc[mc], yg[mg], pg[mg], nb, seed, gc[mc], gg[mg])
                R["phase1"]["drop_matched"][plat] = {"point": d4, "lo": lo4, "hi": hi4,
                                                     "n_clean": int(mc.sum()), "n_caged": int(mg.sum())}
                log(f"Phase 1 drop, combat {plat} only (clean n={int(mc.sum())}, caged n={int(mg.sum())}): {100*d4:+.1f} pp")
    else:
        log("NOTE: <4 clean combat test frames or one class only — combat-only comparison skipped (archive/combat confound unresolved)")
    pred = pd.concat([dc.assign(pred=pc, p_tank=m1.predict_proba(Xc)[:, 1]),
                      dg.assign(pred=pg, p_tank=m1.predict_proba(Xg)[:, 1])])
    pred["correct"] = (pred.pred == pred.y).astype(int)
    pred.drop(columns=["path", "row"]).to_csv(rdir / "phase1_predictions.csv", index=False)
    R["phase1"]["by_platform"] = pred.groupby(["platform", "caged"]).correct.mean().round(3).unstack().to_dict("index")
    R["phase1"]["by_angle"] = pred.groupby(["angle", "caged"]).correct.mean().round(3).unstack().to_dict("index")
    R["phase1"]["by_vehicle_type"] = pred.groupby(["vehicle_type", "caged"]).correct.agg(["mean", "count"]).round(3) \
        .reset_index().to_dict("records")
    trained_types = set(df[df.split.isin(["train", "val"])].vehicle_type)
    novel = ~dg.vehicle_type.isin(trained_types).values
    if novel.any() and (~novel).sum() >= 4 and len(set(yg[~novel])) > 1:
        d3, lo3, hi3 = S.boot_diff(yc, pc, yg[~novel], pg[~novel], nb, seed, gc, gg[~novel])
        R["phase1"]["drop_excl_untrained_types"] = {"point": d3, "lo": lo3, "hi": hi3,
            "excluded_types": sorted(set(dg.vehicle_type[novel])), "n_excluded": int(novel.sum())}
        log(f"Phase 1 drop without types absent from training {sorted(set(dg.vehicle_type[novel]))}: {100*d3:+.1f} pp")
    # Same vehicle-type mix: only types that appear in BOTH test sets (e.g. trucks/MLRS exist only clean)
    shared = set(dc.vehicle_type) & set(dg.vehicle_type)
    mc2, mg2 = dc.vehicle_type.isin(shared).values, dg.vehicle_type.isin(shared).values
    if (~mc2).any() or (~mg2).any():
        d5, lo5, hi5 = S.boot_diff(yc[mc2], pc[mc2], yg[mg2], pg[mg2], nb, seed, gc[mc2], gg[mg2])
        R["phase1"]["drop_shared_types"] = {"point": d5, "lo": lo5, "hi": hi5, "types": sorted(shared),
            "dropped_clean": sorted(set(dc.vehicle_type) - shared), "dropped_caged": sorted(set(dg.vehicle_type) - shared)}
        log(f"Phase 1 drop, vehicle types in both test sets {sorted(shared)}: {100*d5:+.1f} pp")
    R["phase1"]["caged_errors"] = pred[(pred.caged) & (pred.correct == 0)][["filename", "vehicle_type", "platform", "angle"]].to_dict("records")

    # ---------- Phases 2-3
    REF = df[df.split == "caged_ref"].reset_index(drop=True)
    Xref, yref = (X[REF.row.values], REF.y.values) if len(REF) else (np.empty((0, X.shape[1])), np.array([], int))
    run23 = (gap or ex["force_phases_2_3"]) and len(REF) >= 2
    R["phases_2_3"] = {"ran": bool(run23), "exploratory": bool(run23 and not gap), "n_refs": int(len(REF))}
    sd_store, aug_store = {}, {}
    if run23:
        base_caged, base_clean = S.bacc(yg, pg), S.bacc(yc, pc)
        K = sorted({min(k, len(REF)) for k in ex["k_shots"]})
        draws = {k: [_draw_refs(yref, k, np.random.default_rng(seed + 1000 * k + r)) for r in range(ex["n_repeats"])] for k in K}
        nmax = max(ex["sd_per_ref"])
        sd_dir = out_dir / "sd_generated"
        if run_sd:
            try:
                import torch
                has_gpu = torch.cuda.is_available()
            except ImportError:
                has_gpu = False
            have_imgs = any(sd_dir.glob("*__sd*.png")) if sd_dir.exists() else False
            if not has_gpu and not have_imgs:
                log("WARNING: no GPU — skipping SD generation (Phase 3). Phase 2 (real refs) still runs. "
                    "Run Phase 3 on Modal: modal run modal_app.py::experiment")
                run_sd = False
                R["phases_2_3"]["sd_skipped_no_gpu"] = True
        if run_sd:
            R["phases_2_3"]["sd_provenance"] = SD.generate(cfg, REF, sd_dir, nmax, log)
            kp = SD.kept(cfg, REF, sd_dir, nmax)
            R["phases_2_3"]["sd_kept"] = len(kp); R["phases_2_3"]["sd_total"] = len(REF) * nmax
            if kp:
                sd_store = dict(zip(kp.keys(), cache.embed_paths(list(kp.values()))))
            import torch, torchvision.transforms as Tv
            torch.manual_seed(seed)
            aug = Tv.Compose([Tv.RandomResizedCrop(224, scale=(0.5, 1.0)), Tv.RandomHorizontalFlip(),
                              Tv.ColorJitter(0.4, 0.4, 0.3, 0.05), Tv.RandomGrayscale(0.1)])
            imgs, keys = [], []
            for i, r in enumerate(REF.itertuples()):
                im = load_img(r.path)
                for j in range(nmax):
                    imgs.append(aug(im)); keys.append((i, j))
            aug_store = dict(zip(keys, bb.embed_images(imgs)))

        def gather(store, ii, n):
            ks = [(i, j) for i in ii for j in range(n) if (i, j) in store]
            return (np.stack([store[k] for k in ks]) if ks else np.empty((0, X.shape[1])),
                    np.array([yref[i] for i, _ in ks], dtype=int))

        def ev(Xa, ya, cond, k, rep):
            m = P.fit(np.vstack([BX, Xa]), np.concatenate([By, ya]), C)
            qg, qc = m.predict(Xg), m.predict(Xc); mg = S.metrics(yg, qg)
            return {"cond": cond, "k": k, "rep": rep, "n_added": len(ya), "caged_bal_acc": mg["bal_acc"],
                    "clean_bal_acc": S.bacc(yc, qc), "caged_tank_recall": mg["tank_recall"],
                    "caged_nontank_recall": mg["nontank_recall"]}

        rows = []
        for k in K:
            for rep, ii in enumerate(draws[k]):
                rows.append(ev(Xref[ii], yref[ii], "real", k, rep))
                for n in (ex["sd_per_ref"] if run_sd else []):
                    for cond, store in [(f"real+sd{n}", sd_store), (f"real+aug{n}", aug_store)]:
                        Xa, ya = gather(store, ii, n)
                        rows.append(ev(np.vstack([Xref[ii], Xa]), np.concatenate([yref[ii], ya]), cond, k, rep))
        runs = pd.DataFrame(rows); runs.to_csv(rdir / "runs.csv", index=False)

        piv = runs.pivot_table(index=["k", "rep"], columns="cond", values="caged_bal_acc")
        summ = []
        for k in K:
            p = piv.loc[k]
            summ.append({"k": k, "comparison": "real - phase1", "mean_diff_pp": 100 * float((p["real"] - base_caged).mean()),
                         "wins": f"{int((p['real'] > base_caged).sum())}/{len(p)}", "wilcoxon_p": None})
            for n in (ex["sd_per_ref"] if run_sd else []):
                for a, b in [(f"real+sd{n}", "real"), (f"real+sd{n}", f"real+aug{n}"), (f"real+aug{n}", "real")]:
                    dd = p[a] - p[b]
                    summ.append({"k": k, "comparison": f"{a} - {b}", "mean_diff_pp": 100 * float(dd.mean()),
                                 "wins": f"{int((dd > 0).sum())}/{len(dd)}", "wilcoxon_p": S.wilcoxon_p(dd)})
        summ = pd.DataFrame(summ); summ.to_csv(rdir / "summary_tests.csv", index=False)
        R["phases_2_3"].update({"k_eff": K, "baseline_caged_bal_acc": base_caged, "baseline_clean_bal_acc": base_clean,
                                "mean_by_k_cond": runs.groupby(["k", "cond"])[["caged_bal_acc", "clean_bal_acc"]].mean()
                                .round(4).reset_index().to_dict("records"),
                                "tests": summ.to_dict("records")})
        _plot(runs, K, base_caged, base_clean, rdir / "caged_acc_vs_k.png")

    # ---------- Served model
    cond = cfg["serve"]["condition"]
    Xs, ys = BX, By
    if cond in ("real_refs", "real_refs_sd") and len(REF):
        Xs, ys = np.vstack([Xs, Xref]), np.concatenate([ys, yref])
    if cond == "real_refs_sd" and sd_store:
        Xs = np.vstack([Xs, np.stack(list(sd_store.values()))])
        ys = np.concatenate([ys, np.array([yref[i] for i, _ in sd_store], int)])
    ms = P.fit(Xs, ys, C)
    served = P.LinearProbe.from_sklearn(ms, {
        "run_id": run_id, "backbone": bb.spec, "C": C, "condition": cond, "n_train": int(len(ys)),
        "n_train_tank": int(ys.sum()), "labels": {"1": "tank", "0": "not_tank"},
        "ood_threshold": cfg["serve"]["ood_threshold"], "created_utc": run_id})
    served.save(rdir / "probe")
    qc, qg = served.predict(Xc), served.predict(Xg)
    R["served"] = {"condition": cond, "n_train": int(len(ys)),
                   "test_clean": {**S.metrics(yc, qc), "ci95": S.boot_ci(yc, qc, nb, seed, gc)},
                   "test_caged": {**S.metrics(yg, qg), "ci95": S.boot_ci(yg, qg, nb, seed, gg)}}

    (rdir / "results.json").write_text(json.dumps(R, indent=2, default=_json_default))
    from .modelcard import render
    (rdir / "MODEL_CARD.md").write_text(render(R))
    (out_dir / "current.json").write_text(json.dumps({"run_id": run_id}))
    log(f"Run {run_id} saved to {rdir}")
    return R


def _json_default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)


def _plot(runs, K, base_caged, base_clean, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = runs.groupby(["cond", "k"]).caged_bal_acc.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, d in g.groupby("cond"):
        ax.errorbar(d.k, d["mean"], yerr=d["std"], marker="o", capsize=3, label=c)
    ax.axhline(base_caged, ls="--", c="gray", label="Phase 1 clean-only, caged test")
    ax.axhline(base_clean, ls=":", c="black", label="Phase 1 clean-only, clean test")
    ax.set_xlabel("k real caged references added"); ax.set_ylabel("balanced accuracy, caged test")
    ax.set_xticks(K); ax.legend(fontsize=8); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=150)
    plt.close(fig)
