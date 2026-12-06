"""Print Markdown tables from a run's results.json for pasting into the written report.

    python scripts/report_tables.py release/<RUN_ID>/results.json
"""
import json, sys

R = json.load(open(sys.argv[1]))
pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}"

print("### Phase 0 / Phase 1 / served model — balanced accuracy % [95% CI]\n")
print("| model | clean test | caged test | drop (pp) [95% CI] |\n|---|---|---|---|")
for name, key in [("CLIP zero-shot", "phase0"), ("Probe, clean-only", "phase1"), (f"Served ({R['served']['condition']})", "served")]:
    if key not in R: continue
    c, g = R[key]["test_clean"], R[key]["test_caged"]
    d = R[key].get("drop")
    ds = f"{100*d['point']:+.1f} [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}]" if d else "—"
    print(f"| {name} | {pct(c['bal_acc'])} [{pct(c['ci95'][0])}, {pct(c['ci95'][1])}] (n={c['n']}) | "
          f"{pct(g['bal_acc'])} [{pct(g['ci95'][0])}, {pct(g['ci95'][1])}] (n={g['n']}) | {ds} |")
d = R["phase1"]["drop"]
print(f"\nPre-registered threshold {d['threshold_pp']} pp; Fisher one-sided p = {d['fisher_p_one_sided']:.4f}; gap found = {d['gap_found']}")

dc = R["phase1"].get("drop_combat_only")
if dc:
    print(f"Same-origin check (clean COMBAT frames only, n={dc['n_clean_combat']}): drop {100*dc['point']:+.1f} pp "
          f"[{100*dc['lo']:+.1f}, {100*dc['hi']:+.1f}]  <- primary if the archive/combat mix differs between test sets")
    for plat, m in (R["phase1"].get("drop_matched") or {}).items():
        print(f"  combat + {plat} on both sides (clean n={m['n_clean']}, caged n={m['n_caged']}): drop "
              f"{100*m['point']:+.1f} pp [{100*m['lo']:+.1f}, {100*m['hi']:+.1f}]")
else:
    print("Same-origin check: not available (too few clean combat test frames)")

dx = R["phase1"].get("drop_excl_untrained_types")
if dx:
    print(f"Without {dx['excluded_types']} ({dx['n_excluded']} caged frames; type never seen clean in training): drop "
          f"{100*dx['point']:+.1f} pp [{100*dx['lo']:+.1f}, {100*dx['hi']:+.1f}]")
ds = R["phase1"].get("drop_shared_types")
if ds:
    print(f"Same vehicle-type mix {ds['types']} (left out: clean {ds['dropped_clean']}, caged {ds['dropped_caged']}): drop "
          f"{100*ds['point']:+.1f} pp [{100*ds['lo']:+.1f}, {100*ds['hi']:+.1f}]")
print("\nAccuracy by vehicle type (Phase 1):")
for r in R["phase1"].get("by_vehicle_type", []):
    print(f"  {r['vehicle_type']:<6} caged={r['caged']!s:<5} acc={r['mean']:.2f} n={r['count']}")

p = R.get("phases_2_3", {})
if p.get("ran"):
    print("\n### Phases 2-3 — paired comparisons over reference draws (caged test, balanced acc)\n")
    print("| k | comparison | mean diff (pp) | wins | Wilcoxon p |\n|---|---|---|---|---|")
    for t in p["tests"]:
        wp = "—" if t["wilcoxon_p"] is None else f"{t['wilcoxon_p']:.3f}"
        print(f"| {t['k']} | {t['comparison']} | {t['mean_diff_pp']:+.1f} | {t['wins']} | {wp} |")
    if p.get("sd_total"):
        print(f"\nSD images kept after review: {p['sd_kept']}/{p['sd_total']}")
