"""
Downstream - Step 43: do land cover, population and river flow help? Then careful tuning.

Starts from step 40's best set (step 38 features + rain timing + area), adds
  land   built-up, cropland, grass/pasture, tree, wetland, water shares within 1 and 5 km + population (step 41)
  flow   USGS gauge flow vs usual, 3-day peak, rising/falling, distance to gauge (step 42)
and checks each on the held-out tests (T1 whole events out, T2 forward in time, T4 untested sites,
T4b untested 10 km areas). Then tunes the model settings on a validation year INSIDE the training data
(train Oct 2020-2022, pick on 2023) and re-runs the tests with the chosen settings.

Usage (from the Downstream folder, after steps 40, 41, 42):  python 43_land_flow_tuning.py
Writes results_v5/land_flow_tuning.json
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

spec = importlib.util.spec_from_file_location("s40", Path(__file__).with_name("40_context_features.py"))
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
S = C.S
LAND = [f"lc_{c}_{r}" for c in ("built", "crop", "grass", "tree", "wetland", "water") for r in ("1km", "5km")] + ["pop_1km", "pop_5km"]
FLOWF = ["gauge_km", "flow_ratio", "flow_max3_ratio", "flow_rise"]
S.UP |= {"flow_ratio", "flow_max3_ratio"}
TRIALS = [dict(),
          dict(num_leaves=63, min_child_samples=200),
          dict(num_leaves=127, min_child_samples=300, learning_rate=0.05, n_estimators=600),
          dict(num_leaves=63, min_child_samples=100, n_estimators=800, learning_rate=0.03),
          dict(num_leaves=255, min_child_samples=500, n_estimators=600, colsample_bytree=0.6),
          dict(num_leaves=63, min_child_samples=200, reg_lambda=10.0, colsample_bytree=0.6, n_estimators=800)]


def load():
    t = C.load()
    land = pd.read_csv(S.EV / "site_land.csv")
    flow = pd.read_csv(S.EV / "site_flow.csv", parse_dates=["date"])
    t = t.merge(land, on="site", how="left").merge(flow, on=["site", "date"], how="left")
    return t


def run_tests(t, sets, sets4, params, t0):
    old = dict(S.PARAMS)
    S.PARAMS.update(params)
    out = {}
    P = {k: np.full(len(t), np.nan) for k in sets}
    for tr, te in GroupKFold(5).split(t, t.y, t.event_id):
        for k, f in sets.items():
            P[k][te] = C.predict(t.iloc[tr], t.iloc[te], f)
    out["T1_leave_whole_events_out"] = S.boot(t, P)
    ev = (t.post_event == 1).to_numpy()
    out["T1_after_heavy_rain"] = S.boot(t[ev], {k: v[ev] for k, v in P.items()})
    print("  T1", {k: v["auroc"] for k, v in out["T1_leave_whole_events_out"].items() if isinstance(v, dict)}, f"{time.time() - t0:.0f}s", flush=True)
    tr, te = t[t.date < "2024-01-01"], t[t.date >= "2024-01-01"]
    out["T2_forward_in_time"] = S.boot(te, {k: C.predict(tr, te, f) for k, f in sets.items()})
    print("  T2", {k: v["auroc"] for k, v in out["T2_forward_in_time"].items() if isinstance(v, dict)}, flush=True)
    for name, grp in (("T4_untested_sites", "site"), ("T4b_untested_10km_areas", "cell")):
        P4 = {k: np.full(len(t), np.nan) for k in sets4}
        for tr, te in GroupKFold(5).split(t, t.y, t[grp]):
            known = np.zeros(len(t), bool)
            known[tr] = True
            tt = t.copy()
            tt[C.AREA_DYN] = C.area_features(t, known)[C.AREA_DYN]
            for k, f in sets4.items():
                P4[k][te] = C.predict(tt.iloc[tr], tt.iloc[te], f)
        out[name] = S.boot(t, P4)
        out[name + "_hotspots_top10pct"] = {k: S.hotspot_hit_rate(t, v) for k, v in P4.items()}
        out[name + "_by_region"] = {r: S.boot(g, {k: v[(t.region == r).to_numpy()] for k, v in P4.items()}, b=100)
                                    for r, g in t.groupby("region") if g.y.nunique() == 2 and len(g) >= 300}
        print(" ", name, {k: v["auroc"] for k, v in out[name].items() if isinstance(v, dict)}, f"{time.time() - t0:.0f}s", flush=True)
    S.PARAMS.clear()
    S.PARAMS.update(old)
    return out


def main():
    t0 = time.time()
    t = load()
    print(f"{len(t):,} rows; land for {t.lc_built_1km.notna().mean():.0%}, flow for {t.flow_ratio.notna().mean():.0%} of samples", flush=True)
    b40 = S.RAINF + S.HISTF + S.SITEF + C.TIMING + C.AREA
    n40 = S.RAINF + S.SITEF + C.TIMING + C.AREA
    sets = {"step 40": b40, "+ land": b40 + LAND, "+ flow": b40 + FLOWF, "+ land + flow": b40 + LAND + FLOWF}
    sets4 = {"step 40 (no history)": n40, "+ land": n40 + LAND, "+ flow": n40 + FLOWF, "+ land + flow": n40 + LAND + FLOWF}
    out = {"coverage": {"land": round(float(t.lc_built_1km.notna().mean()), 3), "flow": round(float(t.flow_ratio.notna().mean()), 3)}}
    print("feature groups, default settings", flush=True)
    out["feature_groups"] = run_tests(t, sets, sets4, {}, t0)
    # tuning on a validation year inside the training period
    best_full = max(("step 40", "+ land", "+ flow", "+ land + flow"),
                    key=lambda k: out["feature_groups"]["T1_leave_whole_events_out"][k]["auroc"])
    feats = sets[best_full]
    tr, va = t[t.date < "2023-01-01"], t[(t.date >= "2023-01-01") & (t.date < "2024-01-01")]
    scores = []
    for p in TRIALS:
        old = dict(S.PARAMS)
        S.PARAMS.update(p)
        scores.append(round(roc_auc_score(va.y, C.predict(tr, va, feats)), 4))
        S.PARAMS.clear()
        S.PARAMS.update(old)
        print("  trial", p, scores[-1], flush=True)
    best = TRIALS[int(np.argmax(scores))]
    out["tuning"] = {"features": best_full, "trials": [{"settings": p, "validation_2023_auroc": s} for p, s in zip(TRIALS, scores)],
                     "chosen": best}
    if best:
        print("tuned settings", best, flush=True)
        k4 = best_full.replace("step 40", "step 40 (no history)")
        out["tuned"] = run_tests(t, {best_full: feats}, {k4: sets4[k4]}, best, t0)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (S.R5 / "land_flow_tuning.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
