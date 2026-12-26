"""
Downstream - Step 40: new inputs, tested one group at a time on the held-out tests.

Adds two groups of features to step 38's table, then checks whether each group really helps.

  timing   rain timing from the radar (no new download):
           rain in the last 30 days, dry days before the latest real rain (>= 0.25 in), rain on the sample day vs the
           day before, the wettest day in the last 14 days, and "first flush" = heavy rain after >= 7 dry days
  area     what OTHER sites nearby showed earlier (only results at least 2 days old, so a lab would have reported them):
           - share unsafe and mean level at other sites in the same 8-digit watershed (HUC8), all earlier samples
           - the same within ~10 km (0.1 degree grid cell and its 8 neighbours)
           - share unsafe at other sites within ~10 km in the last 2-8 days ("is the neighbourhood dirty right now?")
           - site position (latitude, longitude)
           For the untested-sites test these are rebuilt in every fold from the TRAINING sites only, so a held-out site
           never borrows from another held-out site.

Tests (same as step 38, region-aware model): T1 whole events left out, T2 forward in time, T4 untested sites.
A group is kept only if it helps on the held-out tests (95% bootstrap CI of the gain above 0).

Usage (from the Downstream folder, after steps 37 and 38):  python 40_context_features.py
Writes data/rain_events/us_table_v2.parquet and results_v5/context_features.json
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

spec = importlib.util.spec_from_file_location("s38", Path(__file__).with_name("38_us_nationwide_models.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
EV, R5 = S.EV, S.R5
WET = 6.35            # 0.25 inch: "real rain"
LAG_MIN, LAG_MAX = 2, 8

TIMING = ["rain_30d", "dry_days_before", "rain_today_share", "rain_max1d_14d", "first_flush"]
AREA_STATIC = ["lat", "lon"]
AREA_DYN = ["huc_rate", "huc_meanlog", "huc_n", "cell_rate", "cell_meanlog", "cell_n", "near_recent_rate", "near_recent_n"]
AREA = AREA_STATIC + AREA_DYN
S.UP |= {"rain_30d", "rain_max1d_14d", "first_flush"}


# ---------------------------------------------------------------- timing
def timing_features(t):
    z = np.load(EV / "site_rain_matrix.npz", allow_pickle=True)
    days = pd.to_datetime(z["days"])
    si = pd.Index(z["sites"]).get_indexer(t.site)
    di = days.get_indexer(t.date)
    cols = np.unique(si)
    R = z["r"][:, cols].astype(np.float32)
    ci = np.searchsorted(cols, si)
    lag = np.arange(31)
    rows = di[:, None] - lag[None, :]
    win = np.where(rows >= 0, R[np.clip(rows, 0, None), ci[:, None]], np.nan)   # [sample, day back 0..30]
    out = pd.DataFrame(index=t.index)
    with np.errstate(all="ignore"):
        out["rain_30d"] = np.nansum(win[:, :30], 1)
        out["rain_max1d_14d"] = np.nanmax(np.nan_to_num(win[:, :14], nan=0), 1)
        r0, r1 = np.nan_to_num(win[:, 0]), np.nan_to_num(win[:, 1])
        out["rain_today_share"] = np.where(r0 + r1 > 1, r0 / (r0 + r1), np.nan)
    wet = np.nan_to_num(win) >= WET
    last_wet = np.where(wet[:, :8].any(1), wet[:, :8].argmax(1), -1)          # most recent real rain within a week
    dry = np.full(len(t), np.nan)
    for k in range(8):                                                           # dry days before that rain
        m = last_wet == k
        if m.any():
            w = wet[m, k + 1:]
            dry[m] = np.where(w.any(1), w.argmax(1), w.shape[1])
    out["dry_days_before"] = dry
    out["first_flush"] = ((np.nan_to_num(t.rain_max1d_3d.to_numpy()) >= S.HEAVY) & (dry >= 7)).astype(int)
    return out


# ---------------------------------------------------------------- area
def _cum_other(t, key, known):
    """For each sample: share unsafe / mean log / count of EARLIER samples (>= LAG_MIN days before) at OTHER known
    sites with the same key. 'known' = samples allowed to be used as information."""
    k = t[known]
    day = (t.date - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
    kd = day[known.to_numpy()] if hasattr(known, "to_numpy") else day[known]
    agg = pd.DataFrame({"key": k[key].to_numpy(), "d": kd, "y": k.y.to_numpy(), "l": k.log.to_numpy()})
    g = agg.groupby(["key", "d"]).agg(n=("y", "size"), y=("y", "sum"), l=("l", "sum")).reset_index().sort_values(["key", "d"])
    for c in ("n", "y", "l"):
        g["c" + c] = g.groupby("key")[c].cumsum()
    # site's own contribution, to subtract
    sg = pd.DataFrame({"site": k.site.to_numpy(), "d": kd, "y": k.y.to_numpy(), "l": k.log.to_numpy()})
    sg = sg.groupby(["site", "d"]).agg(n=("y", "size"), y=("y", "sum"), l=("l", "sum")).reset_index().sort_values(["site", "d"])
    for c in ("n", "y", "l"):
        sg["c" + c] = sg.groupby("site")[c].cumsum()
    q = pd.DataFrame({"key": t[key].to_numpy(), "site": t.site.to_numpy(), "d": day - LAG_MIN, "i": np.arange(len(t))}).sort_values("d")
    a = pd.merge_asof(q, g.sort_values("d")[["key", "d", "cn", "cy", "cl"]], on="d", by="key", direction="backward")
    b = pd.merge_asof(q, sg.sort_values("d")[["site", "d", "cn", "cy", "cl"]], on="d", by="site", direction="backward")
    a = a.sort_values("i")
    b = b.sort_values("i")
    n = a.cn.fillna(0).to_numpy() - b.cn.fillna(0).to_numpy()
    y = a.cy.fillna(0).to_numpy() - b.cy.fillna(0).to_numpy()
    l = a.cl.fillna(0).to_numpy() - b.cl.fillna(0).to_numpy()
    with np.errstate(all="ignore"):
        return np.where(n > 0, y / n, np.nan), np.where(n > 0, l / n, np.nan), n


def _near_recent(t, known):
    """Share unsafe at OTHER known sites in the same or a neighbouring 0.1-degree cell, 2-8 days before."""
    day = (t.date - pd.Timestamp("2020-01-01")).dt.days.to_numpy()
    cx, cy = np.floor(t.lon.to_numpy() * 10).astype(int), np.floor(t.lat.to_numpy() * 10).astype(int)
    km = known.to_numpy() if hasattr(known, "to_numpy") else known
    base = pd.DataFrame({"cx": cx[km], "cy": cy[km], "d": day[km], "y": t.y.to_numpy()[km], "site": t.site.to_numpy()[km]})
    cell = base.groupby(["cx", "cy", "d"]).agg(n=("y", "size"), y=("y", "sum")).reset_index()
    own = base.groupby(["site", "d"]).agg(n=("y", "size"), y=("y", "sum")).reset_index()
    N, Y = np.zeros(len(t)), np.zeros(len(t))
    q = pd.DataFrame({"cx": cx, "cy": cy, "d": day, "site": t.site.to_numpy()})
    for lag in range(LAG_MIN, LAG_MAX + 1):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                m = q.assign(cx=q.cx + dx, cy=q.cy + dy, d=q.d - lag).merge(cell, on=["cx", "cy", "d"], how="left")
                N += m.n.fillna(0).to_numpy()
                Y += m.y.fillna(0).to_numpy()
        m = q.assign(d=q.d - lag).merge(own, on=["site", "d"], how="left")   # remove the site's own results
        N -= m.n.fillna(0).to_numpy()
        Y -= m.y.fillna(0).to_numpy()
    with np.errstate(all="ignore"):
        return np.where(N > 0, Y / N, np.nan), N


def area_features(t, known=None):
    known = np.ones(len(t), bool) if known is None else known
    out = pd.DataFrame(index=t.index)
    out["huc_rate"], out["huc_meanlog"], out["huc_n"] = _cum_other(t, "huc8", known)
    out["cell_rate"], out["cell_meanlog"], out["cell_n"] = _cum_other(t, "cell", known)
    out["near_recent_rate"], out["near_recent_n"] = _near_recent(t, known)
    return out


def load():
    tf = EV / "us_table_v2.parquet"
    if tf.exists():
        return pd.read_parquet(tf)
    t = pd.read_parquet(EV / "us_table.parquet")
    st = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("MonitoringLocationIdentifier", "HUCEightDigitCode"),
                                dtype=str) for f in EV.glob("stations_*.csv")]).drop_duplicates("MonitoringLocationIdentifier")
    t = t.merge(st.rename(columns={"MonitoringLocationIdentifier": "site", "HUCEightDigitCode": "huc8"}), on="site", how="left")
    t["huc8"] = t.huc8.str.replace(r"\.0$", "", regex=True).str.zfill(8)  # site lists store "3090205.0"
    t["huc8"] = t.huc8.fillna("none_" + t.site)                     # no watershed code: the site is its own group
    t["cell"] = (np.floor(t.lon * 10).astype(int)).astype(str) + "_" + (np.floor(t.lat * 10).astype(int)).astype(str)
    t = pd.concat([t, timing_features(t), area_features(t)], axis=1)
    t.to_parquet(tf)
    return t


def predict(tr, te, feats):
    """The region-aware model (one US model told the region), the best variant in step 38."""
    return S.fit_predict(tr, te, feats + S.REGF)


def main():
    import sys
    t0 = time.time()
    t = load()
    if "--only-t4b" in sys.argv:  # re-run just the 10 km test and add it to the saved results
        return only_t4b(t, t0)
    print(f"table ready: {len(t):,} rows ({time.time() - t0:.0f}s)", flush=True)
    base = S.RAINF + S.HISTF + S.SITEF
    sets = {"step 38": base, "+ timing": base + TIMING, "+ area": base + AREA, "+ timing + area": base + TIMING + AREA}
    out = {}
    # T1 whole events left out
    folds = list(GroupKFold(5).split(t, t.y, t.event_id))
    P = {k: np.full(len(t), np.nan) for k in sets}
    for tr, te in folds:
        for k, f in sets.items():
            P[k][te] = predict(t.iloc[tr], t.iloc[te], f)
    out["T1_leave_whole_events_out"] = S.boot(t, P)
    ev = (t.post_event == 1).to_numpy()
    out["T1_after_heavy_rain"] = S.boot(t[ev], {k: v[ev] for k, v in P.items()})
    print("T1", {k: v["auroc"] for k, v in out["T1_leave_whole_events_out"].items() if isinstance(v, dict)}, flush=True)
    # T2 forward in time
    tr, te = t[t.date < "2024-01-01"], t[t.date >= "2024-01-01"]
    out["T2_forward_in_time"] = S.boot(te, {k: predict(tr, te, f) for k, f in sets.items()})
    print("T2", {k: v["auroc"] for k, v in out["T2_forward_in_time"].items() if isinstance(v, dict)}, flush=True)
    # T4 untested sites: no own-site history; area features rebuilt from training sites only
    nohist = S.RAINF + S.SITEF
    sets4 = {"step 38 (no history)": nohist, "+ timing": nohist + TIMING, "+ area": nohist + AREA,
             "+ timing + area": nohist + TIMING + AREA}
    P4 = {k: np.full(len(t), np.nan) for k in sets4}
    for i, (tr, te) in enumerate(GroupKFold(5).split(t, t.y, t.site)):
        known = np.zeros(len(t), bool)
        known[tr] = True
        tt = t.copy()
        tt[AREA_DYN] = area_features(t, known)[AREA_DYN]
        for k, f in sets4.items():
            P4[k][te] = predict(tt.iloc[tr], tt.iloc[te], f)
        print(f"T4 fold {i + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    out["T4_untested_sites"] = S.boot(t, P4)
    out["T4_by_region"] = {r: S.boot(g, {k: v[(t.region == r).to_numpy()] for k, v in P4.items()}, b=100)
                           for r, g in t.groupby("region") if g.y.nunique() == 2 and len(g) >= 300}
    out["T4_hotspots_top10pct"] = {k: S.hotspot_hit_rate(t, v) for k, v in P4.items()}
    print("T4", {k: v["auroc"] for k, v in out["T4_untested_sites"].items() if isinstance(v, dict)}, flush=True)
    # T4b untested AREAS: whole ~10 km grid cells held out, so no nearby site is known at all (the hardest case:
    # a place where nobody tests anywhere close). Area features come only from farther away (e.g. the same watershed).
    P4b = {k: np.full(len(t), np.nan) for k in ("step 38 (no history)", "+ timing + area")}
    for i, (tr, te) in enumerate(GroupKFold(5).split(t, t.y, t.cell)):
        known = np.zeros(len(t), bool)
        known[tr] = True
        tt = t.copy()
        tt[AREA_DYN] = area_features(t, known)[AREA_DYN]
        for k in P4b:
            P4b[k][te] = predict(tt.iloc[tr], tt.iloc[te], sets4[k])
        print(f"T4b fold {i + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    out["T4b_untested_10km_areas"] = S.boot(t, {**P4b, "1-inch rain rule": t.rain_3d.fillna(0).to_numpy()})
    out["T4b_hotspots_top10pct"] = {k: S.hotspot_hit_rate(t, v) for k, v in P4b.items()}
    print("T4b", {k: v["auroc"] for k, v in out["T4b_untested_10km_areas"].items() if isinstance(v, dict)}, flush=True)
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (R5 / "context_features.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"p_events_out": P["+ timing + area"], "p_untested": P4["+ timing + area"]}).to_csv(
        R5 / "context_predictions.csv.gz", index=False)


def only_t4b(t, t0):
    nohist = S.RAINF + S.SITEF
    sets4 = {"step 38 (no history)": nohist, "+ timing + area": nohist + TIMING + AREA}
    out = json.loads((R5 / "context_features.json").read_text())
    P4b = {k: np.full(len(t), np.nan) for k in sets4}
    for i, (tr, te) in enumerate(GroupKFold(5).split(t, t.y, t.cell)):
        known = np.zeros(len(t), bool)
        known[tr] = True
        tt = t.copy()
        tt[AREA_DYN] = area_features(t, known)[AREA_DYN]
        for k in P4b:
            P4b[k][te] = predict(tt.iloc[tr], tt.iloc[te], sets4[k])
        print(f"T4b fold {i + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    out["T4b_untested_10km_areas"] = S.boot(t, {**P4b, "1-inch rain rule": t.rain_3d.fillna(0).to_numpy()})
    out["T4b_by_region"] = {r: S.boot(g, {k: v[(t.region == r).to_numpy()] for k, v in P4b.items()}, b=100)
                            for r, g in t.groupby("region") if g.y.nunique() == 2 and len(g) >= 300}
    out["T4b_hotspots_top10pct"] = {k: S.hotspot_hit_rate(t, v) for k, v in P4b.items()}
    print("T4b", {k: v["auroc"] for k, v in out["T4b_untested_10km_areas"].items() if isinstance(v, dict)}, flush=True)
    (R5 / "context_features.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
