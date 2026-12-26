"""
Downstream - Step 38: the nationwide US model, region-aware, tested the strict way.

Inputs (all real data, no practice numbers):
  data/rain_events/raw/*.csv            fecal-bacteria samples from the Water Quality Portal (step 29)
  data/rain_events/stations_*.csv       site coordinates and site type (step 29)
  data/rain_events/site_rain_matrix.npz daily NOAA MRMS radar rain at every site (step 37)

What it does
  1. Builds one row per sample (site, day, indicator): unsafe = over the contact limit
     (E. coli 235, enterococci 70, fecal coliform 400 per 100 mL; same limits as v4).
     Features: radar rain before the sample (1/3/7/14 days, wettest day, 5 km wettest cell, days since
     >= 1 inch), site history from EARLIER samples only, indicator, site type, season.
  2. Groups the states into 9 US regions (Gulf+Southeast, Great Lakes, Northeast, Pacific, Mountain West,
     Interior, Hawaii, Alaska, Puerto Rico) and compares four ways to be "region-aware":
       pooled         one US model, no region information
       region-feature one US model that is told the region
       fine-tuned     the pooled model + 80 extra trees learned on that region only (step 25b design)
       separate       one model per region, trained on that region only
  3. Tests (every number is from data the model did not see):
       T1 leave-whole-events-out   heavy-rain events (state + week) held out together, 5 folds
       T2 forward in time          train on Oct 2020 - 2023, test on 2024 onwards
       T3 leave-one-region-out     a whole region held out (does it travel to a new region?)
       T4 untested sites           unseen sites, no history features (the "Invisible Hotspots" case)
     each against the 1-inch rain rule (rain in the last 3 days) and the site-history rule,
     with 95% site-bootstrap intervals (sites resampled, 200 draws).
  4. Hotspot hit rate: in each region and event week, if you could only test the top 10% of sites, what
     share of the unsafe samples would you find?

Usage (from the Downstream folder):
  python 38_us_nationwide_models.py               # everything (about 30-60 min on a laptop)
  python 38_us_nationwide_models.py --quick       # 20% of sites, to check it runs (a few minutes)
Writes data/rain_events/us_table.parquet, results_v5/us_nationwide.json, results_v5/us_predictions.csv.gz
"""
import argparse
import datetime as dt
import importlib.util
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

EV = Path("data/rain_events")
R5 = Path("results_v5")
HEAVY = 25.4                                 # 1 inch in mm
LIMIT = {"Escherichia coli": 235, "Enterococcus": 70, "Fecal Coliform": 400}
REGIONS = {
    "Gulf + Southeast": ["12", "22", "48", "01", "28", "13", "45", "37"],
    "Great Lakes": ["17", "18", "26", "39", "55", "27", "36", "42"],
    "Northeast + Mid-Atlantic": ["51", "24", "10", "34", "09", "44", "25", "33", "23", "11", "50"],
    "Pacific": ["06", "41", "53"],
    "Mountain West": ["04", "08", "16", "30", "32", "35", "49", "56"],
    "Interior": ["05", "19", "20", "21", "29", "31", "38", "40", "46", "47", "54"],
    "Hawaii": ["15"], "Alaska": ["02"], "Puerto Rico": ["72"],
}
REGION_OF = {s: r for r, ss in REGIONS.items() for s in ss}
RAINF = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_max1d_3d", "rain_max1d_7d", "rain5km_max1d_3d", "days_since_heavy"]
HISTF = ["hist_n", "hist_exceed_rate", "hist_mean_log", "hist_last_log", "days_since_last"]
SITEF = ["w_marine", "w_estuary", "w_lake", "w_river", "ind_ecoli", "ind_entero", "ind_fecal", "season_sin", "season_cos"]
REGF = ["reg_" + r.split()[0].lower() for r in REGIONS]
UP = set(RAINF[:-1]) | {"hist_exceed_rate", "hist_mean_log", "hist_last_log"}   # more rain/history -> not safer
DOWN = {"days_since_heavy"}
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------- data
def load_samples():
    spec = importlib.util.spec_from_file_location("s01", Path(__file__).with_name("01_count_storm_samples.py"))
    s01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s01)
    rows = []
    for f in sorted((EV / "raw").glob("*.csv")):
        d = pd.read_csv(f, low_memory=False)
        if not len(d):
            continue
        val = [s01.to_per_100ml(v, u) for v, u in zip(d.ResultMeasureValue, d["ResultMeasure/MeasureUnitCode"])]
        rows.append(pd.DataFrame({"site": d.MonitoringLocationIdentifier, "indicator": d.CharacteristicName,
                                  "date": pd.to_datetime(d.ActivityStartDate, errors="coerce"),
                                  "per100ml": val, "state": f.name.split("_")[0]}))
    s = pd.concat(rows, ignore_index=True).dropna(subset=["date", "per100ml"])
    s = s[s.indicator.isin(LIMIT) & (s.per100ml >= 0)]
    s["y"] = (s.per100ml > s.indicator.map(LIMIT)).astype(int)
    s["log"] = np.log10(s.per100ml.clip(lower=1))
    # one row per site, day and indicator (replicates and duplicates: keep the worst result)
    return s.groupby(["site", "date", "indicator", "state"], as_index=False).agg(y=("y", "max"), log=("log", "max"))


def load_stations():
    st = pd.concat([pd.read_csv(f, low_memory=False) for f in EV.glob("stations_*.csv")])
    t = st.MonitoringLocationTypeName.fillna("").str.lower()
    st["water"] = np.select([t.str.contains("beach|ocean|sea"), t.str.contains("estuar"), t.str.contains("lake|reservoir"),
                             t.str.contains("river|stream|creek|canal")], ["marine", "estuary", "lake", "river"], "other")
    return st.rename(columns={"MonitoringLocationIdentifier": "site", "LatitudeMeasure": "lat",
                              "LongitudeMeasure": "lon"})[["site", "lat", "lon", "water"]].drop_duplicates("site")


def add_rain(t):
    z = np.load(EV / "site_rain_matrix.npz", allow_pickle=True)
    days = pd.to_datetime(z["days"])
    si = pd.Index(z["sites"]).get_indexer(t.site)
    di = days.get_indexer(t.date)
    ok = (si >= 0) & (di >= 13)                        # needs the 14 days before the sample
    t = t[ok].copy()
    si, di = si[ok], di[ok]
    cols = np.unique(si)                               # only the sites that have samples
    R = z["r"][:, cols].astype(np.float32)
    R5 = z["r5"][:, cols].astype(np.float32)
    ci = np.searchsorted(cols, si)
    win = np.stack([R[di - k, ci] for k in range(14)], 1)        # rain on the sample day and the 13 before
    win5 = np.stack([R5[di - k, ci] for k in range(3)], 1)
    with np.errstate(all="ignore"):
        for n in (1, 3, 7, 14):
            t[f"rain_{n}d"] = np.where(np.isnan(win[:, :n]).all(1), np.nan, np.nansum(win[:, :n], 1))
        t["rain_max1d_3d"] = np.nanmax(np.where(np.isnan(win[:, :3]), -1, win[:, :3]), 1)
        t["rain_max1d_7d"] = np.nanmax(np.where(np.isnan(win[:, :7]), -1, win[:, :7]), 1)
        t["rain5km_max1d_3d"] = np.nanmax(np.where(np.isnan(win5), -1, win5), 1)
    for c in ("rain_max1d_3d", "rain_max1d_7d", "rain5km_max1d_3d"):
        t.loc[t[c] < 0, c] = np.nan
    heavy = np.nan_to_num(win[:, :7]) >= HEAVY
    t["days_since_heavy"] = np.where(heavy.any(1), heavy.argmax(1), 8)
    return t.dropna(subset=["rain_3d"])


def build_table():
    t = load_samples().merge(load_stations(), on="site", how="inner")
    t = t[t.date >= "2020-10-28"].sort_values(["site", "indicator", "date"]).reset_index(drop=True)
    t = add_rain(t).reset_index(drop=True)
    g = t.groupby(["site", "indicator"])
    t["hist_n"] = g.cumcount()
    t["hist_exceed_rate"] = (g.y.cumsum() - t.y) / t.hist_n.replace(0, np.nan)
    t["hist_mean_log"] = (g.log.cumsum() - t.log) / t.hist_n.replace(0, np.nan)
    t["hist_last_log"] = g.log.shift(1)
    t["days_since_last"] = (t.date - g.date.shift(1)).dt.days
    for w in ("marine", "estuary", "lake", "river"):
        t[f"w_{w}"] = (t.water == w).astype(int)
    for i, name in (("ecoli", "Escherichia coli"), ("entero", "Enterococcus"), ("fecal", "Fecal Coliform")):
        t[f"ind_{i}"] = (t.indicator == name).astype(int)
    doy = t.date.dt.dayofyear
    t["season_sin"], t["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    t["region"] = t.state.map(REGION_OF).fillna("Other")
    for r, c in zip(REGIONS, REGF):
        t[c] = (t.region == r).astype(int)
    t["post_event"] = (t.rain_max1d_3d >= HEAVY).astype(int)
    wk = t.date.dt.isocalendar()
    t["event_id"] = t.state + "_" + wk.year.astype(str) + "w" + wk.week.astype(str).str.zfill(2)
    return t


# ---------------------------------------------------------------- models
def model(feats, **kw):
    mono = [1 if f in UP else (-1 if f in DOWN else 0) for f in feats]
    return lgb.LGBMClassifier(**{**PARAMS, **kw}, monotone_constraints=mono)


def fit_predict(tr, te, feats):
    return model(feats).fit(tr[feats], tr.y).predict_proba(te[feats])[:, 1]


def region_variants(tr, te, feats):
    """The four ways to use region. Returns dict name -> predictions for te."""
    out = {}
    base = model(feats).fit(tr[feats], tr.y)
    out["pooled"] = base.predict_proba(te[feats])[:, 1]
    out["region-feature"] = fit_predict(tr, te, feats + REGF)
    ft, sep = np.empty(len(te)), np.empty(len(te))
    for r in te.region.unique():
        m_te, m_tr = (te.region == r).to_numpy(), (tr.region == r).to_numpy()
        if m_tr.sum() < 200 or tr.y[m_tr].nunique() < 2:   # too little regional data: fall back to pooled
            ft[m_te] = sep[m_te] = out["pooled"][m_te]
            continue
        f = model(feats, n_estimators=80, learning_rate=0.02, min_child_samples=20)
        f.fit(tr.loc[m_tr, feats], tr.y[m_tr], init_model=base.booster_)
        ft[m_te] = f.predict_proba(te.loc[m_te, feats])[:, 1]
        sep[m_te] = fit_predict(tr[m_tr], te[m_te], feats)
    out["fine-tuned"], out["separate"] = ft, sep
    return out


# ---------------------------------------------------------------- scoring
def wauc(y, s, w):
    """Weighted AUROC (ties count half). Weights = how often each sample's site was drawn."""
    o = np.argsort(s, kind="mergesort")
    y, s, w = y[o], s[o], w[o]
    _, start = np.unique(s, return_index=True)
    grp = np.repeat(np.arange(len(start)), np.diff(np.append(start, len(s))))
    wp, wn = np.bincount(grp, w * y), np.bincount(grp, w * (1 - y))
    below = np.cumsum(wn) - wn
    tot = wp.sum() * wn.sum()
    return float((wp * (below + 0.5 * wn)).sum() / tot) if tot > 0 else np.nan


def boot(df, scores, b=200):
    """Site-cluster bootstrap: point AUROC, 95% CI, and CI of (first score - each other score)."""
    y = df.y.to_numpy().astype(float)
    codes, sites = pd.factorize(df.site)
    arr = {k: np.asarray(v, float) for k, v in scores.items()}
    first = next(iter(arr))
    pts = {k: wauc(y, v, np.ones_like(y)) for k, v in arr.items()}
    draws = {k: [] for k in arr}
    for _ in range(b):
        w = np.bincount(RNG.integers(0, len(sites), len(sites)), minlength=len(sites))[codes].astype(float)
        a = {k: wauc(y, v, w) for k, v in arr.items()}
        for k in arr:
            draws[k].append(a[k] if k == first else a[first] - a[k])
    res = {}
    for k in arr:
        d = np.array(draws[k])
        res[k] = {"auroc": round(pts[k], 3)}
        if k == first:
            res[k]["ci95"] = [round(x, 3) for x in np.nanpercentile(d, [2.5, 97.5])]
        else:
            res[k]["first_minus_this"] = round(pts[first] - pts[k], 3)
            res[k]["diff_ci95"] = [round(x, 3) for x in np.nanpercentile(d, [2.5, 97.5])]
    res["_n"], res["_unsafe"], res["_sites"] = int(len(df)), int(y.sum()), int(len(sites))
    return res


def hotspot_hit_rate(df, score, top=0.10):
    """Within each event week (state + week), rank the sampled sites by score and keep the top 10%:
    share of all unsafe samples found there (recall) and share of picks that were unsafe (precision)."""
    d = df.assign(s=np.asarray(score))
    d["rank"] = d.groupby("event_id").s.rank(ascending=False, method="first")
    d["n"] = d.groupby("event_id").s.transform("size")
    pick = d["rank"] <= np.maximum(1, np.ceil(top * d.n))
    return {"recall": round(float(d.y[pick].sum() / max(1, d.y.sum())), 3), "precision": round(float(d.y[pick].mean()), 3),
            "share_tested": round(float(pick.mean()), 3)}


def rules(df):
    return {"1-inch rain rule": df.rain_3d.fillna(0).to_numpy(),
            "site-history rule": df.hist_exceed_rate.fillna(df.hist_exceed_rate.mean()).to_numpy()}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20%% of sites, to test the script")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the table even if it exists")
    a = ap.parse_args()
    tf = EV / "us_table.parquet"
    t0 = time.time()
    if tf.exists() and not a.rebuild:
        t = pd.read_parquet(tf)
    else:
        t = build_table()
        t.to_parquet(tf)
    if a.quick:
        keep = pd.Series(t.site.unique()).sample(frac=0.2, random_state=1)
        t = t[t.site.isin(keep)].reset_index(drop=True)
    full = RAINF + HISTF + SITEF
    nohist = RAINF + SITEF
    out = {"data": {"samples": len(t), "sites": int(t.site.nunique()), "states": int(t.state.nunique()),
                    "first_day": str(t.date.min().date()), "last_day": str(t.date.max().date()),
                    "unsafe_share": round(t.y.mean(), 3), "post_event_samples": int(t.post_event.sum()),
                    "unsafe_share_post_event": round(t[t.post_event == 1].y.mean(), 3),
                    "unsafe_share_dry": round(t[t.post_event == 0].y.mean(), 3),
                    "heavy_rain_events": int(t[t.post_event == 1].event_id.nunique())}}
    out["data"]["by_region"] = (t.groupby("region").agg(samples=("y", "size"), sites=("site", "nunique"),
                                                        unsafe_share=("y", "mean"), post_event=("post_event", "sum"))
                                .round(3).reset_index().to_dict("records"))
    print(json.dumps(out["data"], indent=1, default=str), flush=True)

    # T1 leave whole events out, four region-aware variants
    P = {k: np.full(len(t), np.nan) for k in ("pooled", "region-feature", "fine-tuned", "separate")}
    for i, (tr, te) in enumerate(GroupKFold(5).split(t, t.y, t.event_id)):
        v = region_variants(t.iloc[tr], t.iloc[te], full)
        for k in P:
            P[k][te] = v[k]
        print(f"T1 fold {i + 1}/5 done ({time.time() - t0:.0f}s)", flush=True)
    R = rules(t)
    t1 = {"all_regions": boot(t, {**P, **R})}
    ev = (t.post_event == 1).to_numpy()
    t1["after_heavy_rain_only"] = boot(t[ev], {**{k: v[ev] for k, v in P.items()}, **{k: v[ev] for k, v in R.items()}})
    t1["by_region"] = {}
    for r, g in t.groupby("region"):
        m = (t.region == r).to_numpy()
        if g.y.nunique() == 2 and len(g) >= 300:
            t1["by_region"][r] = boot(g, {**{k: v[m] for k, v in P.items()}, **{k: v[m] for k, v in R.items()}}, b=100)
    best = max(P, key=lambda k: t1["all_regions"][k]["auroc"])
    t1["best_variant"] = best
    t1["hotspots_top10pct"] = {k: hotspot_hit_rate(t, v) for k, v in {best: P[best], **R}.items()}
    out["T1_leave_whole_events_out"] = t1

    # T2 forward in time
    tr, te = t[t.date < "2024-01-01"], t[t.date >= "2024-01-01"]
    if len(te) > 500 and len(tr) > 500:
        v = region_variants(tr, te, full)
        out["T2_forward_in_time"] = boot(te, {best: v[best], "pooled": v["pooled"], **rules(te)})
    print(f"T2 done ({time.time() - t0:.0f}s)", flush=True)

    # T3 leave one region out (no region information can help here; the model has never seen the region)
    p3 = np.full(len(t), np.nan)
    for r in t.region.unique():
        m = (t.region == r).to_numpy()
        p3[m] = fit_predict(t[~m], t[m], full)
    out["T3_leave_one_region_out"] = {r: boot(g, {"Downstream (never saw this region)": p3[(t.region == r).to_numpy()],
                                                  **{k: v[(t.region == r).to_numpy()] for k, v in R.items()}}, b=100)
                                      for r, g in t.groupby("region") if g.y.nunique() == 2 and len(g) >= 300}
    print(f"T3 done ({time.time() - t0:.0f}s)", flush=True)

    # T4 untested sites: unseen sites, no history
    p4 = np.full(len(t), np.nan)
    for tr, te in GroupKFold(5).split(t, t.y, t.site):
        p4[te] = region_variants(t.iloc[tr], t.iloc[te], nohist)[best]
    out["T4_untested_sites"] = {"all_regions": boot(t, {"Downstream, no history, unseen sites": p4,
                                                        "1-inch rain rule": R["1-inch rain rule"]}),
                                "by_region": {r: boot(g, {"Downstream, no history, unseen sites": p4[(t.region == r).to_numpy()],
                                                          "1-inch rain rule": R["1-inch rain rule"][(t.region == r).to_numpy()]}, b=100)
                                              for r, g in t.groupby("region") if g.y.nunique() == 2 and len(g) >= 300},
                                "hotspots_top10pct": {"Downstream, untested": hotspot_hit_rate(t, p4),
                                                      "1-inch rain rule": hotspot_hit_rate(t, R["1-inch rain rule"])}}
    print(f"T4 done ({time.time() - t0:.0f}s)", flush=True)

    m = model(full + REGF).fit(t[full + REGF], t.y)
    imp = pd.Series(m.booster_.feature_importance("gain"), index=full + REGF)
    out["top_features"] = (imp / imp.sum()).sort_values(ascending=False).head(12).round(3).to_dict()
    out["quick_run"] = a.quick
    out["minutes"] = round((time.time() - t0) / 60, 1)
    R5.mkdir(exist_ok=True)
    name = "us_nationwide_quick.json" if a.quick else "us_nationwide.json"
    (R5 / name).write_text(json.dumps(out, indent=2, default=str))
    if not a.quick:
        pd.DataFrame({"site": t.site, "date": t.date.dt.date, "indicator": t.indicator, "region": t.region, "y": t.y,
                      "lat": t.lat, "lon": t.lon, "p_events_out": P[best], "p_untested": p4, "p_region_out": p3,
                      "rain_3d": t.rain_3d}).to_csv(R5 / "us_predictions.csv.gz", index=False)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
