"""
Downstream - Step 51: the daily forecast for the live test (uses ONLY the frozen model from step 50).

For a day D it scores every site in frozen/site_reference.csv.gz (about 44,000 US sites):
  1. radar rain: NOAA MRMS 24-hour totals for D and the 30 days before (the file ending 12:00 UTC on D,
     same as in training), read at each site and as the 5 km maximum. Cached in live_cache/rain/.
  2. past results: frozen/sample_history.parquet plus any newer Water Quality Portal results downloaded
     with --refresh-wqp (only results dated before D are used). Sites with none use the untested model.
  3. nearby and watershed results, land cover, population, site type, rain vs local normal: as in training.
  4. river flow: USGS daily mean flow for the day before D (D's own mean is not final yet in the morning).
  5. model -> recalibrated risk (step 48) -> tier: High >= 60%, Elevated 30-60%, Lower < 30%. No "safe" tier.
  6. the same day's risk as if the site had never been tested: its own past results are hidden and the
     untested model is used (risk_as_untested). Every site in the list has past results, so this column is
     what tests the Invisible Hotspots model.
Writes live/predictions/D.csv.gz and live/predictions/D.json (fingerprint, counts). Commit both to the
public GitHub repo the same day: the commit time is the proof the forecast came before the lab results.

Usage (from the Downstream folder, after step 50):
  python 51_predict_daily.py                     # today (UTC); run after about 15:00 UTC when the rain file is out
  python 51_predict_daily.py --date 2027-01-05
A forecast that already exists is never replaced (use --overwrite only for practice runs outside the live test).
  python 51_predict_daily.py --refresh-wqp       # first download Portal results from the last 120 days
"""
import argparse
import datetime as dt
import importlib.util
import json
import multiprocessing as mp
import sys
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def mod(name, file):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m                 # lets worker processes find the module's functions
    sp.loader.exec_module(m)
    return m


R37 = mod("s37", "37_us_radar_rain.py")
CAL = mod("s48", "48_calibration.py")
C, S = CAL.C, CAL.S
FROZEN, CACHE, OUT = Path("frozen"), Path("live_cache"), Path("live/predictions")
TIERS = [(0.6, "High"), (0.3, "Elevated"), (0.0, "Lower")]


MIN_COVER = 0.90          # a day's rain is used/kept only if this share of sites in each map area has a value


# ---------------------------------------------------------------- inputs
def rain_cover(r, dom):
    """Lowest share of sites with a rain value over the map areas (a missing CONUS file gives 0)."""
    return min(np.isfinite(r[dom == a]).mean() for a in np.unique(dom))


def rain_window(ref, day):
    """31 x n arrays (row k = day D-k) of 24-hour rain at each site and its 5 km maximum (mm)."""
    (CACHE / "rain").mkdir(parents=True, exist_ok=True)
    lat, lon = ref.lat.to_numpy(), ref.lon.to_numpy()
    dom = ref.state.map(lambda s: R37.DOMAIN_OF_STATE.get(s, "CONUS")).to_numpy()
    days = [day - dt.timedelta(k) for k in range(31)]
    need = [d for d in days if not (CACHE / "rain" / f"{d:%Y%m%d}.npz").exists()]
    jobs = [(pd.Timestamp(d), lat, lon, dom) for d in need]
    got = {}
    if "fork" in mp.get_all_start_methods():       # Linux / GitHub: 4 days at a time
        with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex:
            res = ex.map(R37.read_day, jobs)
            for d, r, r5 in res:
                got[pd.Timestamp(d).date()] = (r, r5)
    else:                                           # one day at a time (only slow the first run)
        for job in jobs:
            d, r, r5 = R37.read_day(job)
            got[pd.Timestamp(d).date()] = (r, r5)
    for d, (r, r5) in got.items():                  # keep complete days only, so a failed download is retried next time
        if rain_cover(r, dom) >= MIN_COVER:
            np.savez(CACHE / "rain" / f"{d:%Y%m%d}.npz", r=r, r5=r5, sites=ref.site.to_numpy())
        else:
            print(f"   rain for {d} is incomplete: not kept, will be tried again tomorrow", flush=True)
    R, R5 = np.full((31, len(ref)), np.nan, np.float32), np.full((31, len(ref)), np.nan, np.float32)
    for k, d in enumerate(days):
        if d in got:
            R[k], R5[k] = got[d]
            continue
        z = np.load(CACHE / "rain" / f"{d:%Y%m%d}.npz", allow_pickle=True)
        idx = pd.Index(z["sites"]).get_indexer(ref.site)
        ok = idx >= 0
        R[k, ok], R5[k, ok] = z["r"][idx[ok]], z["r5"][idx[ok]]
    if rain_cover(R[0], dom) < MIN_COVER:
        raise SystemExit(f"Radar rain for {day} is missing or incomplete (it usually appears about 13:00 UTC). Try later.")
    return R, R5


def rain_features(R, R5):
    """Same definitions as steps 38 and 40 (win[:, 0] = the sample day)."""
    win, win5 = R.T, R5.T[:, :3]
    f = pd.DataFrame(index=range(win.shape[0]))
    with np.errstate(all="ignore"):
        for n in (1, 3, 7, 14):
            f[f"rain_{n}d"] = np.where(np.isnan(win[:, :n]).all(1), np.nan, np.nansum(win[:, :n], 1))
        for c, w in (("rain_max1d_3d", win[:, :3]), ("rain_max1d_7d", win[:, :7]), ("rain5km_max1d_3d", win5)):
            m = np.nanmax(np.where(np.isnan(w), -1, w), 1)
            f[c] = np.where(m < 0, np.nan, m)
        heavy = np.nan_to_num(win[:, :7]) >= S.HEAVY
        f["days_since_heavy"] = np.where(heavy.any(1), heavy.argmax(1), 8)
        f["rain_30d"] = np.nansum(win[:, :30], 1)
        f["rain_max1d_14d"] = np.nanmax(np.nan_to_num(win[:, :14], nan=0), 1)
        r0, r1 = np.nan_to_num(win[:, 0]), np.nan_to_num(win[:, 1])
        f["rain_today_share"] = np.where(r0 + r1 > 1, r0 / (r0 + r1), np.nan)
    wet = np.nan_to_num(win) >= C.WET
    last_wet = np.where(wet[:, :8].any(1), wet[:, :8].argmax(1), -1)
    dry = np.full(len(f), np.nan)
    for k in range(8):
        m = last_wet == k
        if m.any():
            w = wet[m, k + 1:]
            dry[m] = np.where(w.any(1), w.argmax(1), w.shape[1])
    f["dry_days_before"] = dry
    f["first_flush"] = ((np.nan_to_num(f.rain_max1d_3d.to_numpy()) >= S.HEAVY) & (dry >= 7)).astype(int)
    return f


def refresh_wqp(day):
    """Portal results from the last 120 days, every state, the three fecal indicators -> live_cache/new_samples.parquet."""
    S01 = mod("s01", "01_count_storm_samples.py")
    R29 = mod("s29", "29_fetch_rain_event_samples.py")
    rows = []
    for st in R29.COASTAL:
        for char in S.LIMIT:
            try:
                d = S01.download(st, char, day - dt.timedelta(120), day - dt.timedelta(1))
            except Exception as e:
                print(f"   {st} {char}: {e}", flush=True)
                continue
            if len(d):
                val = [S01.to_per_100ml(v, u) for v, u in zip(d.ResultMeasureValue, d["ResultMeasure/MeasureUnitCode"])]
                rows.append(pd.DataFrame({"site": d.MonitoringLocationIdentifier, "indicator": d.CharacteristicName,
                                          "date": pd.to_datetime(d.ActivityStartDate, errors="coerce"), "per100ml": val}))
    s = pd.concat(rows).dropna()
    s = s[s.indicator.isin(S.LIMIT) & (s.per100ml >= 0)]
    s["y"] = (s.per100ml > s.indicator.map(S.LIMIT)).astype(int)
    s["log"] = np.log10(s.per100ml.clip(lower=1))
    s = s.groupby(["site", "date", "indicator"], as_index=False).agg(y=("y", "max"), log=("log", "max"))
    CACHE.mkdir(exist_ok=True)
    s.to_parquet(CACHE / "new_samples.parquet", index=False)
    print(f"   {len(s):,} recent Portal results saved", flush=True)


def history(ref, day):
    h = pd.read_parquet(FROZEN / "sample_history.parquet")
    if (CACHE / "new_samples.parquet").exists():
        new = pd.read_parquet(CACHE / "new_samples.parquet").merge(ref[["site", "huc8", "cell", "lat", "lon"]], on="site")
        h = pd.concat([h, new]).drop_duplicates(["site", "indicator", "date"], keep="first")
    return h[h.date < pd.Timestamp(day)]


def flow(ref, day):
    """USGS daily mean flow for D-1 and D-4 at each site's gauge -> flow_ratio, flow_max3_ratio, flow_rise."""
    F = mod("s42", "42_streamflow.py")
    out = pd.DataFrame({"site": ref.site, "flow_ratio": np.nan, "flow_max3_ratio": np.nan, "flow_rise": np.nan})
    g = ref.dropna(subset=["gauge"])
    gs = sorted(g.gauge.astype(str).unique())
    parts = []
    for i in range(0, len(gs), 100):
        try:
            txt = F.get(F.DV_URL, {"format": "rdb", "sites": ",".join(gs[i:i + 100]), "parameterCd": "00060", "statCd": "00003",
                                   "startDT": f"{day - dt.timedelta(4):%Y-%m-%d}", "endDT": f"{day - dt.timedelta(1):%Y-%m-%d}"})
        except Exception:
            continue
        block = []
        for line in txt.splitlines() + ["#"]:
            if line.startswith("#"):
                if block:
                    d = F.rdb("\n".join(block))
                    vc = [c for c in d.columns if c.endswith("_00060_00003")]
                    if len(d) and vc:
                        parts.append(pd.DataFrame({"gauge": d.site_no, "date": pd.to_datetime(d.datetime),
                                                   "q": pd.to_numeric(d[vc[0]], errors="coerce")}))
                    block = []
                continue
            block.append(line)
    if not parts:
        print("   no live river flow (USGS unreachable): flow features left blank", flush=True)
        return out
    q = pd.concat(parts).dropna().sort_values(["gauge", "date"])
    last = q.groupby("gauge").tail(1).set_index("gauge").q
    max3 = q.groupby("gauge").tail(3).groupby("gauge").q.max()
    first = q.groupby("gauge").head(1).set_index("gauge").q
    gg = ref.gauge.astype(str)
    out["flow_ratio"] = (gg.map(last) / ref.usual_flow).to_numpy()
    out["flow_max3_ratio"] = (gg.map(max3) / ref.usual_flow).to_numpy()
    out["flow_rise"] = ((gg.map(last) + 0.01) / (gg.map(first) + 0.01)).to_numpy()
    return out


# ---------------------------------------------------------------- model
def load_models():
    feats = json.loads((FROZEN / "features.json").read_text())
    models = {}
    for name in ("with_history", "untested"):
        models[name] = {"base": lgb.Booster(model_file=str(FROZEN / "models" / f"{name}.txt"))}
        for r in feats["finetune_regions"]:
            p = FROZEN / "models" / f"{name}__{r.replace(' ', '_')}.txt"
            if p.exists():
                models[name][r] = lgb.Booster(model_file=str(p))
    cal = json.loads((FROZEN / "calibrators.json").read_text()) if (FROZEN / "calibrators.json").exists() else None
    return feats, models, cal


def calibrator(d):
    c = CAL.Calib()
    c.__dict__.update(d)
    return c


def predict(X, region, feats, models, cal, name):
    m = models[name]
    p = m["base"].predict(X[feats[name]])
    for r, b in m.items():
        if r != "base" and (region == r).any():
            p[region == r] = b.predict(X.loc[region == r, feats[name]])
    if cal:
        c = cal[name]
        nat = calibrator(c["national"])
        if cal["kept"] == "national":
            return nat(p)
        return CAL.apply(nat, {r: calibrator(v) for r, v in c["by_region"].items()}, p, region)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=None)
    ap.add_argument("--refresh-wqp", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    day = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(dt.timezone.utc).date()
    if (OUT / f"{day}.csv.gz").exists() and not a.overwrite:
        print(f"The forecast for {day} already exists: left as it is.")
        return
    man = json.loads((FROZEN / "MANIFEST.json").read_text())
    ref = pd.read_csv(FROZEN / "site_reference.csv.gz", dtype={"state": str, "huc8": str, "gauge": str})
    ref["state"] = ref.state.str.zfill(2)
    if a.refresh_wqp:
        try:
            refresh_wqp(day)
        except Exception as e:                      # Portal down: forecast anyway with the results already known
            print(f"   Portal refresh failed ({type(e).__name__}: {e}); using the results already saved", flush=True)
    R, R5 = rain_window(ref, day)
    X = pd.concat([ref.reset_index(drop=True), rain_features(R, R5)], axis=1)
    print(f"rain read ({time.time() - t0:.0f}s)", flush=True)

    # past results at each site (for its main indicator), as in step 38
    h = history(ref, day)
    hs = h.merge(ref[["site", "indicator"]], on=["site", "indicator"]).sort_values("date")
    g = hs.groupby("site")
    agg = pd.DataFrame({"hist_n": g.size(), "hist_exceed_rate": g.y.mean(), "hist_mean_log": g.log.mean(),
                        "hist_last_log": g.log.last(), "days_since_last": (pd.Timestamp(day) - g.date.max()).dt.days})
    X = X.merge(agg, left_on="site", right_index=True, how="left")
    X["hist_n"] = X.hist_n.fillna(0)

    # nearby / watershed results: known = past results, the forecast rows are not known
    tgt = X[["site", "huc8", "cell", "lat", "lon"]].assign(date=pd.Timestamp(day), y=np.nan, log=np.nan)
    allr = pd.concat([h[["site", "huc8", "cell", "lat", "lon", "date", "y", "log"]], tgt], ignore_index=True)
    known = np.r_[np.ones(len(h), bool), np.zeros(len(tgt), bool)]
    area = C.area_features(allr, known).iloc[len(h):].reset_index(drop=True)
    X[C.AREA_DYN] = area[C.AREA_DYN].to_numpy()
    print(f"history and area features ({time.time() - t0:.0f}s)", flush=True)

    X = X.merge(flow(ref, day), on="site", how="left")
    X["rain_rel_p95"] = X.rain_max1d_3d / X.clim_p95.clip(lower=2.5) if "clim_p95" in X else np.nan
    X["rain7_rel_mean"] = X.rain_7d / (7 * X.clim_mean.clip(lower=0.25)) if "clim_mean" in X else np.nan
    for i, nm in (("ecoli", "Escherichia coli"), ("entero", "Enterococcus"), ("fecal", "Fecal Coliform")):
        X[f"ind_{i}"] = (X.indicator == nm).astype(int)
    doy = pd.Timestamp(day).dayofyear
    X["season_sin"], X["season_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    X["post_event"] = (X.rain_max1d_3d >= S.HEAVY).astype(int)

    feats, models, cal = load_models()
    region = X.region.to_numpy()
    tested = (X.hist_n > 0).to_numpy()
    p = np.empty(len(X))
    for mask, name in ((tested, "with_history"), (~tested, "untested")):
        if mask.any():
            p[mask] = predict(X[mask], region[mask], feats, models, cal, name)
    X["risk"] = np.round(p, 4)
    X["risk_as_untested"] = np.round(predict(X, region, feats, models, cal, "untested"), 4)
    X["model"] = np.where(tested, "with_history", "untested")
    X["tier"] = np.select([X.risk >= c for c, _ in TIERS], [n for _, n in TIERS], default="Lower")
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["site", "state", "region", "lat", "lon", "indicator", "model", "risk", "tier", "risk_as_untested", "rain_max1d_3d", "hist_n", "hist_exceed_rate"]
    X[cols].assign(date=str(day), fingerprint=man["model_fingerprint"]).to_csv(OUT / f"{day}.csv.gz", index=False)
    summ = {"date": str(day), "issued_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "model_fingerprint": man["model_fingerprint"], "sites": int(len(X)), "tested_sites": int(tested.sum()),
            "tiers": X.tier.value_counts().to_dict(), "sites_with_rain_data": int(np.isfinite(R[0]).sum()),
            "sites_with_flow": int(X.flow_ratio.notna().sum()), "seconds": round(time.time() - t0)}
    (OUT / f"{day}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
