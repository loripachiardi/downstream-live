"""
Downstream - Step 52: score the live test on the dates fixed in PROTOCOL_live_test.md (interim 1 on 2027-01-25,
interim 2 on 2027-03-15, final on 2027-06-01).

Matches every Water Quality Portal fecal-bacteria result collected during the test window to the forecast
that was committed for that site and day BEFORE the result existed (live/predictions/D.csv.gz, same
indicator only), then computes the pre-stated measures:
  AUROC with a 95% site-cluster bootstrap interval, overall / each site as if untested / after heavy rain
  versus the site-history rule and the best fixed rain rule from step 39 (0.25 inch in 3 days)
  calibration (ECE), and the top-10% hotspot hit rate per state and week
and checks each pre-stated target. Results go in live/live_test_results_<label>.json whatever they are.

Usage (from the Downstream folder; START = the first forecast day):
  python 52_score_live.py --start START --end 2027-01-18 --label interim1     # run on 2027-01-25
  python 52_score_live.py --start START --end 2027-03-08 --label interim2     # run on 2027-03-15
  python 52_score_live.py --start START --end 2027-03-31 --label final        # run on 2027-06-01
"""
import argparse
import datetime as dt
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def mod(name, file):
    sp = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


P51 = mod("s51", "51_predict_daily.py")
CAL, S = P51.CAL, P51.S
TARGETS = {"auroc_all": 0.85, "auroc_untested": 0.78, "beats_history_rule_all": 0.0, "beats_rain_rule_all": 0.10, "ece_all": 0.05}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--label", choices=["interim1", "interim2", "final"], required=True)
    a = ap.parse_args()
    start, end = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    res_f = P51.CACHE / f"test_results_{start}_{end}.parquet"
    if not a.skip_download or not res_f.exists():
        P51.refresh_wqp(end + dt.timedelta(1))          # last 120 days of Portal results (covers a Jan-Mar window)
        (P51.CACHE / "new_samples.parquet").rename(res_f)
    r = pd.read_parquet(res_f)
    r = r[(r.date >= pd.Timestamp(start)) & (r.date <= pd.Timestamp(end))]
    preds = []
    for f in sorted(P51.OUT.glob("*.csv.gz")):
        d = dt.date.fromisoformat(f.name[:10])
        if start <= d <= end:
            preds.append(pd.read_csv(f))
    p = pd.concat(preds)
    p["date"] = pd.to_datetime(p.date)
    m = r.merge(p, on=["site", "date", "indicator"], how="inner")
    m["event_id"] = m.state.astype(str) + "_" + m.date.dt.isocalendar().week.astype(str)
    out = {"label": a.label, "scored_on": str(dt.date.today()), "window": [str(start), str(end)], "results_in_window": int(len(r)), "matched_to_a_forecast": int(len(m)),
           "forecast_days": len(preds), "fingerprints": sorted(p.fingerprint.unique().tolist())}

    def block(d, col="risk"):
        if d.y.nunique() < 2 or len(d) < 50:
            return {"n": int(len(d)), "note": "too few results to score"}
        sc = {"Downstream": d[col].to_numpy(), "site-history rule": d.hist_exceed_rate.fillna(0.207).to_numpy(),  # no past results: the US unsafe share,
              "rain rule 0.25 in": (d.rain_max1d_3d.fillna(0) >= 6.35).astype(float).to_numpy()}
        b = S.boot(d, sc, b=1000)
        b["calibration"] = CAL.ece(d.y.to_numpy(), d[col].to_numpy())
        b["hotspots_top10pct"] = S.hotspot_hit_rate(d, d[col].to_numpy())
        b["n"], b["unsafe"], b["sites"] = int(len(d)), int(d.y.sum()), int(d.site.nunique())
        return b

    out["all"] = block(m)
    out["as_if_untested"] = block(m, "risk_as_untested")       # the site's own past results hidden (target L2)
    out["after_heavy_rain"] = block(m[m.rain_max1d_3d >= S.HEAVY])
    out["by_region"] = {g: block(x) for g, x in m.groupby("region")}
    A = out["all"]
    if "Downstream" in A:
        out["targets"] = {
            "auroc_all >= 0.85": A["Downstream"]["auroc"] >= TARGETS["auroc_all"],
            "auroc_as_if_untested >= 0.78": out["as_if_untested"].get("Downstream", {}).get("auroc", 0) >= TARGETS["auroc_untested"],
            "beats site-history rule (CI of difference above 0)": A["site-history rule"]["diff_ci95"][0] > 0,
            "beats rain rule by >= 0.10": A["rain rule 0.25 in"]["first_minus_this"] >= TARGETS["beats_rain_rule_all"],
            "ECE <= 0.05": A["calibration"]["ece"] <= TARGETS["ece_all"]}
    Path("live").mkdir(exist_ok=True)
    Path(f"live/live_test_results_{a.label}.json").write_text(json.dumps(out, indent=2, default=str))
    print(json.dumps({k: out[k] for k in ("matched_to_a_forecast", "forecast_days")} | {"targets": out.get("targets")}, indent=1, default=str))


if __name__ == "__main__":
    main()
