"""
AguaAlerta - Step 1: How much post-hurricane water data exists?

Downloads fecal-indicator bacteria samples (E. coli, Enterococcus, fecal coliform)
from the Water Quality Portal (USGS + EPA + state agencies) for a window around
each hurricane, then reports how many samples, sites and exceedances each storm has.

This is the week-1 go/no-go check: a storm is usable for training/testing
if it has at least MIN_SAMPLES post-storm samples.

Run:
    pip install pandas requests
    python 01_count_storm_samples.py                # all storms
    python 01_count_storm_samples.py --storms Ian Ida

Outputs (in ./data/):
    raw_<storm>.csv          every sample downloaded for that storm window
    storm_summary.csv        one row per storm x indicator
"""

import argparse
import io
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

WQP_URL = "https://www.waterqualitydata.us/data/Result/search"

# Landfall (or closest-approach) dates. Window = 3 days before to 14 days after.
STORMS = {
    # name:     (state FIPS, landfall date, role)
    "Irma":     ("12", date(2017, 9, 10), "train"),
    "Michael":  ("12", date(2018, 10, 10), "train"),
    "Ian":      ("12", date(2022, 9, 28), "train"),
    "Idalia":   ("12", date(2023, 8, 30), "train"),
    "Helene":   ("12", date(2024, 9, 26), "train"),
    "Milton":   ("12", date(2024, 10, 9), "train"),
    "Laura":    ("22", date(2020, 8, 27), "test-region"),
    "Ida":      ("22", date(2021, 8, 29), "test-region"),
    "Harvey":   ("48", date(2017, 8, 25), "test-region"),
    "Maria":    ("72", date(2017, 9, 20), "puerto-rico"),
    "Fiona":    ("72", date(2022, 9, 18), "puerto-rico"),
}
STATE_NAMES = {"12": "Florida", "22": "Louisiana", "48": "Texas", "72": "Puerto Rico"}

# Indicator -> (WQP characteristic name, EPA single-sample threshold per 100 mL)
INDICATORS = {
    "E. coli":         ("Escherichia coli", 235),   # fresh water
    "Enterococcus":    ("Enterococcus", 70),        # marine (Florida advisory level)
    "Fecal coliform":  ("Fecal Coliform", 400),     # older fresh-water standard
}

DAYS_BEFORE, DAYS_AFTER = 3, 14
MIN_SAMPLES = 30


def wqp_date(d: date) -> str:
    return d.strftime("%m-%d-%Y")


def download(state: str, characteristic: str, start: date, end: date,
             retries: int = 3) -> pd.DataFrame:
    params = {
        "statecode": f"US:{state}",
        "characteristicName": characteristic,
        "startDateLo": wqp_date(start),
        "startDateHi": wqp_date(end),
        "sampleMedia": "Water",
        "mimeType": "csv",
        "zip": "no",
    }
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(WQP_URL, params=params, timeout=300)
            if r.status_code == 200:
                if not r.text.strip():
                    return pd.DataFrame()
                return pd.read_csv(io.StringIO(r.text), low_memory=False)
            print(f"    HTTP {r.status_code}, retry {attempt}/{retries}")
        except requests.RequestException as e:
            print(f"    {type(e).__name__}, retry {attempt}/{retries}")
        time.sleep(5 * attempt)
    raise RuntimeError(f"Download failed for {characteristic} in state {state}")


def to_per_100ml(value, unit) -> float:
    """Convert a result to counts per 100 mL. Returns NaN if the unit is unknown."""
    try:
        v = float(str(value).replace("<", "").replace(">", "").strip())
    except ValueError:
        return float("nan")
    u = str(unit).lower().replace(" ", "")
    if "/100ml" in u or "100ml" in u:          # cfu/100mL, MPN/100 mL, #/100mL
        return v
    if u.endswith("/ml") or u in {"cfu/ml", "mpn/ml"}:
        return v * 100
    return float("nan")


def summarize(storm: str, landfall: date, indicator: str, threshold: float,
              df: pd.DataFrame) -> dict:
    row = {"storm": storm, "indicator": indicator, "samples": 0, "sites": 0,
           "post_storm_samples": 0, "exceedances": 0, "exceedance_rate": None,
           "unknown_units": 0}
    if df.empty:
        return row
    d = pd.to_datetime(df.get("ActivityStartDate"), errors="coerce").dt.date
    vals = [to_per_100ml(v, u) for v, u in
            zip(df.get("ResultMeasureValue"), df.get("ResultMeasure/MeasureUnitCode"))]
    vals = pd.Series(vals, index=df.index)
    post = d >= landfall
    known = vals.notna()
    row["samples"] = int(len(df))
    row["sites"] = int(df.get("MonitoringLocationIdentifier").nunique())
    row["post_storm_samples"] = int((post & known).sum())
    row["unknown_units"] = int((~known).sum())
    exc = (vals > threshold) & post & known
    row["exceedances"] = int(exc.sum())
    if row["post_storm_samples"]:
        row["exceedance_rate"] = round(row["exceedances"] / row["post_storm_samples"], 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--storms", nargs="*", default=list(STORMS))
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rows = []

    for name in args.storms:
        if name not in STORMS:
            print(f"Unknown storm {name}; choose from {', '.join(STORMS)}")
            continue
        state, landfall, role = STORMS[name]
        start = landfall - timedelta(days=DAYS_BEFORE)
        end = landfall + timedelta(days=DAYS_AFTER)
        print(f"\n{name} ({STATE_NAMES[state]}, landfall {landfall}, role: {role})")
        frames = []
        for indicator, (char_name, threshold) in INDICATORS.items():
            print(f"  downloading {indicator} ...")
            df = download(state, char_name, start, end)
            print(f"    {len(df)} rows")
            rows.append({**summarize(name, landfall, indicator, threshold, df),
                         "state": STATE_NAMES[state], "role": role})
            if not df.empty:
                df["indicator"] = indicator
                frames.append(df)
        if frames:
            pd.concat(frames).to_csv(out / f"raw_{name}.csv", index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "storm_summary.csv", index=False)

    print("\n=== Post-storm samples per storm (all indicators) ===")
    if summary.empty:
        print("No data downloaded.")
        return
    per_storm = (summary.groupby(["storm", "state", "role"], sort=False)
                 .agg(post_storm_samples=("post_storm_samples", "sum"),
                      max_sites_one_indicator=("sites", "max"),
                      exceedances=("exceedances", "sum")).reset_index())
    per_storm["usable"] = per_storm["post_storm_samples"] >= MIN_SAMPLES
    print(per_storm.to_string(index=False))
    n_train = int(per_storm.query("role == 'train' and usable").shape[0])
    print(f"\nUsable Florida training storms: {n_train} (need at least 4)")
    print("GO" if n_train >= 4 else "NO-GO: narrow scope or add marine beach data")


if __name__ == "__main__":
    sys.exit(main())
