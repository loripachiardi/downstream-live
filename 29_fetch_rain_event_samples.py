"""
Downstream v5 - Step 29: download ALL fecal-bacteria samples (any date, not only hurricanes) for US
US states (all 50 + DC + Puerto Rico) from the Water Quality Portal. This is the raw material for the
heavy-rain-event dataset: later steps match each sample to the rain that fell before it.

Writes data/rain_events/raw/<state>_<indicator>_<year>.csv (only the columns we use) and prints a
summary table (samples, sites, share over the limit) per state, saved to data/rain_events/summary.csv.

It is slow (the Portal is slow): start with Puerto Rico alone, then add states.
Safe to stop and run again: finished files are skipped.

Usage (from the Downstream folder; it reuses the download code in 01_count_storm_samples.py):
  python 29_fetch_rain_event_samples.py --tier 1        # Gulf + Southeast coast (start here)
  python 29_fetch_rain_event_samples.py --tier 2        # Great Lakes, and so on up to --tier 5
  python 29_fetch_rain_event_samples.py --states 12 48  # specific states by FIPS code
  python 29_fetch_rain_event_samples.py --all           # every state (many hours; run overnight)
It also saves each state's monitoring-site list with coordinates to data/rain_events/stations_<state>.csv.
"""
import argparse
import io
import importlib.util
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

spec = importlib.util.spec_from_file_location("s01", Path(__file__).with_name("01_count_storm_samples.py"))
S01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S01)

# Every US state, grouped into rollout tiers (see RESULTS_v5.md section 11 for why this order).
TIERS = {
    1: {"12": "Florida", "22": "Louisiana", "48": "Texas", "01": "Alabama", "28": "Mississippi", "13": "Georgia",
        "45": "South Carolina", "37": "North Carolina"},                                   # Gulf + Southeast coast
    2: {"17": "Illinois", "18": "Indiana", "26": "Michigan", "39": "Ohio", "55": "Wisconsin", "27": "Minnesota",
        "36": "New York", "42": "Pennsylvania"},                                            # Great Lakes beaches
    3: {"51": "Virginia", "24": "Maryland", "10": "Delaware", "34": "New Jersey", "09": "Connecticut",
        "44": "Rhode Island", "25": "Massachusetts", "33": "New Hampshire", "23": "Maine", "11": "District of Columbia"},
    4: {"06": "California", "41": "Oregon", "53": "Washington", "15": "Hawaii", "02": "Alaska", "72": "Puerto Rico"},
    5: {"04": "Arizona", "05": "Arkansas", "08": "Colorado", "16": "Idaho", "19": "Iowa", "20": "Kansas",
        "21": "Kentucky", "29": "Missouri", "30": "Montana", "31": "Nebraska", "32": "Nevada", "35": "New Mexico",
        "38": "North Dakota", "40": "Oklahoma", "46": "South Dakota", "47": "Tennessee", "49": "Utah", "50": "Vermont",
        "54": "West Virginia", "56": "Wyoming"},                                            # inland rivers and lakes
}
COASTAL = {k: v for t in TIERS.values() for k, v in t.items()}  # all states, name kept for older notes
STATION_URL = "https://www.waterqualitydata.us/data/Station/search"
KEEP = ["MonitoringLocationIdentifier", "ActivityStartDate", "CharacteristicName", "ResultMeasureValue",
        "ResultMeasure/MeasureUnitCode", "ActivityMediaSubdivisionName", "OrganizationIdentifier"]
OUT = Path("data/rain_events/raw")


def fetch_year(st, char, yr):
    """One state, indicator and year. Busy states time out on a whole year, so fall back to months."""
    try:
        return S01.download(st, char, date(yr, 1, 1), date(yr, 12, 31))
    except RuntimeError:
        print(f"    whole year too big or Portal busy: trying month by month", flush=True)
    parts = []
    for m in range(1, 13):
        end = date(yr, 12, 31) if m == 12 else date(yr, m + 1, 1) - timedelta(days=1)
        if date(yr, m, 1) > date.today():
            break
        try:
            parts.append(S01.download(st, char, date(yr, m, 1), end))
        except RuntimeError:
            print(f"    FAILED {st} {char} {yr}-{m:02d}; run the script again later to retry", flush=True)
            return None
    parts = [x for x in parts if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="*", default=[], help="state FIPS codes, e.g. 12 48")
    ap.add_argument("--tier", type=int, choices=sorted(TIERS), help="a rollout tier, 1-5")
    ap.add_argument("--all", action="store_true", help="every state")
    ap.add_argument("--start", type=int, default=2015)
    ap.add_argument("--end", type=int, default=date.today().year)
    a = ap.parse_args()
    states = list(COASTAL) if a.all else (list(TIERS[a.tier]) if a.tier else a.states) or list(TIERS[1])
    OUT.mkdir(parents=True, exist_ok=True)
    Path("data/rain_events").mkdir(parents=True, exist_ok=True)
    rows = []
    for st in states:
        sf = Path("data/rain_events") / f"stations_{st}.csv"
        if not sf.exists():
            print(f"{COASTAL.get(st, st)}: site list ...", flush=True)
            r = requests.get(STATION_URL, params={"statecode": f"US:{st}", "sampleMedia": "Water",
                                                  "characteristicType": "Microbiological", "mimeType": "csv"}, timeout=600)
            r.raise_for_status()
            st_df = pd.read_csv(io.StringIO(r.text), low_memory=False)
            st_df[[c for c in ["MonitoringLocationIdentifier", "MonitoringLocationTypeName", "LatitudeMeasure",
                               "LongitudeMeasure", "HUCEightDigitCode"] if c in st_df.columns]].to_csv(sf, index=False)
        for label, (char, limit) in S01.INDICATORS.items():
            for yr in range(a.start, a.end + 1):
                f = OUT / f"{st}_{char.replace(' ', '_')}_{yr}.csv"
                if not f.exists():
                    print(f"{COASTAL.get(st, st)}: {label} {yr} ...", flush=True)
                    df = fetch_year(st, char, yr)
                    if df is None:  # Portal kept failing even month by month: skip, try again next run
                        continue
                    df = df[[c for c in KEEP if c in df.columns]] if len(df) else pd.DataFrame(columns=KEEP)
                    df.to_csv(f, index=False)
                df = pd.read_csv(f, low_memory=False)
                if len(df):
                    v = [S01.to_per_100ml(x, u) for x, u in zip(df["ResultMeasureValue"], df["ResultMeasure/MeasureUnitCode"])]
                    df["per100ml"] = v
                    df = df.dropna(subset=["per100ml"])
                    rows.append({"state": COASTAL.get(st, st), "indicator": label, "year": yr, "samples": len(df),
                                 "sites": df.MonitoringLocationIdentifier.nunique(),
                                 "over_limit": round(float((df.per100ml > limit).mean()), 3) if len(df) else None})
    summ = pd.DataFrame(rows)
    Path("data/rain_events").mkdir(parents=True, exist_ok=True)
    summ.to_csv("data/rain_events/summary.csv", index=False)
    if len(summ):
        print(summ.groupby(["state", "indicator"])[["samples", "sites"]].sum().to_string())


if __name__ == "__main__":
    main()
