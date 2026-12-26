"""
Downstream - Step 42: river flow from USGS stream gauges (is the river high, rising or falling?).

For each water-quality site, the nearest USGS gauge with daily discharge in the SAME 8-digit watershed (HUC8),
within 25 km. Then, for every sample:
  flow_ratio       flow that day / the gauge's usual (median) flow     (median from Oct 2020-2023 only, so the
                   forward-in-time test never uses future flows to set "usual")
  flow_max3_ratio  highest flow in the last 3 days / usual flow
  flow_rise        flow that day / flow 3 days before (above 1 = rising, below 1 = falling after a peak)
  gauge_km         distance to the gauge (far gauges say less about the site)
Sites without a gauge get blanks (the model handles blanks).

Source: USGS Water Services (waterservices.usgs.gov), daily values, parameter 00060 (discharge, cubic feet per second).
Usage (from the Downstream folder, after step 38):  python 42_streamflow.py     (about 20-40 min)
Writes data/rain_events/gauges.csv, data/rain_events/flow/ (one file per batch of gauges), data/rain_events/site_flow.csv
"""
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

EV = Path("data/rain_events")
FLOW = EV / "flow"
SITE_URL = "https://waterservices.usgs.gov/nwis/site/"
DV_URL = "https://waterservices.usgs.gov/nwis/dv/"
STATES = ["al", "ak", "az", "ar", "ca", "co", "ct", "de", "dc", "fl", "ga", "hi", "id", "il", "in", "ia", "ks", "ky", "la",
          "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or",
          "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv", "wi", "wy", "pr"]
START, END = "2020-09-01", pd.Timestamp.today().strftime("%Y-%m-%d")


def get(url, params, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=300)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return ""
        except requests.RequestException:
            pass
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"USGS request failed: {params}")


def rdb(text):
    lines = [l for l in text.splitlines() if l and not l.startswith("#")]
    if len(lines) < 3:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO("\n".join([lines[0]] + lines[2:])), sep="\t", dtype=str)


def gauges():
    f = EV / "gauges.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"site_no": str, "huc_cd": str})
    out = []
    for s in STATES:
        d = rdb(get(SITE_URL, {"format": "rdb", "stateCd": s, "parameterCd": "00060", "hasDataTypeCd": "dv",
                               "startDT": START, "siteOutput": "expanded", "siteStatus": "all"}))
        if len(d):
            out.append(d[["site_no", "dec_lat_va", "dec_long_va", "huc_cd"]])
        print(f"   gauges {s}: {len(d)}", flush=True)
    g = pd.concat(out).drop_duplicates("site_no")
    g["lat"], g["lon"] = g.dec_lat_va.astype(float), g.dec_long_va.astype(float)
    g["huc8"] = g.huc_cd.str[:8]
    g = g[["site_no", "lat", "lon", "huc8"]]
    g.to_csv(f, index=False)
    return g


def match(sites, g):
    """Nearest gauge in the same HUC8 within 25 km."""
    rows = []
    gb = {h: x for h, x in g.groupby("huc8")}
    for h, s in sites.groupby("huc8"):
        x = gb.get(h)
        if x is None:
            continue
        dy = (s.lat.to_numpy()[:, None] - x.lat.to_numpy()[None, :]) * 111
        dx = (s.lon.to_numpy()[:, None] - x.lon.to_numpy()[None, :]) * 111 * np.cos(np.radians(s.lat.to_numpy()))[:, None]
        d = np.hypot(dx, dy)
        j = d.argmin(1)
        km = d[np.arange(len(s)), j]
        rows.append(pd.DataFrame({"site": s.site.to_numpy(), "gauge": x.site_no.to_numpy()[j], "gauge_km": km}))
    m = pd.concat(rows)
    return m[m.gauge_km <= 25]


def download(gs):
    FLOW.mkdir(parents=True, exist_ok=True)
    gs = sorted(gs)
    for i in range(0, len(gs), 50):
        f = FLOW / f"batch_{i // 50:04d}.csv"
        if f.exists():
            continue
        txt = get(DV_URL, {"format": "rdb", "sites": ",".join(gs[i:i + 50]), "parameterCd": "00060", "statCd": "00003",
                           "startDT": START, "endDT": END, "siteStatus": "all"})
        # an rdb with several sites repeats the header per site; keep date + mean flow columns of each block
        parts, block = [], []
        for line in txt.splitlines() + ["#"]:
            if line.startswith("#"):
                if block:
                    d = rdb("\n".join(block))
                    vc = [c for c in d.columns if c.endswith("_00060_00003")]
                    if len(d) and vc:
                        parts.append(pd.DataFrame({"gauge": d.site_no, "date": d.datetime,
                                                   "q": pd.to_numeric(d[vc[0]], errors="coerce")}))
                    block = []
                continue
            block.append(line)
        (pd.concat(parts) if parts else pd.DataFrame(columns=["gauge", "date", "q"])).to_csv(f, index=False)
        print(f"   flow batch {i // 50 + 1}/{(len(gs) + 49) // 50}", flush=True)


def main():
    t = pd.read_parquet(EV / "us_table_v2.parquet", columns=["site", "date", "lat", "lon", "huc8"])
    g = gauges()
    sites = t.drop_duplicates("site")[["site", "lat", "lon", "huc8"]].copy()
    sites["huc8"] = sites.huc8.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)   # "3090205.0" -> "03090205"
    g["huc8"] = g.huc8.astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
    m = match(sites, g)
    print(f"{len(m):,} of {len(sites):,} sites have a gauge in the same watershed within 25 km", flush=True)
    download(m.gauge.unique())
    q = pd.concat([pd.read_csv(f, dtype={"gauge": str}) for f in FLOW.glob("batch_*.csv")])
    q["date"] = pd.to_datetime(q.date)
    q = q.dropna().sort_values(["gauge", "date"])
    med = q[q.date < "2024-01-01"].groupby("gauge").q.median().clip(lower=0.01)
    q["usual"] = q.gauge.map(med)
    q = q.dropna(subset=["usual"])
    g3 = q.groupby("gauge")
    q["flow_ratio"] = q.q / q.usual
    q["flow_max3_ratio"] = g3.q.transform(lambda x: x.rolling(3, min_periods=1).max()) / q.usual
    q["flow_rise"] = (q.q + 0.01) / (g3.q.shift(3) + 0.01)
    s = t.merge(m, on="site").merge(q[["gauge", "date", "flow_ratio", "flow_max3_ratio", "flow_rise"]], on=["gauge", "date"])
    s = s[["site", "date", "gauge_km", "flow_ratio", "flow_max3_ratio", "flow_rise"]].drop_duplicates(["site", "date"])
    s.to_csv(EV / "site_flow.csv", index=False)
    print(f"flow for {len(s):,} site-days ({s.site.nunique():,} sites)")


if __name__ == "__main__":
    main()
