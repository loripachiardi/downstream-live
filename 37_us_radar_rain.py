"""
Downstream - Step 37: daily radar rain at EVERY US water-quality site, for every day since Oct 2020.

Step 31 looked rain up only for the days it needed. With the whole US (tens of thousands of sites,
six years of samples) it is faster to read each day's radar map ONCE and record the rain at every site.

Source: NOAA MRMS "MultiSensor QPE 24H Pass2" (radar + rain gauges, 24 h ending 12:00 UTC), free on
AWS (noaa-mrms-pds). Four map areas: CONUS (lower 48), CARIB (Puerto Rico, US Virgin Islands),
HAWAII, ALASKA. Each file is downloaded, read, and deleted; only the per-site numbers are kept.

Input : data/rain_events/stations_<state>.csv   (from step 29)
Output: data/rain_events/site_rain_matrix.npz   r[day, site] = rain at the site's 1 km cell (mm)
                                                r5[day, site] = wettest cell within 5 km (mm)
        Safe to stop and run again: finished days are kept (saved every 250 days).

Usage (from the Downstream folder):
  python 37_us_radar_rain.py                 # all days from 15 Oct 2020 to 3 days ago
  python 37_us_radar_rain.py --workers 4     # read 4 days at a time (default 4)
  python 37_us_radar_rain.py --end 2024-12-31
About 2,250 days x ~4 MB = ~9 GB downloaded in total (nothing big is kept). Roughly 1-2 hours.
"""
import argparse
import datetime as dt
import gzip
import os
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

EV = Path("data/rain_events")
OUT = EV / "site_rain_matrix.npz"
MRMS = ("https://noaa-mrms-pds.s3.amazonaws.com/{dom}/MultiSensor_QPE_24H_Pass2_00.00/{d}/"
        "MRMS_MultiSensor_QPE_24H_Pass2_00.00_{d}-120000.grib2.gz")
START = dt.date(2020, 10, 15)
DOMAIN_OF_STATE = {"72": "CARIB", "78": "CARIB", "15": "HAWAII", "02": "ALASKA"}  # everything else: CONUS


def load_stations():
    rows = []
    for f in sorted(EV.glob("stations_*.csv")):
        st = f.stem.split("_")[1]
        d = pd.read_csv(f, low_memory=False)
        d["state"] = st
        rows.append(d)
    s = pd.concat(rows, ignore_index=True)
    s = s.rename(columns={"MonitoringLocationIdentifier": "site", "LatitudeMeasure": "lat", "LongitudeMeasure": "lon"})
    s = s.dropna(subset=["lat", "lon"]).drop_duplicates("site").reset_index(drop=True)
    s = s[(s.lat.abs() <= 90) & (s.lon.abs() <= 180) & (s.lat != 0)]
    s["domain"] = s.state.map(DOMAIN_OF_STATE).fillna("CONUS")
    return s[["site", "state", "lat", "lon", "domain"]].reset_index(drop=True)


def read_day(args):
    """Worker: one day, every map area. Returns (day, r, r5) arrays over all sites (NaN where no data)."""
    import eccodes
    day, lat, lon, dom = args
    n = len(lat)
    r, r5 = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    ds = day.strftime("%Y%m%d")
    for area in np.unique(dom):
        idx = np.flatnonzero(dom == area)
        fd, tmp = tempfile.mkstemp(suffix=".gz")
        os.close(fd)
        try:
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(MRMS.format(dom=area, d=ds), tmp)
                    break
                except Exception:
                    if attempt == 2:
                        raise
            with gzip.open(tmp, "rb") as fh:
                msg = eccodes.codes_new_from_message(fh.read())
        except Exception:  # a day missing from the archive: those sites stay NaN
            os.remove(tmp)
            continue
        os.remove(tmp)
        g = lambda k: eccodes.codes_get(msg, k)
        nx, ny = g("Ni"), g("Nj")
        la0, lo0 = g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees")
        dla, dlo = g("jDirectionIncrementInDegrees"), g("iDirectionIncrementInDegrees")
        v = eccodes.codes_get_values(msg).reshape(ny, nx).astype(np.float32)
        eccodes.codes_release(msg)
        v[v < 0] = np.nan
        lo = np.where(lon[idx] < 0, lon[idx] + 360, lon[idx])            # the maps use 0-360 longitudes
        row = np.round((la0 - lat[idx]) / dla).astype(int)
        col = np.round((lo - lo0) / dlo).astype(int)
        inside = (row >= 0) & (row < ny) & (col >= 0) & (col < nx)
        row, col, idx = row[inside], col[inside], idx[inside]
        r[idx] = v[row, col]
        k = max(1, int(round(5 / (111 * dla))))                          # 5 km in grid cells
        off = np.arange(-k, k + 1)
        rr = np.clip(row[:, None, None] + off[None, :, None], 0, ny - 1)
        cc = np.clip(col[:, None, None] + off[None, None, :], 0, nx - 1)
        with np.errstate(all="ignore"):
            win = v[rr, cc].reshape(len(idx), -1)
            r5[idx] = np.where(np.isnan(win).all(1), np.nan, np.nanmax(np.nan_to_num(win, nan=-1), 1))
    return day, r, r5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--end", type=str, default=None, help="last day, YYYY-MM-DD (default: 3 days ago)")
    a = ap.parse_args()
    st = load_stations()
    end = dt.date.fromisoformat(a.end) if a.end else dt.date.today() - dt.timedelta(days=3)
    days = [START + dt.timedelta(i) for i in range((end - START).days + 1)]
    R = np.full((len(days), len(st)), np.nan, np.float16)
    R5 = np.full((len(days), len(st)), np.nan, np.float16)
    done = np.zeros(len(days), bool)
    if OUT.exists():  # resume: copy over what an earlier run already read (sites matched by id)
        old = np.load(OUT, allow_pickle=True)
        oi = pd.Index(old["sites"]).get_indexer(st.site)
        od = {d: i for i, d in enumerate(pd.to_datetime(old["days"]).date)}
        ok = oi >= 0
        for j, d in enumerate(days):
            i = od.get(d)
            if i is not None and old["done"][i]:
                R[j, ok], R5[j, ok] = old["r"][i, oi[ok]], old["r5"][i, oi[ok]]
                done[j] = ok.all()  # a site added since then means re-reading that day
    print(f"{len(st):,} sites, {len(days):,} days, {done.sum():,} already done", flush=True)
    lat, lon, dom = st.lat.to_numpy(float), st.lon.to_numpy(float), st.domain.to_numpy()
    todo = [d for d, k in zip(days, done) if not k]
    pos = {d: i for i, d in enumerate(days)}

    def save():
        np.savez(OUT, r=R, r5=R5, days=np.array([d.isoformat() for d in days]), sites=st.site.to_numpy(),
                 state=st.state.to_numpy(), lat=lat, lon=lon, done=done)

    with ProcessPoolExecutor(a.workers) as ex:
        for n, (d, r, r5) in enumerate(ex.map(read_day, ((d, lat, lon, dom) for d in todo)), 1):
            j = pos[d]
            R[j], R5[j], done[j] = r, r5, True
            if n % 250 == 0:
                save()
                print(f"   {n}/{len(todo)} days read (up to {d})", flush=True)
    save()
    cover = np.isfinite(R.astype(np.float32)).mean()
    print(f"done: {OUT}  ({cover:.0%} of site-days have radar rain)")


if __name__ == "__main__":
    main()
