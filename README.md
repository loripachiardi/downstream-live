# Downstream live test

Downstream predicts which US rivers, lakes and beaches are likely to fail the fecal-bacteria limit after rain. That includes places nobody has tested ("Invisible Hotspots").
This repository is the **public, timestamped live test** of the frozen model:

- `PROTOCOL_live_test.md`: the rules and targets, committed before the first forecast.
- `frozen/`: the frozen model. `frozen/MANIFEST.json` lists the SHA-256 fingerprint of every file.
- `live/predictions/YYYY-MM-DD.csv.gz`: one forecast per day for about 44,000 sites, committed the same day by the GitHub Action in `.github/workflows/`.
- `52_score_live.py`: run on the three dates fixed in the protocol to compare the forecasts with the lab results published later.

The commit history is the proof that each forecast came before its lab results.

Data: Water Quality Portal (USGS/EPA), NOAA MRMS radar rain (AWS Open Data), USGS NWIS river flow, ESA WorldCover, Meta HRSL population.
MIT license.
