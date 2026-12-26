# Downstream live test: pre-registered protocol (from the freeze in December 2026 to March 31, 2027)

Written and committed **before** the test starts. The commit time of this file on GitHub is the proof.
Nothing below changes after the first forecast is committed. Any change would get a new dated file and would be reported as a change.

## 1. The frozen model
- Model fingerprint: **`eb81ea9a632defdf`**. SHA-256 of every model file is in `frozen/MANIFEST.json`, and `check_frozen.py` re-checks them before every forecast.
- Frozen on 2026-12-17 07:27 UTC. Trained on 1,253,622 fecal-bacteria results from 43,895 US sites, 2020-10-28 to 2026-12-08, all public data from the Water Quality Portal.
- There are two models. **with_history** scores sites that have past results. **untested** scores sites that have none (the "Invisible Hotspots" model). Each prediction is recalibrated per region with step 48's curves.
- Every site on the forecast list has at least one past result, so **with_history** makes the main forecast at all of them. To test **untested** as well, each daily file has a second column, `risk_as_untested`: the same site and day with the site's own past results hidden.
- Unsafe means a result above the US recreational limit: E. coli 235, enterococci 70, fecal coliform 400 per 100 mL.

## 2. What is forecast, and when
- **Start:** the first day after the freeze with a forecast committed to this repository. The test runs every day after that, to **2027-03-31**.
- **Daily forecast:** `51_predict_daily.py` scores every site in `site_reference.csv.gz` (about 44,000 sites) for that day.
- **Inputs:**
  - the NOAA MRMS 24-hour radar rain file ending 12:00 UTC that day, plus the 30 days before
  - past results already public in the Portal
  - the previous day's USGS river flow
  - land cover and population
- **Commit:** the forecast file `live/predictions/YYYY-MM-DD.csv.gz` is committed and pushed the same day, normally by 18:00 UTC (2 PM in Puerto Rico).
- **What counts:** a forecast counts only for samples collected **on that date**. A day with no committed forecast is a missed day. It is reported, never filled in afterwards. A forecast already committed is never replaced.

## 3. How it is scored (`52_score_live.py`)
Three scorings are fixed now, each over the forecasts made so far:

| Scoring | Run on | Samples scored | Used for |
|---|---|---|---|
| Interim 1 | 2027-01-25 | collected from the start to 2027-01-18 | Earth Prize, PEYA, NatGeo Slingshot entries |
| Interim 2 | 2027-03-15 | collected from the start to 2027-03-08 | spring entries |
| **Final** | **2027-06-01** | **collected from the start to 2027-03-31** | **Stockholm Junior Water Prize, Genius Olympiad, paper** |

- **Why the final waits until June:** labs take days to months to post results in the Portal, so the interim scorings will have fewer results than the final one.
- **How interims are labelled:** each is labelled *interim* and keeps its own file.
- **The model is never changed between scorings.** Nothing is dropped or re-run because of an interim result.
- **Matching:** each Portal result collected in the window is matched to the forecast for the same site, date and indicator. Results at sites not in the reference list are not scored.
- **Main measure:** AUROC (how well risk ranks unsafe above safe samples), with a 95% site-cluster bootstrap interval (1,000 draws).
- **Comparisons, always reported:**
  - the site-history rule (the site's past unsafe share)
  - the best fixed rain rule from step 39 (0.25 inch in the last 3 days)
  - calibration (ECE, 10 bins)
  - the top-10% hotspot hit rate per state and week
  - the untested model (`risk_as_untested`) on the same samples
  - each region, including Puerto Rico
  - the samples after heavy rain (1 inch or more in 3 days)

## 4. Targets, stated now
| # | Target | Why this level |
|---|---|---|
| L1 | AUROC, all matched results >= 0.85 | Held-out tests gave 0.91. Live inputs are staler (past results reach the Portal late), so a margin is left. |
| L2 | AUROC of the as-if-untested forecasts (`risk_as_untested`), all matched results >= 0.78 | Held-out untested sites gave 0.88 and untested 10 km areas 0.85. |
| L3 | Beats the site-history rule: 95% interval of the difference above 0 | The history rule is the strongest simple rule. |
| L4 | Beats the 0.25-inch rain rule by >= 0.10 AUROC | The rain rule is what many beach programs use. |
| L5 | Calibration ECE <= 0.05 | "70% risk" should mean about 70%. |

The targets are judged on the **final** scoring. Interim scorings report the same measures against the same targets, labelled interim. Every target is reported as met or not met, whatever the result. Fewer than 50 matched results in a group means "too few to score", not "met".

## 5. Known differences from the held-out tests (written in advance)
- Past results are only those already public on the forecast day. In training, every earlier result was known.
- River flow comes from the day before, not the sample day.
- Nearby-site results from the last 2 to 8 days are usually not public yet, so those features are mostly blank.
- Target L2 hides a site's own results, but the site is still one that somebody tests. It is not a test at places nobody has ever sampled, and must not be described as one.
- These make the live test harder than the held-out tests, which is why the targets sit below the held-out numbers.
- **Interim scorings will be small.** When the data were downloaded on 17 Dec 2026, the Portal held only about 10% of a normal month's results for November 2026 and about 25% for September. Interim 1 will therefore likely score a few thousand results at most, mostly from states that post quickly, and its interval will be wide. That is expected and is not a reason to change anything.
