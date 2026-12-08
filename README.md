# Bike Share Shift Planner

[Open the live planner](https://rap-bike-share-shift-planner.streamlit.app/)

At midnight, this app forecasts hourly bike rentals across Washington, D.C. for the next 24 hours. A shift supervisor can see the three busiest hours, why the model expects them, and when to start preparing. For example, an 8 a.m. peak with one hour of crew lead time means preparation starts at 7 a.m.

**[Bike Share Shift Planner Demonstration](demo/walkthrough.mp4)** (3:34) · [How the app explains its forecasts](explanation-method.md)

## Run locally

Use Python 3.11. From this directory on Windows, run the following commands. On macOS or Linux, use `.venv/bin/python` in place of `.venv\Scripts\python`.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

After installation, the forecast replay works offline using the included results.

## Try the planner

1. Open **Forecast replay**, choose **December 5, 2012**, and select **Gradient boosting**. The green line shows the midnight forecast. The brown line shows recorded rentals.
2. Change **Crew lead time** to see when preparation should begin. Switch to **Last week** to see the historical count behind each predicted peak.
3. Select **December 25** and switch back to boosting. Open **Check the explanation** to see how the forecast changes when the model treats Christmas as an ordinary working day.
4. Open **Model comparison** for accuracy, runtime, and tuning results. Open **Live stations** for current bike and dock availability. This optional view needs an internet connection.

## Reproduce and verify

```powershell
.venv\Scripts\python -m src.backtest tune --out runs/my-validation
.venv\Scripts\python -m src.backtest evaluate --selection runs/my-validation/selection.json --out runs/my-demo
.venv\Scripts\python -m streamlit run app.py -- --run runs/my-demo
.venv\Scripts\python verify.py
```

Choose fresh output directories for a subsequent build. The verifier checks the shipped bundle, future-data perturbations, model-specific explanations, a missing weekly observation, merged lead-time windows and Streamlit interactions. The app verifies saved file hashes on load.

## Forecast protocol

Each day at midnight the model issues the full 24 local clock-hour forecasts. Inputs include calendar facts and completed rentals from strictly before issuance. Even the latest 24-hour lag, used for today's 23:00 forecast, comes from yesterday at 23:00. The dataset's weather columns describe realized conditions. They are excluded, along with target-hour casual and registered counts, which add up to the target. Calendar holidays are treated as known in advance. A citywide count supports preparation timing. Exact truck loads or station assignments require more data.

We compared last week's value, an ordinary least squares seasonal autoregression with lags of 24, 48, 168 and 336 hours, and histogram gradient boosting. Two chronological 14-day folds began November 6 and November 20. Parameters stayed frozen within a fold while newly observed rental histories became available each day. Boosting used 160 iterations. We compared 180 versus 365 training days, tree depth 3 versus 6, and a basic versus extended history bundle. All eight settings and their scores are in the app.

With a 365-day window and depth 3, extended history reduced validation MAE from **66.16 to 50.03**. Raising depth to 6 with the same window and history gave **51.60**. Shortening the window to 180 days at depth 3 gave **51.59**, with marginally lower validation RMSE. We selected 365 days, depth 3 and extended history before December evaluation. Boosting costs a few more CPU seconds than the transparent weekly lookup while producing lower error. Its model-rerun explanations make that additional complexity inspectable.

## How accurate was the forecast?

MAE is the average size of an hourly forecast error, measured in rentals. RMSE gives more weight to large misses. Lower values are better for both.

| Model | Hourly MAE | Hourly RMSE | Actual busiest hour in forecast top three | Fit and direct forecast time |
|---|---:|---:|---:|---:|
| Last week | 62.87 | 110.18 | 23 of 26 days | 0.72 s |
| Seasonal autoregression | 58.01 | 94.36 | 24 of 26 days | 0.92 s |
| Gradient boosting | **53.62** | **86.24** | 23 of 26 days | 3.86 s |

The complete recorded holdout build took **25.84 seconds** with a two-thread numerical limit. The bundle records the processor and timings. Each model issued 672 predictions for December 4–31. The recorded totals are missing on December 24 at 04:00 and December 25 at 03:00, leaving 670 observed hours for MAE and RMSE and 26 complete days for peak timing. The chart preserves both gaps.

Boosting improved MAE by about 15% on the holdout. The linear model caught the busiest hour on one more complete day. On Christmas, boosting predicted 08:00 as the peak, while 14:00 had the highest observed count. Holiday support was limited and weather surprises were outside the available inputs. A crew should verify station inventory before dispatching on such a day.

## Project files

- `src/data.py` and `src/models.py` define the timestamp-aligned inputs and three model families.
- `src/backtest.py` runs chronological tuning and evaluation, then publishes a checksummed bundle.
- `src/explain.py` runs the comparison scenarios, checks hourly reconciliation and records model-specific reasons.
- `src/planning.py` converts the peak hours and crew lead time to work windows. `src/station_status.py` reads the independently timestamped live inventory.
- `app.py` renders the operator workflow. `verify.py` exercises the forecast and UI end to end.

## Data and attribution

Hadi Fanaee-T, *Bike Sharing*, UCI Machine Learning Repository (2013), DOI 10.24432/C5W894. The included `data/hour.csv` is the original hourly file from the archive, distributed under CC BY 4.0. [Dataset and download](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The optional current-inventory view uses Capital Bikeshare's public GBFS. Station conditions can change between a reading and a crew's arrival. [Capital Bikeshare system data](https://capitalbikeshare.com/system-data)
