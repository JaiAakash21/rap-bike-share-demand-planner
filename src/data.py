"""Build calendar features and timestamp-aligned, prior-day rental histories."""
from pathlib import Path
import pandas as pd

LAGS = [24, 48, 168, 336, 504, 672]
AR = [f"lag{n}" for n in LAGS[:4]]
BASIC = ["hour", "weekday", "month", "holiday", "lag24", "lag168"]
EXTENDED = BASIC + ["lag48", "lag336", "weekly_median"]
START = pd.Timestamp("2012-12-04")


def load(path):
    raw = pd.read_csv(Path(path))
    stamp = pd.to_datetime(raw.dteday) + pd.to_timedelta(raw.hr, unit="h")
    if not stamp.is_unique or not raw.cnt.eq(raw.casual + raw.registered).all():
        raise ValueError("Unexpected UCI timestamps or rental totals")
    counts = raw.set_index(stamp).cnt.sort_index().asfreq("h")
    calendar = raw.groupby("dteday").holiday.first()
    return counts, calendar


def inputs(times, counts, calendar):
    frame = pd.DataFrame(index=times)
    frame["hour"] = times.hour
    frame["weekday"] = times.dayofweek
    frame["month"] = times.month
    frame["holiday"] = calendar.loc[times.strftime("%Y-%m-%d")].to_numpy()
    for lag in LAGS:
        sources = times - pd.Timedelta(hours=lag)
        assert (sources < times.normalize()).all()
        frame[f"lag{lag}"] = counts.reindex(sources).to_numpy()
    frame["weekly_median"] = frame[[f"lag{n}" for n in LAGS[2:]]].median(axis=1)
    return frame


def day_inputs(day, counts, calendar):
    return inputs(pd.date_range(day, periods=24, freq="h"), counts.loc[counts.index < day], calendar)
