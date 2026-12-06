"""Reproduce validation, freeze selection, and publish the December replay."""
import argparse
import hashlib
import itertools
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .data import START, load, inputs, day_inputs
from .models import BASE, AR_NAME, BOOST, Forecaster
from .explain import explain

NAMES = (BASE, AR_NAME, BOOST)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y, predicted):
    diff = (y - predicted).dropna().to_numpy()
    return dict(MAE=float(np.abs(diff).mean()), RMSE=float(np.sqrt(np.mean(diff**2))), observed=len(diff))


def fit(name, cutoff, history, calendar, config):
    y = history.loc[history.index < cutoff]
    if name == BOOST:
        y = y.loc[cutoff-pd.Timedelta(days=config["days"]):]
    x = inputs(y.index, history.loc[history.index < cutoff], calendar)
    return Forecaster(name, x, y, config), int(x.groupby(x.index.date).holiday.first().sum())


def tune(counts, calendar):
    configs = [dict(days=d, depth=k, extended=e) for d,k,e in itertools.product([180,365],[3,6],[False,True])]
    rows = []
    for name, cfg in [(BASE, {}), (AR_NAME, {})] + [(BOOST, c) for c in configs]:
        tic = time.perf_counter()
        parts, folds = [], []
        for cutoff in [START-pd.Timedelta(days=28), START-pd.Timedelta(days=14)]:
            model, _ = fit(name, cutoff, counts, calendar, cfg)
            predictions = []
            for day in pd.date_range(cutoff, periods=14):
                x = day_inputs(day, counts, calendar)
                predictions.append(pd.Series(model.predict(x), index=x.index))
            p = pd.concat(predictions)
            folds.append(scores(counts.reindex(p.index), p)["MAE"])
            parts.append(p)
        p = pd.concat(parts)
        rows.append(dict(model=name, **cfg, **scores(counts.reindex(p.index), p), folds=folds,
                         seconds=time.perf_counter()-tic))
    winner = min(rows, key=lambda row:(row["MAE"], row["RMSE"]))
    best_boost = min((r for r in rows if r["model"] == BOOST), key=lambda r:r["MAE"])
    return dict(selected=winner["model"], config={key:best_boost[key] for key in configs[0]}, tuning=rows)


def evaluate(counts, calendar, selection, path, started):
    rows, explanations, metrics = [], {}, []
    for name in NAMES:
        tic = time.perf_counter()
        model, support = fit(name, START, counts, calendar, selection["config"])
        elapsed = time.perf_counter()-tic
        forecasts, hits, distance, shortfall = [], [], [], []
        for day in pd.date_range(START, periods=28):
            tic = time.perf_counter()
            current = day_inputs(day, counts, calendar)
            forecast = model.predict(current)
            elapsed += time.perf_counter()-tic
            prior = [day-pd.Timedelta(weeks=w) for w in range(1,9)]
            donors = [day_inputs(d, counts, calendar) for d in prior if not calendar.loc[str(d.date())]]
            record = explain(model, current, donors, support)
            explanations[f"{name}/{day.date()}"] = record
            actual = counts.reindex(current.index)
            daily = pd.DataFrame(dict(model=name, date=str(day.date()), hour=current.hour,
                                      forecast=forecast, actual=actual))
            forecasts.append(daily)
            if actual.notna().all():
                peak = int(np.argmax(actual.to_numpy()))
                error = min(abs(peak-item["hour"]) for item in record["peaks"])
                hits.append(error==0)
                distance.append(error)
                shortfall.append(max(0,actual.iloc[peak]-forecast[peak]))
        table = pd.concat(forecasts)
        assert len(table)==672 and table.actual.count()==670 and table.forecast.notna().all()
        metrics.append(dict(model=name, **scores(table.actual, table.forecast), seconds=elapsed,
                            peak_hits=int(sum(hits)), complete_days=len(hits),
                            nearest_peak_hours=float(np.mean(distance)), peak_shortfall=float(np.mean(shortfall))))
        rows.append(table)
    pd.concat(rows).to_csv(path/"forecasts.csv",index=False)
    dump(path/"explanations.json",explanations)
    report = dict(**selection, holdout=metrics, cpu=platform.processor() or platform.machine(),
                  missing_hours=int(counts.isna().sum()),cpu_threads=2)
    report["rebuild_seconds"]=time.perf_counter()-started
    dump(path/"comparison.json",report)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["tune","evaluate"])
    parser.add_argument("--data",type=Path,default=Path("data/hour.csv"))
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        parser.error("Choose a new output directory.")
    started=time.perf_counter()
    counts, calendar=load(args.data)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp, threadpool_limits(limits=2):
        stage=Path(tmp)/"bundle"
        stage.mkdir()
        if args.stage=="tune":
            dump(stage/"selection.json",tune(counts.loc[counts.index<START],calendar))
        else:
            if not args.selection:
                parser.error("evaluate needs --selection")
            evaluate(counts,calendar,json.loads(args.selection.read_text(encoding="utf-8")),stage,started)
            dump(stage/"manifest.json",dict(schema=1,data_sha256=digest(args.data),
                 files={f.name:digest(f) for f in stage.iterdir()},elapsed_seconds=time.perf_counter()-started))
            if time.perf_counter()-started >= 600:
                raise RuntimeError("CPU time exceeded ten minutes")
        os.rename(stage,args.out)


if __name__=="__main__":
    main()
