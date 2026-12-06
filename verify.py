"""Check leakage, saved evidence, peak timing and the Streamlit workflow."""
import json
import tempfile
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits
from src.backtest import fit, NAMES
from src.data import START, load, day_inputs
from src.explain import explain
from src.models import BASE
from src.planning import prepare_windows
from src.station_status import queues


def verify():
    root=Path("runs/rap-demo")
    report=json.loads((root/"comparison.json").read_text())
    notes=json.loads((root/"explanations.json").read_text(encoding="utf-8"))
    counts,calendar=load("data/hour.csv")
    assert len(counts)==17544 and counts.isna().sum()==165
    table=pd.read_csv(root/"forecasts.csv")
    assert not table.duplicated(["date","hour","model"]).any()
    assert all(table.groupby("model").actual.count()==670)
    assert all(table.groupby("model").forecast.count()==672)
    raw=pd.read_csv("data/hour.csv")
    with tempfile.TemporaryDirectory() as tmp:
        for day in map(pd.Timestamp,["2012-12-05","2012-12-25","2012-12-31"]):
            changed=raw.copy()
            future=pd.to_datetime(changed.dteday)>=day
            changed.loc[future,["casual","registered"]]=999
            changed.loc[future,"cnt"]=1998
            changed.loc[future,["temp","atemp","hum","windspeed","weathersit"]]=0
            file=Path(tmp)/"changed.csv"
            changed.to_csv(file,index=False)
            altered,dates=load(file)
            original=day_inputs(day,counts,calendar)
            current=day_inputs(day,altered,dates)
            pd.testing.assert_frame_equal(original,current)
            prior=[day-pd.Timedelta(weeks=n) for n in range(1,9)]
            donors=[day_inputs(d,altered,dates) for d in prior if not dates.loc[str(d.date())]]
            for name in NAMES:
                model,support=fit(name,START,altered,dates,report["config"])
                issued=model.predict(current)
                record=explain(model,current,donors,support)
                saved=notes[f"{name}/{day.date()}"]
                assert record==saved
                p=table[(table.model==name)&(table.date==str(day.date()))]
                np.testing.assert_allclose(issued,p.forecast)
                assert [i["hour"] for i in record["peaks"]]==list(np.argsort(-issued,kind="stable")[:3])
                if name==BASE and day.day==31:
                    assert pd.isna(current.loc[day+pd.Timedelta(hours=4),"lag168"])
                    assert issued[4]==current.weekly_median.iloc[4]
    windows=prepare_windows(date(2012,12,5),[{"hour":0},{"hour":8},{"hour":9}],60)
    assert len(windows)==2 and windows[0][0].day==4 and windows[1][0].hour==7
    station=dict(is_installed=True,is_renting=True,is_returning=True,num_bikes_available=0,
                 num_docks_available=7,last_reported=1000)
    fixture=(1000,[("Empty",station),("Full",dict(station,num_bikes_available=7,num_docks_available=0)),
                   ("Closed",dict(station,is_renting=False)),("Stale",dict(station,last_reported=100))])
    bikes,docks=queues(fixture,2,1000)
    assert [r["Station"] for r in bikes]==["Empty"] and [r["Station"] for r in docks]==["Full"]
    assert queues(fixture,2,1400)==([],[])
    app=AppTest.from_file("app.py").run(timeout=40)
    assert not app.exception and not app.error
    initial=app.metric[0].value
    app.selectbox[0].select(BASE).run()
    assert not app.exception and app.metric[0].value!=initial
    app.date_input[0].set_value(date(2012,12,25)).run()
    assert app.warning and not app.exception
    app.selectbox[1].select(90).run()
    assert not app.exception
    print("Verified cutoff perturbations, saved explanations, peaks, missing-hour fallback, crew windows and UI switches.")


if __name__=="__main__":
    with threadpool_limits(limits=2):
        verify()
