import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from src.models import BASE
from src.planning import prepare_windows

st.set_page_config(page_title="Bike Share · Shift Planner", layout="wide")
ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--run", type=Path, default=ROOT/"runs/rap-demo")
args, _ = parser.parse_known_args()


@st.cache_data
def read_bundle(path, manifest_bytes):
    manifest = json.loads(manifest_bytes)
    for name in ("forecasts.csv","explanations.json","comparison.json"):
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Bundle checksum mismatch for {name}")
    return (pd.read_csv(path/"forecasts.csv"),json.loads((path/"explanations.json").read_text(encoding="utf-8")),
            json.loads((path/"comparison.json").read_text(encoding="utf-8")))


def hour_label(h):
    return f"{int(h):02}:00"


def effect(value):
    if abs(value)<0.5:
        return "about the same number of rentals"
    return f"about {abs(value):,.0f} {'more' if value>0 else 'fewer'} rentals"


try:
    forecasts, notes, report = read_bundle(args.run,(args.run/"manifest.json").read_bytes())
except (OSError, ValueError, KeyError) as error:
    st.error(f"Open a verified replay bundle. {error}")
    st.code("python -m src.backtest evaluate --selection runs/validation/selection.json --out runs/new-demo")
    st.stop()

st.title("Bike Share Shift Planner")
replay, comparison, live = st.tabs(["Forecast replay","Model comparison","Live stations"])
with replay:
    controls = st.columns([2,2,1])
    day = controls[0].date_input("Forecast date", value=date(2012,12,5), min_value=date(2012,12,4), max_value=date(2012,12,31))
    model = controls[1].selectbox("Forecast model",list(dict.fromkeys([report["selected"],BASE])))
    lead = controls[2].selectbox("Crew lead time", [30,60,90],index=1,format_func=lambda n:f"{n} minutes")
    note = notes[f"{model}/{day}"]
    series = forecasts[(forecasts.model==model)&(forecasts.date==str(day))].copy()
    metrics = next(m for m in report["holdout"] if m["model"]==model)
    st.caption("Issued at midnight in Washington, DC · Historical outcomes are shown for evaluation.")
    kpi = st.columns(4)
    kpi[0].metric("Expected rentals",f'{note["total"]:,.0f}')
    kpi[1].metric("Busiest hour",hour_label(note["peaks"][0]["hour"]))
    kpi[2].metric("Test MAE",f'{metrics["MAE"]:.1f}')
    kpi[3].metric("Test RMSE",f'{metrics["RMSE"]:.1f}')
    series["segment"] = series.actual.isna().cumsum()
    lines = series.melt(id_vars=["hour","segment"],value_vars=["forecast","actual"],var_name="Series",value_name="Rentals")
    lines.loc[lines.Series=="forecast","segment"]=0
    lines["Series"]=lines["Series"].map({"forecast":"Forecast","actual":"Recorded"})
    chart = alt.Chart(lines.dropna()).mark_line(strokeWidth=3,point=True).encode(
        x=alt.X("hour:Q",title="Hour of day",scale=alt.Scale(domain=[0,23]),axis=alt.Axis(values=list(range(24)))),
        y=alt.Y("Rentals:Q",title="Citywide rentals"),detail="segment:N",
        color=alt.Color("Series:N",scale=alt.Scale(domain=["Forecast","Recorded"],range=["#08736e","#a9602d"])),
        tooltip=["hour","Series",alt.Tooltip("Rentals:Q",format=".0f")]).properties(height=230)
    st.altair_chart(chart,width="stretch")
    left,right=st.columns([1,2])
    with left:
        st.subheader("Peak hours")
        st.table(pd.DataFrame([{"Hour":hour_label(p["hour"]),"Rentals":round(p["forecast"])} for p in note["peaks"]]).set_index("Hour"))
        st.subheader("Crew preparation")
        for start,end in prepare_windows(day,note["peaks"],lead):
            msg=f"Prepare by **{start:%H:%M}** for coverage through {end:%H:%M}."
            if start.date()<day:
                msg+=" Full lead time would require starting the previous evening."
            st.markdown(msg)
    with right:
        st.subheader("Why this forecast?")
        n=len(note["donors"])
        st.write(f'The model expects {note["total"]:,.0f} rentals, {effect(note["total"]-note["usual"])} than its usual forecast of {note["usual"]:,.0f}, based on {n} earlier non-holiday {day:%A}s.')
        if abs(note["holiday"])>=0.5:
            st.write(f'The holiday accounts for {effect(note["holiday"])}. Recent rental patterns account for {effect(note["history"])}.')
        elif model==BASE:
            st.write("This model copies last week’s hourly counts. It has no holiday adjustment.")
        else:
            st.write(f'Recent rental patterns account for {effect(note["history"])}.')
        for warning in note["warnings"]:
            st.warning(warning+" Check station inventory before dispatch.")
        for peak in note["peaks"]:
            detail=peak["source"] or f'Recent rental patterns account for {effect(peak["history"])}.'
            if abs(peak["holiday"])>=0.5:
                detail+=f' The holiday accounts for {effect(peak["holiday"])}.'
            st.markdown(f'**{hour_label(peak["hour"])} · {peak["forecast"]:.0f} expected.** The usual forecast here is {peak["usual"]:.0f}, ranked {peak["usual_rank"]} of 24 hours. {detail}')
        with st.expander("Check the explanation"):
            check=note["check"]
            st.write(check["change"])
            st.write(f'Issued forecast **{check["before"]:,.0f}** → model rerun **{check["after"]:,.0f}** daily rentals.')
            st.caption("Both values come from the same fitted model. The single change here can differ from the holiday effect averaged across both histories.")
            st.caption("Comparison dates · "+", ".join(note["donors"]))
with comparison:
    st.subheader("December holdout")
    st.caption("December 4–31, 2012 · 672 forecast hours per model · 670 observed hours")
    st.dataframe(pd.DataFrame(report["holdout"]).round(2),hide_index=True,width="stretch")
    best=report["selected"]
    st.write(f"{best} had the lowest development MAE. The weekly baseline is easiest to explain, while boosting can respond to both the calendar and changes in recent rentals.")
    st.caption(f'CPU rebuild {report["rebuild_seconds"]:.1f} seconds · {report["cpu"]}. Model seconds include fitting and direct forecasts.')
    st.subheader("Tuning before December")
    st.dataframe(pd.DataFrame(report["tuning"]).drop(columns=["folds"]).round(2),hide_index=True,width="stretch")
    st.caption("Extended history adds the same hour two days and two weeks ago, and a four-week weekly median. MAE and RMSE are measured in rentals per hour.")
with live:
    from datetime import datetime, timezone
    from src.station_status import inventory, queues
    st.subheader("Current station availability")
    st.caption("Capital Bikeshare · Current readings for pickup and return checks. The forecast replay uses historical data.")
    threshold=st.number_input("Warn at or below this count",min_value=0,max_value=10,value=2)
    @st.cache_data(ttl=60,show_spinner=False)
    def live_inventory():
        return inventory()
    if st.button("Check current stations"):
        try:
            st.session_state["stations"]=live_inventory()
        except (OSError,KeyError,ValueError) as error:
            st.warning(f"Could not refresh station inventory. {error}")
    if "stations" in st.session_state:
        snapshot=st.session_state["stations"]
        captured=datetime.fromtimestamp(snapshot[0],timezone.utc)
        st.caption(f"Feed updated {captured:%Y-%m-%d %H:%M UTC}. Readings older than five minutes are excluded.")
        for col,title,rows in zip(st.columns(2),["Bike shortages","Dock shortages"],queues(snapshot,threshold)):
            col.markdown(f"**{title} · {len(rows)} stations**")
            if rows:
                col.dataframe(rows,hide_index=True)
