import numpy as np
import pandas as pd
from .data import BASIC, EXTENDED
from .models import BASE, AR_NAME


def explain(model, current, donors, holiday_support):
    day = current.index[0]
    issued = model.predict(current)
    peaks = np.argsort(-issued, kind="stable")[:3]
    ordinary = current.assign(holiday=0)
    recent = model.predict(ordinary)
    reasons = []
    if current.holiday.iloc[0]:
        reasons.append(f"Holiday timing is less reliable. The fitting period contained {holiday_support} holiday dates.")
    if len(donors) < 4:
        reasons.append(f"Only {len(donors)} comparable weekdays were available.")
    histories = [column for column in current if column.startswith("lag")] + ["weekly_median"]
    references, scheduled = [], []
    for donor in donors:
        scenario = current.copy()
        scenario[histories] = donor[histories].to_numpy()
        references.append(model.predict(scenario.assign(holiday=0)))
        scheduled.append(model.predict(scenario))
    if not references:
        raise ValueError("The published replay requires comparable days")
    usual = np.mean(references, axis=0)
    holiday_only = np.mean(scheduled, axis=0)
    holiday_effect = ((holiday_only - usual) + (issued - recent)) / 2
    history_effect = ((recent - usual) + (issued - holiday_only)) / 2
    np.testing.assert_allclose(usual + holiday_effect + history_effect, issued, atol=1e-8)
    entries = []
    for idx in peaks:
        hour = int(idx)
        row = current.iloc[hour]
        if model.name == BASE:
            if pd.notna(row.lag168):
                src = (day - pd.Timedelta(days=7)).strftime("%b %d")
                source = f"Copied {row.lag168:.0f} rentals at this hour on {src}."
            elif pd.notna(row.weekly_median):
                source = "Last week's count was missing. Used the median of available matching hours in the prior four weeks."
            else:
                source = "Recent matching hours were missing. Used the historical median for this hour."
            if pd.isna(row.lag168):
                reasons.append("A peak relies on a fallback because last week's count is missing.")
        else:
            source = ""
            if row[model.columns].isna().any():
                reasons.append("A peak has incomplete rental history. Check inventory before dispatch.")
        entries.append(dict(hour=hour, forecast=float(issued[hour]), usual=float(usual[hour]),
                            holiday=float(holiday_effect[hour]), history=float(history_effect[hour]),
                            usual_rank=int((usual > usual[hour]).sum()+1), source=source))
    holiday_check = bool(current.holiday.iloc[0] and model.name not in (BASE, AR_NAME))
    return dict(total=float(issued.sum()), usual=float(usual.sum()), holiday=float(holiday_effect.sum()),
                history=float(history_effect.sum()), peaks=entries, warnings=list(dict.fromkeys(reasons)),
                donors=[str(d.index[0].date()) for d in donors],
                check=dict(change="Treat the date as an ordinary working day" if holiday_check else "Use the earlier comparable days’ rental histories",
                           before=float(issued.sum()), after=float(recent.sum() if holiday_check else holiday_only.sum())))
