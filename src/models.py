import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from .data import BASIC, EXTENDED, AR

BASE = "Last week"
AR_NAME = "Seasonal autoregression"
BOOST = "Gradient boosting"


class Forecaster:
    def __init__(self, name, frame, target, config):
        self.name = name
        self.hour_medians = target.groupby(target.index.hour).median()
        if name == BASE:
            return
        if name == AR_NAME:
            self.columns = AR
            mask = target.notna() & frame[AR].notna().all(axis=1)
            self.model = LinearRegression()
        else:
            self.columns = EXTENDED if config["extended"] else BASIC
            mask = target.notna()
            self.model = HistGradientBoostingRegressor(max_depth=config["depth"], max_iter=160,
                                                       random_state=0, early_stopping=False)
        self.model.fit(frame.loc[mask, self.columns], target.loc[mask])

    def predict(self, frame):
        if self.name == BOOST:
            return self.model.predict(frame[self.columns]).clip(0)
        fallback = frame.lag168.fillna(frame.weekly_median).fillna(frame.hour.map(self.hour_medians))
        result = fallback.to_numpy(copy=True)
        if self.name == AR_NAME:
            valid = frame[AR].notna().all(axis=1)
            if valid.any():
                result[valid] = self.model.predict(frame.loc[valid, AR])
        return np.maximum(result, 0)
