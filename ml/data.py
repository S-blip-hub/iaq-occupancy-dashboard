"""Sensor table, features, label and time split shared by the models."""
import numpy as np, pandas as pd
from occupancy_ml import load


NAMES = ["co2", "co2_gap", "dco2_1", "dco2_2", "dco2_4", "dco2_8", "co2_roll2h", "co2_vs_day_min", "temp", "dtemp_4",
         "temp_gap", "rh", "ah", "drh_4", "hs", "hc", "wknd"]


def features(d):
    F = pd.DataFrame(index=d.index); c = d.in_co2.interpolate(limit=2)
    F["co2"] = c; F["co2_gap"] = c - d.out_co2
    for k in (1, 2, 4, 8): F[f"dco2_{k}"] = c - c.shift(k)
    F["co2_roll2h"] = c.rolling(8).mean(); F["co2_vs_day_min"] = c - c.rolling(96, min_periods=48).min()
    F["temp"] = d.in_temp; F["dtemp_4"] = d.in_temp - d.in_temp.shift(4); F["temp_gap"] = d.in_temp - d.out_temp
    F["rh"] = d.in_rh; F["ah"] = d.in_ah; F["drh_4"] = d.in_rh - d.in_rh.shift(4)
    h = d.index.hour + d.index.minute / 60
    F["hs"], F["hc"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24); F["wknd"] = (d.index.dayofweek >= 5).astype(int)
    return F


def build():
    i, o, e, _ = load(); d = i.join(o, how="left").join(e, how="left")
    use = np.where(d.lightfan.isna() & d.ac.isna(), np.nan, ((d.lightfan > 0.02) | (d.ac > 0.05)).astype(float))
    F = features(d); ok = ~np.isnan(use) & F.co2.notna().values & F.temp.notna().values
    rows = np.where(ok)[0]; index = d.index[rows]
    cut = index[int(.7 * len(rows))].normalize()
    return F.values.astype("float32"), rows, use[rows].astype(int), np.asarray(index < cut)
