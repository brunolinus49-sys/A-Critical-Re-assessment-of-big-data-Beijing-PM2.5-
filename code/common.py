"""Shared loading, cleaning and plotting utilities for the CW2 analysis.

Dataset: Beijing Multi-Site Air-Quality Data (UCI ML Repository, id 501,
DOI 10.24432/C5RK5G), introduced by Zhang et al. (2017) Proc. R. Soc. A 473:20170457.
"""
from __future__ import annotations
import glob, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
FIG_DIR = os.path.join(ROOT, "figures")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

SEED = 42
POLL = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
MET = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
# Dingling is the regional background site; the remaining 11 are the official
# urban "Guokong" sites used for Beijing's headline statistic (Zhang et al. 2017).
GUOKONG11 = ["Aotizhongxin", "Changping", "Dongsi", "Guanyuan", "Gucheng", "Huairou",
             "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]
REGION = {  # coarse north / central / south grouping of the 12 sites
    "Dingling": "North", "Changping": "North", "Huairou": "North", "Shunyi": "North",
    "Aotizhongxin": "Central", "Wanliu": "Central", "Nongzhanguan": "Central", "Dongsi": "Central",
    "Guanyuan": "Central", "Gucheng": "Central", "Tiantan": "South", "Wanshouxigong": "South"}
SEASON_OF_MONTH = {3: "Spring", 4: "Spring", 5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
                   9: "Autumn", 10: "Autumn", 11: "Autumn", 12: "Winter", 1: "Winter", 2: "Winter"}
SEASONS = ["Spring", "Summer", "Autumn", "Winter"]

# Validated categorical palette (dataviz reference palette, light mode, fixed order)
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False, "font.family": "DejaVu Sans"})


def savefig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def save_json(obj, name):
    with open(os.path.join(RES_DIR, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def wd5(wd: pd.Series, ws: pd.Series) -> pd.Series:
    """Collapse 16-point wind direction to the five classes of Zhang et al. (2017):
    NW, NE, SE, SW and calm/variable (CV)."""
    m = {"N": "NW", "NNW": "NW", "NW": "NW", "WNW": "NW",
         "NNE": "NE", "NE": "NE", "ENE": "NE", "E": "NE",
         "ESE": "SE", "SE": "SE", "SSE": "SE", "S": "SE",
         "SSW": "SW", "SW": "SW", "WSW": "SW", "W": "SW"}
    out = wd.map(m)
    out[(ws < 0.5) | out.isna()] = "CV"
    return out


def cumulative_by_run(values: pd.Series, key: pd.Series) -> pd.Series:
    """Cumulative sum of `values` that resets whenever `key` changes (run-length)."""
    run = (key != key.shift()).cumsum()
    return values.fillna(0).groupby(run).cumsum()


def load(raw: bool = False) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "PRSA_Data_*_20130301-20170228.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.drop(columns="No").sort_values(["station", "datetime"]).reset_index(drop=True)
    if raw:
        return df
    df["season"] = df["month"].map(SEASON_OF_MONTH)
    df["season_year"] = np.where(df["month"] >= 3, df["year"], df["year"] - 1)  # Mar-Feb
    df["region"] = df["station"].map(REGION)
    # light gap filling of meteorology only (<=3 h) for modelling; pollutants untouched
    for c in MET:
        df[c + "_f"] = df.groupby("station")[c].transform(lambda s: s.interpolate(limit=3))
    df["wd_f"] = df.groupby("station")["wd"].transform(lambda s: s.ffill(limit=3))
    df["WD5"] = wd5(df["wd_f"], df["WSPM_f"])
    parts = []
    for st, g in df.groupby("station", sort=False):
        cws = cumulative_by_run(g["WSPM_f"], g["WD5"])
        rainy = (g["RAIN_f"].fillna(0) > 0)
        cp = cumulative_by_run(g["RAIN_f"].where(rainy, 0), rainy)
        parts.append(pd.DataFrame({"CWS": cws, "CP": cp}, index=g.index))
    df = df.join(pd.concat(parts))
    return df

