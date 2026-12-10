# %% [markdown]
# # Step 1 - Data audit, exploratory analysis and replication of Zhang et al. (2017) simple averages
# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from common import *
style()
df = load()
print(df.shape, df["station"].nunique(), df["datetime"].min(), df["datetime"].max())

# %% Data audit: missingness ------------------------------------------------
cols = POLL + MET + ["wd"]
miss = (df[cols].isna().mean() * 100).round(2).rename("missing_%").to_frame()
miss["missing_n"] = df[cols].isna().sum()
miss.to_csv(f"{RES_DIR}/t1_missingness.csv")
# longest gap in PM2.5 per station
def longest_gap(s):
    r = s.isna().astype(int); g = (r.diff() != 0).cumsum()
    return int(r.groupby(g).sum().max())
gaps = df.groupby("station")["PM2.5"].apply(longest_gap).rename("longest_PM25_gap_h")
gaps.to_csv(f"{RES_DIR}/t1_longest_gaps.csv")
# missingness heat map (monthly % missing PM2.5 by station)
mm = df.assign(m=df["PM2.5"].isna()).groupby(["station", pd.Grouper(key="datetime", freq="MS")])["m"].mean().unstack() * 100
fig, ax = plt.subplots(figsize=(8, 3.2))
im = ax.imshow(mm.values, aspect="auto", cmap="Blues", vmin=0, vmax=40)
ax.set_yticks(range(len(mm))); ax.set_yticklabels(mm.index, fontsize=7)
xt = list(range(0, mm.shape[1], 6)); ax.set_xticks(xt); ax.set_xticklabels([mm.columns[i].strftime("%b-%y") for i in xt], fontsize=7)
ax.grid(False); ax.set_title("Monthly share of missing hourly PM2.5 readings by station (%)")
fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
savefig(fig, "f01_missingness.png")

# MCAR check (is missingness related to observed weather?): logistic-style comparison
d = df.dropna(subset=["TEMP", "DEWP", "WSPM"])
mis = d["PM2.5"].isna()
mcar = {v: {"mean_when_missing": float(d.loc[mis, v].mean()), "mean_when_observed": float(d.loc[~mis, v].mean()),
            "mannwhitney_p": float(stats.mannwhitneyu(d.loc[mis, v], d.loc[~mis, v]).pvalue)} for v in ["TEMP", "DEWP", "WSPM"]}
save_json(mcar, "t1_mcar_check.json")

# %% Descriptive statistics ---------------------------------------------------
desc = df[POLL + MET].describe(percentiles=[.05, .5, .95]).T.round(1)
desc["skew"] = df[POLL + MET].skew().round(2)
desc.to_csv(f"{RES_DIR}/t2_descriptives.csv")

# Daily means for exceedance analysis (>=18 valid hours, as in common AQ practice)
daily = (df.groupby(["station", df["datetime"].dt.date])["PM2.5"].agg(["mean", "count"]).reset_index())
daily = daily[daily["count"] >= 18].rename(columns={"datetime": "date"})
daily["date"] = pd.to_datetime(daily["date"])
st = daily.groupby("station")["mean"].agg(
    mean="mean", median="median",
    pct_days_gt75=lambda x: (x > 75).mean() * 100,   # China GB 3095-2012 24-h Grade II
    pct_days_gt15=lambda x: (x > 15).mean() * 100,   # WHO 2021 24-h guideline
    pct_days_gt150=lambda x: (x > 150).mean() * 100).round(1)
st["region"] = st.index.map(REGION)
st.sort_values("mean").to_csv(f"{RES_DIR}/t3_station_exposure.csv")
kw = stats.kruskal(*[g["mean"].values for _, g in daily.groupby("station")])
eps2 = (kw.statistic - 12 + 1) / (len(daily) - 12)   # epsilon-squared effect size
kw_reg = stats.kruskal(*[g["mean"].values for _, g in daily.assign(r=daily.station.map(REGION)).groupby("r")])
save_json({"kruskal_H": kw.statistic, "p": kw.pvalue, "epsilon_sq": eps2,
           "region_H": kw_reg.statistic, "region_p": kw_reg.pvalue}, "t3_kruskal.json")

# %% Temporal structure: seasonal x diurnal profile and monthly series -------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for i, s in enumerate(SEASONS):
    p = df[df.season == s].groupby("hour")["PM2.5"].mean()
    axes[0].plot(p.index, p.values, color=PAL[i], label=s)
axes[0].set(xlabel="Hour of day (local)", ylabel="Mean PM2.5 (µg/m³)", title="Diurnal profile by season (12 sites)")
axes[0].legend(ncol=2, fontsize=8)
mon = df.groupby(pd.Grouper(key="datetime", freq="MS"))["PM2.5"].mean()
axes[1].plot(mon.index, mon.values, color=PAL[0])
axes[1].axhline(75, color=INK2, ls="--", lw=1); axes[1].text(mon.index[1], 78, "GB 3095 24-h limit (75)", fontsize=7, color=INK2)
axes[1].axhline(35, color=INK2, ls=":", lw=1); axes[1].text(mon.index[1], 38, "GB 3095 annual limit (35)", fontsize=7, color=INK2)
axes[1].set(ylabel="Monthly mean PM2.5 (µg/m³)", title="City-wide monthly mean PM2.5")
import matplotlib.dates as mdates
axes[1].xaxis.set_major_locator(mdates.YearLocator()); axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
savefig(fig, "f02_temporal_profiles.png")

# %% Correlation structure (Spearman, robust to skew) -------------------------
cm = df[POLL + MET].corr(method="spearman")
cm.round(3).to_csv(f"{RES_DIR}/t4_spearman.csv")
fig, ax = plt.subplots(figsize=(5.4, 4.6))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=45, ha="right")
ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.index); ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(cm.values[i, j]) > .6 else INK)
ax.set_title("Spearman correlations (hourly, 12 sites)")
fig.colorbar(im, ax=ax, fraction=0.04)
savefig(fig, "f03_spearman.png")

# PM2.5 by 5-class wind direction & wind speed (physical drivers)
wdtab = df.groupby("WD5")["PM2.5"].agg(["mean", "median", "count"]).round(1)
wdtab.to_csv(f"{RES_DIR}/t5_pm25_by_wd5.csv")

# %% Replication R1: simple calendar-year and seasonal-year averages ---------
def simple_avg(sub, key):
    # site-level mean of hourly readings, then mean over sites (Zhang et al. 2017 Table 2 'simple')
    return sub.groupby([key, "station"])["PM2.5"].mean().groupby(level=0).mean()
g11 = df[df.station.isin(GUOKONG11)]
cal = simple_avg(g11[g11.year.between(2014, 2016)], "year")
sea = simple_avg(g11, "season_year")
paper = {"calendar": {2013: 81.3, 2014: 87.1, 2015: 80.9, 2016: 72.6},
         "seasonal": {2013: 88.2, 2014: 82.3, 2015: 74.4, 2016: 79.4}}
rep = pd.DataFrame({
    "ours_calendar": cal, "paper_calendar": pd.Series(paper["calendar"]),
    "ours_seasonal": sea, "paper_seasonal": pd.Series(paper["seasonal"])}).round(1)
rep["ours_cal_pct_change"] = (rep["ours_calendar"].pct_change() * 100).round(1)
rep["ours_sea_pct_change"] = (rep["ours_seasonal"].pct_change() * 100).round(1)
rep.to_csv(f"{RES_DIR}/t6_replication_simple.csv")
print(rep)
# Jan-Feb anomaly that drives the calendar/seasonal divergence
jf = g11[g11.month.isin([1, 2])].groupby(["year", "month"])["PM2.5"].mean().unstack().round(1)
jf.to_csv(f"{RES_DIR}/t6b_janfeb_means.csv")
