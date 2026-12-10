# %% [markdown]
# # Step 2 - Meteorological adjustment: (a) Zhang/Chen kernel-type adjustment re-implemented,
# # (b) the same adjustment with a gradient-boosting regressor, (c) Grange/Vu-style ML de-weathering
# %%
import time, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, GroupKFold, cross_val_score
from scipy import stats
import pymannkendall as mk
from common import *
style()
rng = np.random.default_rng(SEED)
df = load()

# Covariates follow Zhang et al. (2017): TEM, DEW, PRE, 5-class WD, cumulative wind speed, cumulative precipitation
CONT = ["TEMP_f", "DEWP_f", "PRES_f", "CWS", "CP"]
WDC = ["NW", "NE", "SE", "SW", "CV"]
d = df.dropna(subset=["PM2.5"] + CONT).copy()
for c in WDC:
    d["wd_" + c] = (d["WD5"] == c).astype(float)
XCOLS = CONT + ["wd_" + c for c in WDC]
# Season blocks for (i) seasonal year (Mar-Feb) and (ii) calendar year (winter = Jan, Feb, Dec of same year)
d["cal_block_year"] = d["year"]

# Robust standardisation (season-specific) so that a kernel/KNN metric is meaningful
def make_X(sub, mu, sd):
    X = sub[XCOLS].to_numpy(dtype=float).copy()
    X[:, :5] = (X[:, :5] - mu) / sd
    X[:, 5:] *= 1.0   # wind class indicator: a class change costs ~1 SD
    return X

def kernel_model():
    # k-NN local averaging = adaptive-bandwidth Nadaraya-Watson estimator
    return KNeighborsRegressor(n_neighbors=60, weights="distance")

def gbm_model():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                         min_samples_leaf=30, l2_regularization=1.0, random_state=SEED)

BASE_N = 8000  # Monte-Carlo size of the pooled spatial-temporal baseline weather sample per season

def adjusted_averages(data, year_key, model_fn, base_n=BASE_N, boot=False, rs=None):
    """Return DataFrame [year, season, station, adj] of meteorologically adjusted averages:
    mu_ij(s) = mean_{x in baseline_j} m_ij(x, s) with baseline_j pooled over all years and stations."""
    rs = rs or np.random.default_rng(SEED)
    out = []
    for season in SEASONS:
        ds = data[data.season == season]
        mu, sd = ds[CONT].mean().values, ds[CONT].std().values
        base = ds.sample(n=min(base_n, len(ds)), random_state=int(rs.integers(1e9)))
        Xb = make_X(base, mu, sd)
        for (yr, stn), g in ds.groupby([year_key, "station"]):
            if len(g) < 500:
                continue
            if boot:  # moving-block bootstrap over days (7-day blocks) to respect serial dependence
                codes, ud = pd.factorize(g["datetime"].dt.floor("D"), sort=True)
                pos = pd.Series(np.arange(len(g))).groupby(codes).apply(np.asarray).tolist()
                nb = int(np.ceil(len(ud) / 7))
                starts = rs.integers(0, max(1, len(ud) - 7), nb)
                idx = np.concatenate([pos[k] for s0 in starts for k in range(s0, min(s0 + 7, len(ud)))])
                g = g.iloc[idx]
            m = model_fn().fit(make_X(g, mu, sd), g["PM2.5"].values)
            out.append((yr, season, stn, float(m.predict(Xb).mean()), float(g["PM2.5"].mean())))
    return pd.DataFrame(out, columns=["year", "season", "station", "adj", "simple"])

def summarise(t, sites=GUOKONG11):
    t = t[t.station.isin(sites)]
    sea = t.groupby(["year", "season"])[["adj", "simple"]].mean().unstack()
    yr = t.groupby(["year", "station"])[["adj", "simple"]].mean().groupby(level=0).mean()
    return sea, yr

# %% (a) kernel and (b) GBM adjustment: point estimates --------------------------
res = {}
for name, fn in [("kernel", kernel_model), ("gbm", gbm_model)]:
    t0 = time.time()
    sy = adjusted_averages(d, "season_year", fn)
    cal = adjusted_averages(d[d.year.between(2014, 2016)], "cal_block_year", fn)
    res[name] = {"sy": sy, "cal": cal}
    sy.to_csv(f"{RES_DIR}/adj_{name}_seasonalyear_site.csv", index=False)
    cal.to_csv(f"{RES_DIR}/adj_{name}_calendar_site.csv", index=False)
    print(name, "done", round(time.time() - t0, 1), "s")

# %% Block bootstrap for SE of year-on-year changes (kernel B=60, GBM B=30) ---------
from joblib import Parallel, delayed

def _one_boot(fn, b):
        rs = np.random.default_rng(SEED + 1000 + b)
        sy = adjusted_averages(d, "season_year", fn, base_n=3000, boot=True, rs=rs)
        cal = adjusted_averages(d[d.year.between(2014, 2016)], "cal_block_year", fn, base_n=3000, boot=True, rs=rs)
        s_sea, s_yr = summarise(sy); c_sea, c_yr = summarise(cal)
        r = {"b": b}
        for y in [2014, 2015, 2016]:
            r[f"sy_{y}"] = 100 * (s_yr.loc[y, "adj"] / s_yr.loc[y - 1, "adj"] - 1)
            for s in SEASONS:
                r[f"{s}_{y}"] = s_sea.loc[y, ("adj", s)] - s_sea.loc[y - 1, ("adj", s)]
        for y in [2015, 2016]:
            r[f"cal_{y}"] = 100 * (c_yr.loc[y, "adj"] / c_yr.loc[y - 1, "adj"] - 1)
        return r

def boot_changes(fn, B, n_jobs=2):
    return pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(_one_boot)(fn, b) for b in range(B)))

t0 = time.time()
bk = boot_changes(kernel_model, 60); bk.to_csv(f"{RES_DIR}/boot_kernel.csv", index=False)
print("kernel boot", round(time.time() - t0)); t0 = time.time()
bg = boot_changes(lambda: gbm_model().set_params(max_iter=120), 30, n_jobs=1); bg.to_csv(f"{RES_DIR}/boot_gbm.csv", index=False)
print("gbm boot", round(time.time() - t0))

# %% Assemble Table: simple vs adjusted, with bootstrap SE and one-sided p ---------
rows = []
for name, bs in [("kernel", bk), ("gbm", bg)]:
    s_sea, s_yr = summarise(res[name]["sy"]); c_sea, c_yr = summarise(res[name]["cal"])
    for y in [2014, 2015, 2016]:
        est = 100 * (s_yr.loc[y, "adj"] / s_yr.loc[y - 1, "adj"] - 1); se = bs[f"sy_{y}"].std()
        rows.append({"method": name, "basis": "seasonal-year", "year": y, "adj_level": s_yr.loc[y, "adj"],
                     "simple_level": s_yr.loc[y, "simple"], "simple_change_%": 100 * (s_yr.loc[y, "simple"] / s_yr.loc[y - 1, "simple"] - 1),
                     "adj_change_%": est, "SE": se, "p_one_sided": stats.norm.sf(abs(est / se))})
    for y in [2015, 2016]:
        est = 100 * (c_yr.loc[y, "adj"] / c_yr.loc[y - 1, "adj"] - 1); se = bs[f"cal_{y}"].std()
        rows.append({"method": name, "basis": "calendar", "year": y, "adj_level": c_yr.loc[y, "adj"],
                     "simple_level": c_yr.loc[y, "simple"], "simple_change_%": 100 * (c_yr.loc[y, "simple"] / c_yr.loc[y - 1, "simple"] - 1),
                     "adj_change_%": est, "SE": se, "p_one_sided": stats.norm.sf(abs(est / se))})
T7 = pd.DataFrame(rows).round(3); T7.to_csv(f"{RES_DIR}/t7_adjusted_changes.csv", index=False); print(T7)

seas_rows = []
for name, bs in [("kernel", bk), ("gbm", bg)]:
    s_sea, _ = summarise(res[name]["sy"])
    for y in [2014, 2015, 2016]:
        for s in SEASONS:
            est = s_sea.loc[y, ("adj", s)] - s_sea.loc[y - 1, ("adj", s)]; se = bs[f"{s}_{y}"].std()
            seas_rows.append({"method": name, "year": y, "season": s, "adj_level": s_sea.loc[y, ("adj", s)],
                              "change_ugm3": est, "SE": se, "p_one_sided": stats.norm.sf(abs(est / se))})
T8 = pd.DataFrame(seas_rows).round(3); T8.to_csv(f"{RES_DIR}/t8_seasonal_changes.csv", index=False)

# Figure: simple vs adjusted seasonal averages (GBM + kernel)
fig, axes = plt.subplots(1, 4, figsize=(10, 2.8), sharey=True)
for k, s in enumerate(SEASONS):
    ax = axes[k]
    for j, (name, lab) in enumerate([("kernel", "Kernel-adjusted"), ("gbm", "GBM-adjusted")]):
        s_sea, _ = summarise(res[name]["sy"])
        ax.plot(s_sea.index, s_sea[("adj", s)], marker="o", ms=4, color=PAL[j], label=lab)
    ax.plot(s_sea.index, s_sea[("simple", s)], marker="s", ms=4, color=INK2, ls="--", label="Simple average")
    ax.set_title(s); ax.set_xticks([2013, 2014, 2015, 2016])
axes[0].set_ylabel("PM2.5 (µg/m³), 11 Guokong sites"); axes[0].legend(fontsize=7)
fig.suptitle("Simple versus meteorologically adjusted seasonal PM2.5 (seasonal years 2013-2016)", fontsize=10, fontweight="bold", y=1.03)
savefig(fig, "f04_adjusted_seasonal.png")

# %% (c) Grange et al. (2018) / Vu et al. (2019)-style de-weathering ---------------
FEAT = ["TEMP_f", "DEWP_f", "PRES_f", "WSPM_f", "RAIN_f", "CWS", "wd_sin", "wd_cos", "hour", "doy", "dow", "trend"]
ang = {k: i * 22.5 for i, k in enumerate(["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}
d["wd_deg"] = d["wd_f"].map(ang)
d["wd_sin"] = np.sin(np.deg2rad(d["wd_deg"])); d["wd_cos"] = np.cos(np.deg2rad(d["wd_deg"]))
d["doy"] = d["datetime"].dt.dayofyear; d["dow"] = d["datetime"].dt.dayofweek
t0d = d["datetime"].min()
d["trend"] = (d["datetime"] - t0d).dt.total_seconds() / 86400
d["date"] = d["datetime"].dt.floor("D")

perf, dw = [], []
for stn, g in d.groupby("station"):
    g = g.dropna(subset=FEAT)
    X, y = g[FEAT].values, np.log1p(g["PM2.5"].values)   # log scale stabilises variance
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                      min_samples_leaf=40, random_state=SEED)
    # Validation: random 5-fold (as in the literature) versus blocked-by-month folds (honest)
    r_rand = cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2").mean()
    r_block = cross_val_score(m, X, y, cv=GroupKFold(5), groups=g["datetime"].dt.to_period("M").astype(str), scoring="r2").mean()
    perf.append({"station": stn, "R2_random_5fold": r_rand, "R2_blocked_month_5fold": r_block})
    m.fit(X, y)
    # Normalisation: for each day, hold trend fixed, resample weather + calendar covariates 300x from full record
    days = g["date"].drop_duplicates().values
    W = g[[c for c in FEAT if c != "trend"]].values
    idx = rng.integers(0, len(W), size=(len(days), 300))
    trend_day = ((pd.to_datetime(days) + pd.Timedelta(hours=12)) - t0d).total_seconds().values / 86400
    Xn = np.concatenate([W[idx].reshape(-1, W.shape[1]), np.repeat(trend_day, 300)[:, None]], axis=1)
    pred = np.expm1(m.predict(Xn)).reshape(len(days), 300).mean(1)
    dw.append(pd.DataFrame({"station": stn, "date": days, "deweathered": pred}))
perf = pd.DataFrame(perf).round(3); perf.to_csv(f"{RES_DIR}/t9_deweather_model_cv.csv", index=False); print(perf)
dw = pd.concat(dw)
obs = d.groupby(["station", "date"])["PM2.5"].mean().rename("observed").reset_index()
dw = dw.merge(obs, on=["station", "date"])
dw.to_csv(f"{RES_DIR}/deweathered_daily_site.csv", index=False)

city = dw[dw.station.isin(GUOKONG11)].groupby("date")[["deweathered", "observed"]].mean()
city["sy"] = np.where(city.index.month >= 3, city.index.year, city.index.year - 1)
dwy = city.groupby("sy")[["deweathered", "observed"]].mean()
dwy["dew_change_%"] = dwy["deweathered"].pct_change() * 100
dwy["obs_change_%"] = dwy["observed"].pct_change() * 100
dwc = city[(city.index.year >= 2014) & (city.index.year <= 2016)].groupby(city.index[(city.index.year >= 2014) & (city.index.year <= 2016)].year)[["deweathered", "observed"]].mean()
dwc["dew_change_%"] = dwc["deweathered"].pct_change() * 100; dwc["obs_change_%"] = dwc["observed"].pct_change() * 100
dwy.round(2).to_csv(f"{RES_DIR}/t10_deweathered_seasonalyear.csv"); dwc.round(2).to_csv(f"{RES_DIR}/t10b_deweathered_calendar.csv")
print(dwy.round(2)); print(dwc.round(2))

# Trend tests on monthly series: Theil-Sen slope and (seasonal) Mann-Kendall
mon = city[["deweathered", "observed"]].resample("MS").mean()
trend = {}
for c in ["deweathered", "observed"]:
    ts = stats.theilslopes(mon[c].values, np.arange(len(mon)) / 12)
    smk = mk.seasonal_test(mon[c].values, period=12) if c == "observed" else mk.original_test(mon[c].values)
    trend[c] = {"theil_sen_slope_per_yr": ts.slope, "slope_lo95": ts.low_slope, "slope_hi95": ts.high_slope,
                "pct_per_yr": 100 * ts.slope / mon[c].mean(), "mk_test": smk.trend, "mk_p": smk.p}
save_json(trend, "t11_trend_tests.json"); print(trend)

fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(mon.index, mon["observed"], color=PAL[1], lw=1.2, label="Observed (monthly mean)")
ax.plot(mon.index, mon["deweathered"], color=PAL[0], lw=2, label="De-weathered (GBM normalised)")
ax.set(ylabel="PM2.5 (µg/m³), 11 Guokong sites", title="Observed versus meteorologically normalised PM2.5, Mar 2013 - Feb 2017")
ax.legend(loc="upper right", fontsize=8); savefig(fig, "f05_deweathered.png")
