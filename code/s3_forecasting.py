# %% [markdown]
# # Step 3 - AI forecasting of PM2.5 (smart-city early warning), 1-24 h ahead
# Strict temporal split: train = seasonal years 2013-14 (Mar 2013-Feb 2015), validation = 2015,
# test = 2016 (Mar 2016-Feb 2017). No information from the future of t is used in Scenario A.
# %%
import time, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, precision_recall_fscore_support
from scipy import stats
import xgboost as xgb
import shap
from common import *
style()
df = load()

ang = {k: i * 22.5 for i, k in enumerate(["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}
STATIONS = sorted(df.station.unique())

def build(h, future_met=False):
    parts = []
    for stn, g in df.groupby("station", sort=False):
        g = g.set_index("datetime").sort_index()
        f = pd.DataFrame(index=g.index)
        pm = g["PM2.5"].interpolate(limit=6, limit_area="inside")
        for L in [0, 1, 2, 3, 6, 12, 23]:
            f[f"pm_lag{L}"] = pm.shift(L)
        f["pm_rm6"] = pm.rolling(6, min_periods=4).mean(); f["pm_rm24"] = pm.rolling(24, min_periods=18).mean()
        f["pm_rsd24"] = pm.rolling(24, min_periods=18).std(); f["pm_d1"] = pm.diff()
        for c in ["PM10", "SO2", "NO2", "CO", "O3"]:
            f[c] = g[c].interpolate(limit=6, limit_area="inside")
        for c in ["TEMP_f", "DEWP_f", "PRES_f", "WSPM_f", "RAIN_f", "CWS"]:
            f[c] = g[c]
        deg = np.deg2rad(g["wd_f"].map(ang)); f["wd_sin"] = np.sin(deg); f["wd_cos"] = np.cos(deg)
        f["dpres_24"] = g["PRES_f"].diff(24); f["dewp_d24"] = g["DEWP_f"].diff(24)
        tgt_time = g.index + pd.Timedelta(hours=h)
        f["hr_sin"] = np.sin(2 * np.pi * tgt_time.hour / 24); f["hr_cos"] = np.cos(2 * np.pi * tgt_time.hour / 24)
        f["doy_sin"] = np.sin(2 * np.pi * tgt_time.dayofyear / 365.25); f["doy_cos"] = np.cos(2 * np.pi * tgt_time.dayofyear / 365.25)
        f["dow"] = tgt_time.dayofweek
        if future_met:  # Scenario B: perfect-prognosis proxy for a numerical weather forecast valid at t+h
            for c in ["TEMP_f", "DEWP_f", "PRES_f", "WSPM_f", "RAIN_f", "CWS"]:
                f[c + "_tph"] = g[c].shift(-h)
            f["wd_sin_tph"] = f["wd_sin"].shift(-h); f["wd_cos_tph"] = f["wd_cos"].shift(-h)
        f["station"] = stn
        f["y"] = g["PM2.5"].shift(-h)          # raw (un-imputed) target
        f["sy_target"] = np.where(tgt_time.month >= 3, tgt_time.year, tgt_time.year - 1)
        f["season"] = pd.Series(tgt_time.month, index=g.index).map(SEASON_OF_MONTH).values
        parts.append(f.reset_index())
    out = pd.concat(parts, ignore_index=True)
    out = out.dropna()
    for s in STATIONS:
        out["st_" + s] = (out["station"] == s).astype(float)
    return out

def split(D):
    return D[D.sy_target <= 2014], D[D.sy_target == 2015], D[D.sy_target == 2016]

def metrics(y, p, thr=75):
    pr, rc, f1, _ = precision_recall_fscore_support(y > thr, p > thr, average="binary", zero_division=0)
    return {"RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAE": float(mean_absolute_error(y, p)),
            "R2": float(r2_score(y, p)), "bias": float(np.mean(p - y)),
            f"precision>{thr}": float(pr), f"recall>{thr}": float(rc), f"F1>{thr}": float(f1)}

def dm_test(e1, e2, h):
    """Diebold-Mariano (1995) test on squared-error loss with HAC (Newey-West, h-1 lags) variance
    and the Harvey et al. (1997) small-sample correction. Negative stat => model 1 more accurate."""
    d = e1 ** 2 - e2 ** 2; n = len(d); dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    stat = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))

XGB_GRID = [{"max_depth": 6, "learning_rate": 0.05, "min_child_weight": 5},
            {"max_depth": 8, "learning_rate": 0.05, "min_child_weight": 10},
            {"max_depth": 10, "learning_rate": 0.03, "min_child_weight": 20}]

def fit_xgb(tr, va, feats, tune=True):
    best, best_rmse = XGB_GRID[1], np.inf
    if tune:
        for prm in XGB_GRID:
            m = xgb.XGBRegressor(n_estimators=2000, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                 early_stopping_rounds=50, random_state=SEED, n_jobs=2, **prm)
            m.fit(tr[feats], np.log1p(tr.y), eval_set=[(va[feats], np.log1p(va.y))], verbose=False)
            r = np.sqrt(mean_squared_error(va.y, np.expm1(m.predict(va[feats]))))
            if r < best_rmse:
                best, best_rmse, n_best = prm, r, m.best_iteration + 1
    else:
        m = xgb.XGBRegressor(n_estimators=2000, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                             early_stopping_rounds=50, random_state=SEED, n_jobs=2, **best)
        m.fit(tr[feats], np.log1p(tr.y), eval_set=[(va[feats], np.log1p(va.y))], verbose=False)
        n_best = m.best_iteration + 1
    full = pd.concat([tr, va])   # refit on train+validation with the tuned settings
    m = xgb.XGBRegressor(n_estimators=n_best, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         random_state=SEED, n_jobs=2, **best)
    m.fit(full[feats], np.log1p(full.y))
    return m, best, n_best

# %% Main experiment: 24-h-ahead, Scenario A (observations only) and B (+ weather forecast proxy)
H = 24
results, preds, dm = [], {}, {}
for scen, fut in [("A", False), ("B", True)]:
    D = build(H, future_met=fut)
    tr, va, te = split(D)
    feats = [c for c in D.columns if c not in ("datetime", "station", "y", "sy_target", "season")]
    feats_tree = [c for c in feats if not c.startswith("st_")] + ["st_code"]
    for X_ in (tr, va, te):
        X_["st_code"] = X_["station"].map({s: i for i, s in enumerate(STATIONS)})
    print(scen, "rows train/val/test", len(tr), len(va), len(te))
    P = {}
    # Baselines
    P["Persistence"] = te["pm_lag0"].values
    clim = pd.concat([tr, va]).assign(hr=lambda x: x.datetime.dt.hour, mo=lambda x: x.datetime.dt.month).groupby(["station", "mo", "hr"])["y"].mean()
    P["Climatology"] = clim.reindex(pd.MultiIndex.from_arrays([te.station, te.datetime.dt.month, te.datetime.dt.hour])).values
    trva = pd.concat([tr, va])
    # Ridge (log target, standardised)
    sc = StandardScaler().fit(trva[feats]); t0 = time.time()
    rid = Ridge(alpha=10.0).fit(sc.transform(trva[feats]), np.log1p(trva.y))
    P["Ridge"] = np.expm1(rid.predict(sc.transform(te[feats])))
    # MLP
    mlp = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=60,
                       early_stopping=True, validation_fraction=0.1, random_state=SEED)
    mlp.fit(sc.transform(trva[feats]), np.log1p(trva.y)); P["MLP"] = np.expm1(mlp.predict(sc.transform(te[feats])))
    # Random forest (subsampled for tractability)
    rf = RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_leaf=5, max_features=0.4,
                               max_samples=150000, n_jobs=2, random_state=SEED)
    rf.fit(trva[feats_tree], np.log1p(trva.y)); P["RandomForest"] = np.expm1(rf.predict(te[feats_tree]))
    # XGBoost (tuned on validation year)
    xm, best, nb = fit_xgb(tr, va, feats_tree); P["XGBoost"] = np.expm1(xm.predict(te[feats_tree]))
    y = te.y.values
    for k, p in P.items():
        r = metrics(y, p); r.update({"scenario": scen, "model": k, "horizon_h": H})
        r["skill_vs_persistence"] = 1 - r["RMSE"] ** 2 / np.mean((P["Persistence"] - y) ** 2)
        results.append(r)
    preds[scen] = (te[["datetime", "station", "season", "y"]].copy(), P, xm, feats_tree, best, nb)
    # Diebold-Mariano: XGBoost vs each competitor (pooled; ordered by time within station)
    order = np.lexsort((te.datetime.values, te.station.values))
    for k in P:
        if k == "XGBoost": continue
        dm[f"{scen}: XGBoost vs {k}"] = dm_test((P["XGBoost"] - y)[order], (P[k] - y)[order], H)
R = pd.DataFrame(results).round(3); R.to_csv(f"{RES_DIR}/t12_forecast_24h.csv", index=False); print(R)
# Scenario B vs A (same test rows: align on datetime/station)
a, b = preds["A"][0].assign(p=preds["A"][1]["XGBoost"]), preds["B"][0].assign(p=preds["B"][1]["XGBoost"])
ab = a.merge(b, on=["datetime", "station"], suffixes=("_a", "_b")).sort_values(["station", "datetime"])
dm["XGBoost B vs A (common rows)"] = dm_test((ab.p_b - ab.y_b).values, (ab.p_a - ab.y_a).values, H)
save_json({k: {"DM_stat": v[0], "p_value": v[1]} for k, v in dm.items()}, "t13_dm_tests.json")
save_json({s: {"best_params": preds[s][4], "n_trees": preds[s][5]} for s in preds}, "t12b_xgb_tuning.json")

# %% Error by station (equity of service) and season; peak-event behaviour ---------
te, P = preds["B"][0].copy(), preds["B"][1]
te["p"] = P["XGBoost"]; te["pers"] = P["Persistence"]; te["err"] = te.p - te.y
bys = te.groupby("station").apply(lambda g: pd.Series({"RMSE": np.sqrt(np.mean(g.err ** 2)), "MAE": g.err.abs().mean(),
                                                       "nRMSE_%": 100 * np.sqrt(np.mean(g.err ** 2)) / g.y.mean(),
                                                       "R2": r2_score(g.y, g.p)})).round(2)
bys["region"] = bys.index.map(REGION); bys.to_csv(f"{RES_DIR}/t14_error_by_station.csv")
bysea = te.groupby("season").apply(lambda g: pd.Series({"RMSE": np.sqrt(np.mean(g.err ** 2)), "bias": g.err.mean(),
                                                        "R2": r2_score(g.y, g.p), "mean_obs": g.y.mean()})).round(2)
bysea.to_csv(f"{RES_DIR}/t15_error_by_season.csv")
q95 = te.y.quantile(.95)
peak = {"q95_threshold": q95, "bias_on_top5%": te.loc[te.y > q95, "err"].mean(),
        "bias_on_rest": te.loc[te.y <= q95, "err"].mean(),
        "recall>150_xgb": float(((te.p > 150) & (te.y > 150)).sum() / (te.y > 150).sum()),
        "recall>150_persistence": float(((te.pers > 150) & (te.y > 150)).sum() / (te.y > 150).sum())}
save_json(peak, "t16_peak_behaviour.json"); print(peak)

# %% Horizon curve (Scenario A, observations only) ---------------------------------
hz = []
for h in [1, 3, 6, 12, 24]:
    D = build(h); tr, va, te_h = split(D)
    for X_ in (tr, va, te_h):
        X_["st_code"] = X_["station"].map({s: i for i, s in enumerate(STATIONS)})
    feats = [c for c in D.columns if c not in ("datetime", "station", "y", "sy_target", "season") and not c.startswith("st_")] + ["st_code"]
    m, _, _ = fit_xgb(tr, va, feats, tune=False)
    p = np.expm1(m.predict(te_h[feats]))
    hz.append({"h": h, "XGBoost_RMSE": np.sqrt(mean_squared_error(te_h.y, p)),
               "Persistence_RMSE": np.sqrt(mean_squared_error(te_h.y, te_h.pm_lag0)),
               "XGBoost_R2": r2_score(te_h.y, p), "Persistence_R2": r2_score(te_h.y, te_h.pm_lag0)})
hz = pd.DataFrame(hz).round(3); hz.to_csv(f"{RES_DIR}/t17_horizon.csv", index=False); print(hz)
fig, ax = plt.subplots(figsize=(4.6, 3))
ax.plot(hz.h, hz.Persistence_RMSE, marker="o", color=INK2, ls="--", label="Persistence")
ax.plot(hz.h, hz.XGBoost_RMSE, marker="o", color=PAL[0], label="XGBoost (Scenario A)")
ax.set(xlabel="Forecast horizon (hours)", ylabel="Test RMSE (µg/m³)", title="Error growth with horizon (test year 2016)")
ax.set_xticks(hz.h); ax.legend(); savefig(fig, "f06_horizon.png")

# %% Explainability: SHAP for the 24-h Scenario B model ------------------------------
te, P, xm, feats_tree = preds["B"][0], preds["B"][1], preds["B"][2], preds["B"][3]
Dte = build(H, future_met=True); _, _, Dte = split(Dte)
Dte["st_code"] = Dte["station"].map({s: i for i, s in enumerate(STATIONS)})
Xs = Dte[feats_tree].sample(4000, random_state=SEED)
sv = shap.TreeExplainer(xm).shap_values(Xs)
imp = pd.Series(np.abs(sv).mean(0), index=feats_tree).sort_values(ascending=False)
imp.round(4).to_csv(f"{RES_DIR}/t18_shap_importance.csv")
plt.figure(); shap.summary_plot(sv, Xs, max_display=15, show=False, plot_size=(7, 4.6))
plt.title("SHAP values, XGBoost 24-h forecast (log scale)", fontsize=10, fontweight="bold")
plt.savefig(f"{FIG_DIR}/f07_shap_summary.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close("all")

# Observed vs predicted for one winter fortnight at Dongsi
te = preds["B"][0].copy(); te["xgb"] = preds["B"][1]["XGBoost"]; te["pers"] = preds["B"][1]["Persistence"]
w = te[(te.station == "Dongsi") & (te.datetime >= "2016-12-10") & (te.datetime < "2016-12-31")].sort_values("datetime")
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(w.datetime + pd.Timedelta(hours=H), w.y, color=INK, lw=1.4, label="Observed")
ax.plot(w.datetime + pd.Timedelta(hours=H), w.xgb, color=PAL[0], lw=1.6, label="XGBoost (24 h ahead)")
ax.plot(w.datetime + pd.Timedelta(hours=H), w.pers, color=PAL[1], lw=1, ls="--", label="Persistence")
ax.axhline(75, color=INK2, ls=":", lw=1)
ax.set(ylabel="PM2.5 (µg/m³)", title="Dongsi, December 2016 haze episodes: 24-h-ahead forecasts")
ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12)); savefig(fig, "f08_dongsi_dec2016.png")
