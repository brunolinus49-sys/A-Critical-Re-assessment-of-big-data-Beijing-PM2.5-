# %% [markdown]
# # Step 4 - Sensor-network analytics: spatial correlation, clustering and "virtual sensors"
# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
from common import *
style()
df = load()
wide = df.pivot_table(index="datetime", columns="station", values="PM2.5")
daily = wide.resample("D").mean()
C = daily.corr(method="spearman")
C.round(3).to_csv(f"{RES_DIR}/t19_station_corr.csv")
Z = linkage(squareform(1 - C.values, checks=False), "average")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.55})
im = axes[0].imshow(C.values, cmap="Blues", vmin=0.85, vmax=1)
axes[0].set_xticks(range(12)); axes[0].set_xticklabels(C.columns, rotation=60, ha="right", fontsize=7)
axes[0].set_yticks(range(12)); axes[0].set_yticklabels(C.index, fontsize=7); axes[0].grid(False)
axes[0].set_title("Daily PM2.5 Spearman correlation"); fig.colorbar(im, ax=axes[0], fraction=0.04)
dendrogram(Z, labels=list(C.columns), ax=axes[1], leaf_rotation=60, color_threshold=0, above_threshold_color=PAL[0])
axes[1].set_title("Average-linkage clustering (1 - rho)"); axes[1].set_ylabel("Distance"); axes[1].tick_params(axis="x", labelsize=7)
savefig(fig, "f09_spatial.png")

# Virtual sensor: reconstruct each station's hourly PM2.5 from the other 11 stations' concurrent PM2.5
# (+ own meteorology). Train Mar 2013-Feb 2016, test Mar 2016-Feb 2017.
met = df.pivot_table(index="datetime", columns="station", values=["TEMP_f", "DEWP_f", "WSPM_f"])
rows = []
for s in wide.columns:
    X = wide.drop(columns=s).copy(); X.columns = ["o_" + c for c in X.columns]
    X["hour"] = X.index.hour; X["month"] = X.index.month
    for v in ["TEMP_f", "DEWP_f", "WSPM_f"]:
        X[v] = met[(v, s)]
    y = wide[s]; ok = y.notna()
    tr = ok & (X.index < "2016-03-01"); te = ok & (X.index >= "2016-03-01")
    m = xgb.XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist", random_state=SEED, n_jobs=2)
    m.fit(X[tr], np.log1p(y[tr])); p = np.expm1(m.predict(X[te]))
    nb_mean = wide.drop(columns=s)[te].mean(axis=1)  # naive: mean of neighbours
    rows.append({"station": s, "VS_RMSE": np.sqrt(mean_squared_error(y[te], p)), "VS_R2": r2_score(y[te], p),
                 "NeighbourMean_RMSE": np.sqrt(mean_squared_error(y[te][nb_mean.notna()], nb_mean.dropna())),
                 "mean_obs": y[te].mean()})
vs = pd.DataFrame(rows).round(3); vs["VS_nRMSE_%"] = (100 * vs.VS_RMSE / vs.mean_obs).round(1)
vs.to_csv(f"{RES_DIR}/t20_virtual_sensor.csv", index=False); print(vs)
