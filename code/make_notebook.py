"""Builds notebook/CW2_Analysis_Notebook.ipynb (executed afterwards with nbconvert)."""
import nbformat as nbf, os
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

md("""# COS7049-B CW2 — Analysis Notebook
**Weather, Not Policy? A critical big-data re-assessment of Beijing's PM2.5 "improvement" using statistical meteorological adjustment and AI forecasting**

Author: Abdulazeez Taofeek Olasunkanmi · UB number: [insert] · Main paper: Zhang et al. (2017) *Proc. R. Soc. A* 473: 20170457

Dataset: Beijing Multi-Site Air-Quality Data, UCI ML Repository id 501 (Chen, 2017), DOI 10.24432/C5RK5G — 12 sites × 35,064 hours = 420,768 records.

This notebook walks through every experiment reported in the CW2 report. Step S1 runs live. Steps S2–S4 are computationally heavy (≈1 h on 2 CPU cores because of block bootstrapping and model tuning); set `RUN_FULL = True` to recompute them, otherwise the notebook loads the saved outputs these scripts produced.""")
code("""import os, sys, json, pandas as pd
from IPython.display import Image, display, Markdown
sys.path.insert(0, os.path.abspath('../code'))
os.chdir(os.path.abspath('../code'))
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
RUN_FULL = False   # True = recompute S2-S4 from scratch (~1 hour)
R, F = '../results', '../figures'
show = lambda f, w=850: display(Image(filename=f'{F}/{f}', width=w))
tab = lambda f, **k: pd.read_csv(f'{R}/{f}', **k)""")
md("## Pipeline overview (Figure 1)")
code("show('pipeline.png')")
md("## S1 — Data audit, exploration and replication of the headline statistic (runs live)")
code("%run s1_eda_replication.py")
code("display(tab('t1_missingness.csv', index_col=0)); print(json.load(open(f'{R}/t1_mcar_check.json')))")
code("show('f01_missingness.png'); show('f02_temporal_profiles.png'); show('f03_spearman.png', 520)")
code("display(tab('t2_descriptives.csv', index_col=0)); display(tab('t3_station_exposure.csv')); print(json.load(open(f'{R}/t3_kruskal.json')))")
md("### Replication of Zhang et al. (2017) Table 2 — simple averages, 11 Guokong sites\nThe calendar-year 2016 change reproduces the official −9.9 %; the seasonal-year change reproduces the paper's +6.7 %.")
code("display(tab('t6_replication_simple.csv', index_col=0)); display(tab('t6b_janfeb_means.csv', index_col=0))")
md("## S2 — Meteorological adjustment: kernel (paper analogue), GBM, and ML de-weathering")
code("if RUN_FULL: get_ipython().run_line_magic('run', 's2_met_adjustment.py')\ndisplay(tab('t7_adjusted_changes.csv')); display(tab('t8_seasonal_changes.csv'))")
code("show('f04_adjusted_seasonal.png'); show('f05_deweathered.png')")
code("display(tab('t9_deweather_model_cv.csv')); display(tab('t10_deweathered_seasonalyear.csv')); display(tab('t10b_deweathered_calendar.csv')); print(json.dumps(json.load(open(f'{R}/t11_trend_tests.json')), indent=1))")
md("## S3 — AI forecasting (1–24 h ahead), significance tests and explainability")
code("if RUN_FULL: get_ipython().run_line_magic('run', 's3_forecasting.py')\ndisplay(tab('t12_forecast_24h.csv')); print(json.dumps(json.load(open(f'{R}/t13_dm_tests.json')), indent=1))")
code("display(tab('t17_horizon.csv')); show('f06_horizon.png', 480)")
code("display(tab('t14_error_by_station.csv')); display(tab('t15_error_by_season.csv')); print(json.load(open(f'{R}/t16_peak_behaviour.json')))")
code("display(tab('t18_shap_importance.csv').head(15)); show('f07_shap_summary.png', 650); show('f08_dongsi_dec2016.png')")
md("## S4 — Sensor-network analytics: correlation, clustering, virtual sensors")
code("if RUN_FULL: get_ipython().run_line_magic('run', 's4_spatial.py')\nshow('f09_spatial.png'); display(tab('t20_virtual_sensor.csv'))")
md("""## Summary of evidence
* Headline reproduced exactly (−9.9 % calendar; +6.7 % seasonal year).
* Weather adjustment: 2015 decline robust across all estimators; no significant 2016 improvement; the paper's residual −4.4 % is estimator-sensitive (kernel −4.6 %, GBM +0.9 %).
* Random vs blocked CV inflates de-weathering R² by ≈0.25.
* 24-h forecasting is only useful with forecast-time meteorology (XGBoost R² 0.63, 67 % MSE skill vs persistence); dew point dominates SHAP, matching the paper's tree analysis; peaks are under-predicted.
* Urban-core sites are largely reconstructable by virtual sensors (R² ≈ 0.96); suburban sites are not.""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
os.makedirs("../notebook", exist_ok=True)
nbf.write(nb, "../notebook/CW2_Analysis_Notebook.ipynb")
print("ok")
