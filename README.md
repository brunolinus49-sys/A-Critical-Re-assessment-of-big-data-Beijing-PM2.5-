# COS7049-B CW2: Supporting Code and Data Package

**Report:** *Weather, Not Policy? A Critical Big-Data Re-assessment of Beijing's PM2.5 "Improvement" Using Statistical Meteorological Adjustment and AI Forecasting for Smart-City Air-Quality Management*
**Author:** Abdulazeez Taofeek Olasunkanmi, UB number [insert]
**Main paper reviewed:** Zhang, S., Guo, B., Dong, A., He, J., Xu, Z. and Chen, S.X. (2017) 'Cautionary tales on air-quality improvement in Beijing', *Proc. R. Soc. A* 473: 20170457. https://doi.org/10.1098/rspa.2017.0457

## Data
Beijing Multi-Site Air-Quality Data (Chen, 2017), UCI Machine Learning Repository id 501, https://doi.org/10.24432/C5RK5G, CC BY 4.0.
It contains 12 CSV files (one per monitoring site) of hourly data from 1 March 2013 to 28 February 2017: 420,768 records and 18 columns. See `DATA_DICTIONARY.md`.

## Folder structure
```
data/        12 raw PRSA_Data_<station>_20130301-20170228.csv files (unchanged)
code/        common.py + s1..s4 analysis scripts, figure and notebook builders
notebook/    CW2_Analysis_Notebook.ipynb  (executed walkthrough of every result)
results/     all output tables (CSV/JSON) and run logs
figures/     all figures used in the report (PNG, 200 dpi)
```

## How to reproduce
```bash
pip install -r requirements.txt
cd code
python s1_eda_replication.py   # ~10 s   audit, EDA, replication of the 9.9% headline
python s2_met_adjustment.py    # ~45 min kernel/GBM adjustment + block bootstrap + de-weathering
python s3_forecasting.py       # ~15 min 1-24 h forecasting, DM tests, SHAP
python s4_spatial.py           # ~3 min  station clustering, virtual sensors
python make_pipeline_fig.py    # Figure 1
```
Or open `notebook/CW2_Analysis_Notebook.ipynb` (Jupyter or Google Colab; upload the folder first). Set `RUN_FULL = True` to recompute S2 to S4. The random seed is fixed at 42. Timings are for 2 CPU cores.

## Output index (results/)
| File | Content | Report location |
|---|---|---|
| t1_missingness.csv, t1_mcar_check.json | missing-data audit and MCAR check | C6.2, Tables A1-A2 |
| t2_descriptives.csv, t3_station_exposure.csv, t3_kruskal.json | descriptive statistics, exceedance, site differences | C6.6, Table A6 |
| t4_spearman.csv, t5_pm25_by_wd5.csv | correlations, PM2.5 by wind class | C6.6, Table A3 |
| t6_replication_simple.csv, t6b_janfeb_means.csv | replication of the paper's simple averages | Table 1 |
| t7_adjusted_changes.csv, t8_seasonal_changes.csv, boot_*.csv | adjusted changes with bootstrap SE | Table 2, Table A7 |
| t9-t11 | de-weathering CV, normalised levels, Theil-Sen and Mann-Kendall trends | C6.6, C8, Table A4 |
| t12-t18 | forecasting metrics, DM tests, error by station and season, peaks, horizon, SHAP | Table 3, C8, C9 |
| t19-t20 | station correlation, virtual sensors | C6.6, Table A5 |

## Upload to GitHub (optional)
```bash
git init && git add . && git commit -m "COS7049-B CW2 code and results"
git remote add origin https://github.com/<your-username>/cos7049-cw2.git && git push -u origin main
```
Then paste the repository link into Appendix A of the report.
