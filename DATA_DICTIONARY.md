# Data Dictionary: Beijing Multi-Site Air-Quality Data (UCI id 501)

Source: Beijing Municipal Environmental Monitoring Center (pollutants) and China Meteorological Administration (nearest weather station). Period: 2013-03-01 00:00 to 2017-02-28 23:00, hourly. 12 sites × 35,064 hours = 420,768 rows.

## Raw variables
| Column | Type | Unit | Description | Missing % |
|---|---|---|---|---|
| No | int | – | row number (dropped) | 0 |
| year, month, day, hour | int | – | timestamp (local time, UTC+8) | 0 |
| PM2.5 | float | µg/m³ | fine particulate matter (target variable) | 2.08 |
| PM10 | float | µg/m³ | coarse particulate matter | 1.53 |
| SO2 | float | µg/m³ | sulphur dioxide | 2.14 |
| NO2 | float | µg/m³ | nitrogen dioxide | 2.88 |
| CO | float | µg/m³ | carbon monoxide | 4.92 |
| O3 | float | µg/m³ | ozone | 3.16 |
| TEMP | float | °C | air temperature | 0.09 |
| PRES | float | hPa | air pressure | 0.09 |
| DEWP | float | °C | dew-point temperature | 0.10 |
| RAIN | float | mm | hourly precipitation | 0.09 |
| wd | category | – | wind direction, 16 points (N, NNE, ... NNW) | 0.43 |
| WSPM | float | m/s | wind speed | 0.08 |
| station | category | – | one of 12 monitoring sites | 0 |

## Derived variables (code/common.py)
| Column | Definition |
|---|---|
| datetime | timestamp built from year/month/day/hour |
| season | Spring (MAM), Summer (JJA), Autumn (SON), Winter (DJF) |
| season_year | Mar-Feb year, labelled by its March (as in Zhang et al., 2017) |
| region | North (Dingling, Changping, Huairou, Shunyi), Central, South (Tiantan, Wanshouxigong) |
| TEMP_f, PRES_f, DEWP_f, RAIN_f, WSPM_f, wd_f | meteorology gap-filled by linear interpolation / forward-fill, max 3 h |
| WD5 | five wind classes NW, NE, SE, SW, CV (calm/variable if WSPM < 0.5 m/s) |
| CWS | cumulative wind speed: running sum of WSPM while WD5 is unchanged |
| CP | cumulative precipitation: running sum of RAIN over consecutive rainy hours |
| Guokong-11 | the 11 official urban sites (all except Dingling, a background site) |

## Data-quality notes
- PM2.5 is not missing completely at random: missing hours are warmer and more humid (Mann-Whitney p < 1e-19). Targets are never imputed.
- About 8,800 readings sit at a 2-3 µg/m³ detection floor, and one reading is capped at 999 µg/m³, so log-scale models are used.
- Gaps are concentrated in a few station-months (instrument outages); see figures/f01_missingness.png.
