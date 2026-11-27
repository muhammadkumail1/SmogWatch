# Lahore SmogWatch
### Machine Learning-Based NO₂ Forecasting Using Sentinel-5P and Google Earth Engine

Forecasts **next-day tropospheric NO₂** (regression) and **high-pollution days** (classification) for
8 districts of Lahore and the surrounding Punjab (Pakistan), 2019–2025. All input data comes from
**Google Earth Engine**.

| Dataset | GEE ID | Use |
|---|---|---|
| Sentinel-5P TROPOMI NO₂ (OFFL L3) | `COPERNICUS/S5P/OFFL/L3_NO2` | target + NO₂ history |
| ERA5-Land Daily Aggregated | `ECMWF/ERA5_LAND/DAILY_AGGR` | meteorology |
| NASA FIRMS active fires | `FIRMS` | crop-residue burning (district + 8 compass sectors ≤ 300 km) |
| FAO GAUL 2015 level 2 | `FAO/GAUL/2015/level2` | district boundaries |

## Folder structure
```
DS Project/
├── 01_gee_data_extraction.ipynb      # Earth Engine -> data/raw
├── 02_preprocessing_features.ipynb   # cleaning, missing values, feature engineering
├── 03_eda.ipynb                      # exploratory data analysis (figures/)
├── 04_modeling_tuning.ipynb          # 6 ML models + 2 baselines, hyperparameter tuning
├── 05_evaluation_comparison.ipynb    # metrics, comparison, DM test, ablation, SHAP, maps
├── app.py                            # Streamlit early-warning dashboard (prototype)
├── src/                              # reusable code (config, GEE extraction, features, plot style)
├── data/raw/                         # downloaded GEE data (CSV, GeoJSON, NO2 grids)
├── data/processed/                   # model-ready tables
├── figures/                          # every figure used in the paper and slides
├── results/                          # metric tables (CSV) + summary.json
├── models/                           # trained models (joblib)
└── paper/                            # research paper (PDF + LaTeX) and slides (PPTX)
```

## How to reproduce
```powershell
pip install -r requirements.txt
earthengine authenticate          # one time, sign in with your Google account
```
Set your Earth Engine Cloud project ID in `src/config.py` (`GEE_PROJECT`), then run notebooks 01 → 05 in order.
Notebook 01 caches every month in `data/raw/monthly_cache/`, so it can be re-run safely.

Dashboard:
```powershell
streamlit run app.py
```
* **Live forecast** (default): pulls the latest data from Earth Engine and forecasts *tomorrow's* NO₂ for every
  district (about 15 s per refresh, cached for 3 h). The research products arrive late (OFFL NO₂ about 1 week,
  ERA5-Land about 5–8 days), so the most recent days come from near-real-time sources instead: Sentinel-5P NRTI
  for NO₂, and NOAA GFS for weather, bias-corrected per district against ERA5-Land. See `src/live.py`.
* **2025 replay**: works offline and needs no Earth Engine. Choose any day of the 2025 test year.

## Deliverables
| Requirement | File |
|---|---|
| Code (Jupyter notebooks) | `01_…` to `05_…ipynb`, `src/`, `app.py` |
| Dataset | `data/raw/lahore_smogwatch_raw.csv` (GEE extraction), `data/processed/lahore_smogwatch_features.csv` (model-ready). All sources are public in the [GEE catalog](https://developers.google.com/earth-engine/datasets) |
| Research paper (PDF, IEEE) | `paper/SmogWatch_IEEE_paper.pdf` |
| Paper LaTeX (IEEEtran, for Overleaf) | `paper/SmogWatch_IEEE_paper.tex`: upload it together with the `figures/` folder, keeping both folders side by side |
| Presentation | `paper/SmogWatch_presentation.pptx` (17 slides) |

To regenerate the paper or slides after editing the text in `paper/findings.json` (authors, affiliation, discussion):
```powershell
python paper\render.py
python paper\make_slides.py
```

## Main results (2025 test year, never seen during training)
| Model | RMSE (µmol/m²) | R² | Skill vs persistence |
|---|---|---|---|
| **XGBoost** | **13.27** | **0.726** | **+15.5 %** |
| Random Forest | 13.32 | 0.724 | +15.1 % |
| LightGBM | 13.37 | 0.722 | +14.8 % |
| MLP | 13.60 | 0.712 | +13.3 % |
| SVR | 13.66 | 0.710 | +12.9 % |
| Ridge | 13.94 | 0.698 | +11.2 % |
| Persistence (baseline) | 15.69 | 0.617 | 0 |
| Climatology (baseline) | 16.84 | 0.559 | −7.3 % |

* High-NO₂-day warning: ROC-AUC 0.92–0.93 for all models. MLP gives the best F1 (0.703); LightGBM catches 87.6 % of high days.
* Diebold–Mariano: XGBoost is significantly better than persistence, climatology and Ridge (p < 0.05).
* Ablation: stagnation features help most in the smog season, and the spatial lag improves warning recall. Fire features do not improve NO₂ forecasts, because NO₂ is short-lived.
* COVID-19 lockdown: Lahore NO₂ fell 44 % compared with the same period in 2019.

## Novel contributions
1. **Upwind fire index**: fire counts in 8 compass sectors weighted by alignment with the wind direction.
2. **Stagnation features**: calm and dry index, run length of stagnant days, days since rain.
3. **Spatial lag**: the mean NO₂ of neighbouring districts.
4. Leakage-free time-based evaluation, with skill vs persistence, a Diebold–Mariano test, an ablation study and SHAP.
