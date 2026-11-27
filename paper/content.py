"""
Content of the research paper. Every number in the Results section is read from
the CSV/JSON files written by the notebooks, so the paper always matches the code.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def f(x, d=2):
    return f"{x:.{d}f}"


def build():
    S = json.load(open(RES / "summary.json", encoding="utf-8"))
    reg = pd.read_csv(RES / "table_regression_test.csv", index_col=0)
    clf = pd.read_csv(RES / "table_classification_test.csv", index_col=0)
    tun = pd.read_csv(RES / "table_hyperparameter_tuning.csv")
    abl = pd.read_csv(RES / "table_ablation.csv", index_col=0)
    season = pd.read_csv(RES / "table_rmse_by_season.csv", index_col=0)
    dist = pd.read_csv(RES / "table_rmse_by_district.csv", index_col=0)
    dm = pd.read_csv(RES / "table_diebold_mariano.csv")
    lock = pd.read_csv(RES / "table_lockdown_effect.csv", index_col=0)
    bydist = pd.read_csv(RES / "table_no2_by_district.csv", index_col=0)
    shap_imp = pd.read_csv(RES / "table_shap_importance.csv", index_col=0)
    firecorr = pd.read_csv(RES / "table_fire_correlation_OctNov.csv", index_col=0)
    stats = json.load(open(RES / "dataset_stats.json", encoding="utf-8"))
    T = json.load(open(ROOT / "paper" / "findings.json", encoding="utf-8"))   # narrative written after results

    BR, BC = S["best_regression_model"], S["best_classifier"]
    br, pe, bc = reg.loc[BR], reg.loc["Persistence"], clf.loc[BC]
    thr = S["high_threshold"]

    title = "Lahore SmogWatch: Machine Learning-Based Next-Day NO₂ Forecasting Using Sentinel-5P and Google Earth Engine"
    authors = [{"name": n} for n in T["authors"]]
    affiliation = T["affiliation"]

    abstract = (
        "Lahore, Pakistan, is regularly ranked among the most polluted cities in the world, yet its ground-based "
        "air-quality network is sparse. We present SmogWatch, an end-to-end and fully reproducible pipeline that uses "
        "Google Earth Engine (GEE) to fuse Sentinel-5P TROPOMI tropospheric NO₂, ERA5-Land daily meteorology, NASA "
        "FIRMS active-fire detections and FAO GAUL district boundaries for eight districts of Lahore and the surrounding "
        f"Punjab from 2019 to 2025 ({stats['n_rows']:,} district-days). We frame two tasks: next-day NO₂ regression and "
        f"early warning of high-NO₂ days (above the 75th percentile, {thr:.1f} µmol/m²). We engineer three groups of "
        "domain features: an upwind fire index that weights fires in eight compass sectors by their alignment with the "
        "wind, air-stagnation indicators, and a spatial lag of neighbouring districts. Six machine-learning models (Ridge, "
        "SVR, Random Forest, XGBoost, LightGBM and MLP) and two baselines are tuned with time-series cross-validation and "
        f"evaluated on the unseen 2025 year. {BR} achieves the lowest error (RMSE {f(br['RMSE'])} µmol/m², "
        f"R² {f(br['R²'])}), a {f(br['Skill vs persistence (%)'], 1)}% skill gain over persistence that is statistically "
        f"significant under the Diebold–Mariano test, while {BC} detects high-NO₂ days with F1 = {f(bc['F1'])} and "
        f"recall = {f(bc['Recall'])}. " + T["abstract_tail"]
    )
    keywords = ("Air quality forecasting, NO₂, Sentinel-5P TROPOMI, Google Earth Engine, ERA5-Land, crop-residue "
                "burning, machine learning, remote sensing, Lahore smog")

    body = []
    H1 = lambda t: body.append(("h1", t))
    H2 = lambda t: body.append(("h2", t))
    P = lambda t: body.append(("p", t))
    B = lambda items: body.append(("bullets", items))
    FIG = lambda path, cap: body.append(("fig", path, cap))
    TAB = lambda cap, header, rows, widths=None, key=None: body.append(("table", cap, header, rows, widths, key))
    EQ = lambda txt, tex, n: body.append(("eq", txt, tex, n))

    # ------------------------------------------------------------------ I
    H1("Introduction")
    P("Every winter, a dense smog settles over Lahore and the surrounding districts of Punjab. Schools are closed, "
      "flights are delayed and hospitals report surges in respiratory illness. Nitrogen dioxide (NO₂), emitted mainly "
      "by road traffic, brick kilns, industry and power generation, is both a harmful pollutant itself and a precursor "
      "of ozone and secondary particulate matter [15]. The World Health Organization lowered its annual NO₂ guideline "
      "to 10 µg/m³ in 2021 [15], a level far below what Lahore experiences.")
    P("Ground monitoring in Punjab is limited to a handful of stations, many with long data gaps. Satellites offer "
      "an alternative: the TROPOMI instrument on Sentinel-5P measures the tropospheric NO₂ column daily at about "
      "5.5 × 3.5 km resolution [1], and Google Earth Engine (GEE) [4] makes these data, together with reanalysis "
      "meteorology and fire detections, available for analysis without downloading terabytes of files.")
    P("Forecasting NO₂ one day ahead is useful because it gives authorities time to act: restricting traffic, "
      "pausing brick kilns or issuing health advisories. The task is difficult, however, because NO₂ depends on "
      "emissions, on weather that traps or disperses pollution, and on episodic crop-residue burning across the "
      "Indo-Pakistani Punjab in October–November [14].")
    P("<b>Research problem.</b> Can freely available satellite and reanalysis data, combined in GEE and modelled with "
      "machine learning, forecast next-day district-level NO₂ and warn of high-pollution days over Lahore better than "
      "simple baselines? Which physical drivers matter most?")
    P("<b>Objectives and contributions.</b>")
    B(["An automated GEE pipeline fusing four datasets for 8 districts, 2019–2025 (fully reproducible, open code).",
       "Three novel feature groups: an <b>upwind fire index</b>, <b>air-stagnation indicators</b> and a "
       "<b>spatial lag</b> of neighbouring districts.",
       "A leakage-free comparison of six ML models and two baselines using time-series cross-validation, skill "
       "scores, Diebold–Mariano significance tests, an ablation study and SHAP explanations.",
       "A prototype district-level early-warning dashboard, demonstrating real-world use."])

    # ------------------------------------------------------------------ II
    H1("Related Work")
    P("Satellite NO₂ has been used to monitor emissions and their changes, most famously the sharp NO₂ decline in "
      "China after the COVID-19 lockdown [16]. Machine learning has been applied to estimate surface NO₂ from TROPOMI "
      "columns and meteorology, e.g. with random forests and gradient boosting over Germany [17]. Tree ensembles such "
      "as Random Forest [8], XGBoost [6] and LightGBM [7] are strong on tabular environmental data, and SHAP [9] has "
      "become the standard way to interpret them. For South Asia, studies have documented the large contribution of "
      "agricultural fires to regional pollution [14], but few works forecast NO₂ for Lahore and fewer still encode "
      "<i>where</i> fires are relative to the wind. Most prior work also evaluates models with random train/test splits, "
      "which leaks future information in time-series problems. Our work addresses these gaps.")

    # ------------------------------------------------------------------ III
    H1("Study Area and Data")
    P(f"The study area covers eight districts of Punjab, Pakistan (@fig:fig_study_area): Lahore, Kasur, Sheikhupura, Gujranwala, "
      f"Sialkot, Narowal, Faisalabad and Okara, with a combined population of more than 30 million. All data were "
      f"accessed through the GEE Python API [4] for 1 January 2019 to 31 December 2025 "
      f"({stats['n_days']:,} days × 8 districts = {stats['n_rows']:,} district-days). @tab:data summarises the sources.")
    FIG("figures/fig_study_area.png", "Study area: eight districts coloured by 2019–2025 mean tropospheric NO₂, and the "
        "eight 45° compass sectors (radius 300 km around Lahore) used to compute the upwind fire index.")
    TAB("Datasets accessed through Google Earth Engine",
        ["Dataset", "GEE collection", "Resolution", "Variables used"],
        [["Sentinel-5P TROPOMI [1]", "COPERNICUS/S5P/ OFFL/L3_NO2", "~1.1 km, daily", "Tropospheric NO₂ column (target)"],
         ["ERA5-Land [2]", "ECMWF/ERA5_LAND/ DAILY_AGGR", "~11 km, daily", "T (mean/min/max), dew point, u/v wind, pressure, rain, solar radiation"],
         ["NASA FIRMS [3]", "FIRMS", "1 km, daily", "Active-fire pixels (district, 8 sectors)"],
         ["FAO GAUL [5]", "FAO/GAUL/2015/ level2", "Vector", "District boundaries"]],
        [0.22, 0.26, 0.17, 0.35], "data")
    P("For every day and district, a stacked multi-band image (31 days × 10 variables per month) was reduced with "
      "<i>reduceRegions</i> to the district mean and valid-pixel count. Stacking days as bands reduced the number of "
      "GEE requests from about 5,000 to 84 and avoided the platform's concurrency limit. Fire pixels were counted "
      "inside each district and inside eight 45° sectors within 300 km of Lahore, which reach Indian Punjab, Haryana "
      "and the rice-wheat belt of Pakistani Punjab.")

    # ------------------------------------------------------------------ IV
    H1("Methodology")
    FIG("figures/fig_pipeline.png", "SmogWatch pipeline: GEE extraction, preprocessing and feature engineering, "
        "time-based model development, evaluation and the early-warning application.")
    H2("Preprocessing and missing values")
    P(f"NO₂ was converted from mol/m² to µmol/m². Clouds and winter fog leave gaps, so a district-day was accepted "
      f"only if at least 25% of its pixels held valid retrievals; this kept {stats['pct_observed']:.1f}% of "
      f"district-days. For <i>input features</i>, gaps of at most two days were linearly interpolated "
      f"({stats['pct_interp']:.1f}%) and longer gaps were filled with a district day-of-year climatology computed from "
      f"training years only ({stats['pct_clim']:.1f}%), with a binary flag marking filled values. The <i>target</i> "
      "was never filled: rows whose next-day observation was missing were dropped. ERA5-Land units were converted "
      "(K→°C, Pa→hPa, m→mm, J→MJ). Inputs to distance- and gradient-based models (Ridge, SVR, MLP, logistic "
      "regression) were standardised with a StandardScaler fitted inside each training fold.")
    H2("Feature engineering")
    P("All features use only information available on day <i>t</i> to forecast day <i>t</i>+1. Besides NO₂ lags "
      "(1, 2, 3, 7 days), 3- and 7-day rolling statistics, the climatological anomaly and standard meteorology "
      "(wind speed and direction from u/v components, relative humidity by the Magnus formula, diurnal temperature "
      "range), we propose three groups of domain features:")
    P("<b>Upwind fire index (UFI).</b> Smoke only reaches Lahore if fires lie upwind. For wind blowing from direction "
      "θ and fire count F<sub>s</sub> in a sector centred at bearing β<sub>s</sub>:")
    EQ("UFI = Σ<sub>s</sub> F<sub>s</sub> · max(0, cos(θ − β<sub>s</sub>))",
       r"\mathrm{UFI}=\sum_{s=1}^{8} F_s \max\left(0,\cos(\theta-\beta_s)\right)", 1)
    P("so a sector exactly upwind receives weight 1 and sectors 90° or more away receive 0. We also use log(1+UFI) "
      "and its 3-day sum.")
    P("<b>Air-stagnation features.</b> Following the classic air-stagnation definition [12], a day is stagnant when "
      "10 m wind < 3.2 m/s and precipitation < 1 mm. We add a continuous stagnation index SI = dry/(wind speed + 0.5), "
      "the run length of consecutive stagnant days and the number of days since rain.")
    P("<b>Spatial lag.</b> The mean NO₂ of the other seven districts on day <i>t</i>, capturing regional pollution "
      "transport and shared synoptic conditions.")
    P("Calendar features (cyclical day-of-year, weekend, smog season Oct–Jan, COVID-19 lockdown flag) and one-hot "
      f"district indicators complete the set of {stats['n_features']} inputs.")
    H2("Targets and data split")
    P(f"The regression target is the observed NO₂ on day <i>t</i>+1. The classification target is 1 if that value "
      f"exceeds the 75th percentile of the training targets ({thr:.1f} µmol/m²). Data were split by time, never "
      f"randomly: training 2019–2023 ({stats['n_train']:,} rows), validation 2024 ({stats['n_val']:,}) and test 2025 "
      f"({stats['n_test']:,}).")
    H2("Models and hyperparameter tuning")
    P("We compare two baselines, <i>persistence</i> (tomorrow = today) and <i>climatology</i>, with six ML models "
      "from four families: Ridge/Logistic regression (linear), SVR/SVC with an RBF kernel (kernel), Random Forest [8] "
      "(bagging), XGBoost [6] and LightGBM [7] (boosting), and a multi-layer perceptron (neural network), implemented "
      "with scikit-learn [13]. Hyperparameters were tuned with RandomizedSearchCV (8–30 candidates per model) using "
      "4-fold <i>TimeSeriesSplit</i> on 2019–2023, so each fold validates on data later than its training data. "
      "The tuned model was scored on 2024, refitted on 2019–2024 and evaluated <b>once</b> on 2025.")
    H2("Evaluation metrics")
    P("For regression we report RMSE, MAE, R², MAPE and the skill score relative to persistence, "
      "SS = 1 − RMSE<sub>model</sub>/RMSE<sub>persistence</sub>. For classification we report accuracy, precision, "
      "recall, F1 and ROC-AUC. Recall is emphasised because a missed smog day is costlier than a false alarm. "
      "Differences between models were tested with the Diebold–Mariano test [10] with the Harvey–Leybourne–Newbold "
      "small-sample correction [11] on daily mean squared errors.")

    # ------------------------------------------------------------------ V
    H1("Exploratory Data Analysis")
    top = bydist.index[0]
    P(f"@tab:stats lists summary statistics of the main variables. NO₂ is right-skewed (skewness "
      f"{stats['skew']:.2f}). {top} has by far the highest mean NO₂ ({bydist.loc[top, 'mean']:.1f} µmol/m²), "
      f"{bydist.loc[top, 'mean'] / bydist['mean'].iloc[-1]:.1f} times that of {bydist.index[-1]} "
      f"({bydist['mean'].iloc[-1]:.1f}). The satellite maps (@fig:fig_no2_seasonal_maps) show a persistent hotspot over Lahore–Sheikhupura "
      "and a second one over Faisalabad, both intensifying in the smog season.")
    st = pd.read_csv(RES / "table_summary_statistics.csv", index_col=0)
    TAB("Summary statistics (2019–2025, all districts)", ["Variable", "Mean", "Std", "Min", "Median", "Max"],
        [[i, f(r["mean"], 1), f(r["std"], 1), f(r["min"], 1), f(r["50%"], 1), f(r["max"], 1)] for i, r in st.iterrows()],
        [0.36, 0.12, 0.12, 0.12, 0.14, 0.14], "stats")
    FIG("figures/fig_no2_seasonal_maps.png", "Mean Sentinel-5P tropospheric NO₂ (2019–2025) by season, computed in GEE.")
    FIG("figures/fig_lahore_timeseries.png", "Daily NO₂ over Lahore with 30-day rolling mean; grey band = COVID-19 lockdown.")
    P(T["eda_seasonal"])
    FIG("figures/fig_district_month_heatmap.png", "District × month mean NO₂ (µmol/m²).")
    lk = lock.loc["Lahore"]
    P(f"<b>COVID-19 natural experiment.</b> During the national lockdown (23 Mar–9 May), Lahore's mean NO₂ fell from "
      f"{lk['2019']:.1f} (2019) to {lk['2020']:.1f} µmol/m² (2020), a {abs(lk['change_2020_vs_2019_%']):.0f}% drop, "
      f"and recovered to {lk['2021']:.1f} in 2021. Across districts the decline ranged from "
      f"{abs(lock['change_2020_vs_2019_%']).min():.0f}% to {abs(lock['change_2020_vs_2019_%']).max():.0f}%, confirming "
      "that traffic and industrial emissions dominate the urban signal.")
    FIG("figures/fig_wind_stagnation.png", "Mean NO₂ versus wind speed (left) and versus the number of consecutive "
        "stagnant (calm and dry) days (right).")
    P(T["eda_meteo"])
    FIG("figures/fig_fires_vs_no2_monthly.png", "Monthly mean fire pixels within 300 km (top) and study-area NO₂ (bottom).")
    P(T["eda_fire"])
    FIG("figures/fig_correlation_matrix.png", "Spearman correlation matrix of key features and the target.")

    # ------------------------------------------------------------------ VI
    H1("Results and Comparative Analysis")
    H2("Hyperparameter tuning")
    tr = tun[tun.task == "reg"].set_index("model")
    tc = tun[tun.task == "clf"].set_index("model")
    TAB("Hyperparameter tuning (TimeSeriesSplit CV on 2019–2023; validation = 2024)",
        ["Model", "CV RMSE", "Val RMSE", "CV F1", "Val F1", "Time (s)"],
        [[label, f(tr.loc[m, "cv_score"]), f(tr.loc[m, "val_score"]),
          f(tc.loc[mc, "cv_score"]), f(tc.loc[mc, "val_score"]),
          f(tr.loc[m, "seconds"] + tc.loc[mc, "seconds"], 0)]
         for label, m, mc in [("Ridge / LogReg", "Ridge", "Logistic Regression"), ("SVR / SVC", "SVR", "SVC"),
                              ("Random Forest", "Random Forest", "Random Forest"), ("XGBoost", "XGBoost", "XGBoost"),
                              ("LightGBM", "LightGBM", "LightGBM"), ("MLP", "MLP", "MLP")]],
        [0.26, 0.15, 0.15, 0.14, 0.14, 0.16], "tuning")
    P(T["tuning"])
    H2("Next-day NO₂ regression")
    TAB("Regression performance on the 2025 test year",
        ["Model", "RMSE", "MAE", "R²", "MAPE %", "Skill %"],
        [[m, f(r["RMSE"]), f(r["MAE"]), f(r["R²"], 3), f(r["MAPE (%)"], 1), f(r["Skill vs persistence (%)"], 1)]
         for m, r in reg.iterrows()], [0.26, 0.13, 0.13, 0.13, 0.15, 0.15], "reg")
    P(T["regression"])
    FIG("figures/fig_model_rmse.png", "Test RMSE of all models (2025).")
    FIG("figures/fig_lahore_forecast_2025.png", f"Lahore 2025: observed NO₂, {BR} forecast and persistence.")
    FIG("figures/fig_scatter_pred_obs.png", f"Predicted versus observed next-day NO₂ for {BR} and persistence.")
    H2("High-NO₂ day early warning")
    TAB("Classification performance on the 2025 test year",
        ["Model", "Acc.", "Prec.", "Recall", "F1", "AUC"],
        [[m, f(r["Accuracy"], 3), f(r["Precision"], 3), f(r["Recall"], 3), f(r["F1"], 3), f(r["ROC-AUC"], 3)]
         for m, r in clf.iterrows()], [0.3, 0.14, 0.14, 0.14, 0.14, 0.14], "clf")
    P(T["classification"])
    FIG("figures/fig_roc_confusion.png", f"ROC curves of all classifiers and confusion matrix of {BC} (2025).")
    H2("Seasonal and district analysis")
    TAB("RMSE by season (µmol/m²)", ["Model", "Smog season (Oct–Jan)", "Rest of year"],
        [[m, f(r.iloc[0]), f(r.iloc[1])] for m, r in season.iterrows()], [0.4, 0.3, 0.3], "season")
    P(T["season"])
    TAB(f"Per-district errors of {BR} (µmol/m²)", ["District", "Mean NO₂", f"RMSE {BR}", "RMSE Persist.", "nRMSE %"],
        [[d, f(r["Mean NO₂"], 1), f(r[BR]), f(r["Persistence"]), f(r["nRMSE (%)"], 1)] for d, r in dist.iterrows()],
        [0.24, 0.18, 0.2, 0.2, 0.18], "district")
    P(T["district"])
    H2("Statistical significance")
    TAB("Diebold–Mariano tests (daily MSE, 2025)", ["Comparison", "DM stat.", "p-value", "Sig."],
        [[r["Comparison"], f(r["DM statistic"]), ("<0.001" if r["p-value"] < 0.001 else f"{r['p-value']:.3f}"), r["Significant (p<0.05)"]] for _, r in dm.iterrows()],
        [0.46, 0.18, 0.2, 0.16], "dm")
    P(T["dm"])
    H2("Ablation study of the proposed features")
    TAB("Ablation study (mean ± s.d. over 5 seeds, 2025 test)", ["Configuration", "RMSE", "RMSE smog", "F1", "Recall"],
        [[i, f"{r['RMSE']:.2f}±{r['RMSE_sd']:.2f}", f(r["RMSE_smog"]), f"{r['F1']:.3f}±{r['F1_sd']:.3f}", f(r["Recall"], 3)]
         for i, r in abl.iterrows()], [0.38, 0.17, 0.13, 0.19, 0.13], "ablation")
    FIG("figures/fig_ablation.png", "Ablation: effect of adding each proposed feature group.")
    P(T["ablation"])
    H2("Model explainability (SHAP)")
    FIG("figures/fig_shap_summary.png", "SHAP summary of the tree model on the 2025 test set: each dot is a district-day; "
        "colour = feature value, position = effect on the forecast.")
    P(T["shap"])
    H2("Real-world application: SmogWatch early-warning maps")
    FIG("figures/fig_forecast_map_peak_day.png", f"Forecast for the most polluted test day ({S['peak_test_day']}): "
        f"observed NO₂, {BR} forecast issued one day earlier, and probability of a high-NO₂ day.")
    P(T["application"])

    # ------------------------------------------------------------------ VII
    H1("Discussion")
    for para in T["discussion"]:
        P(para)
    H1("Conclusion and Future Work")
    for para in T["conclusion"]:
        P(para)
    P("<b>Code and data availability.</b> All notebooks, source code, the extracted dataset (CSV) and the trained "
      "models are provided with this paper; every dataset is openly available in the Google Earth Engine catalog.")

    references = [
        "J. P. Veefkind <i>et al.</i>, “TROPOMI on the ESA Sentinel-5 Precursor: A GMES mission for global observations "
        "of the atmospheric composition for climate, air quality and ozone layer applications,” <i>Remote Sens. Environ.</i>, "
        "vol. 120, pp. 70–83, 2012.",
        "J. Muñoz-Sabater <i>et al.</i>, “ERA5-Land: A state-of-the-art global reanalysis dataset for land applications,” "
        "<i>Earth Syst. Sci. Data</i>, vol. 13, no. 9, pp. 4349–4383, 2021.",
        "L. Giglio, W. Schroeder, and C. O. Justice, “The collection 6 MODIS active fire detection algorithm and fire "
        "products,” <i>Remote Sens. Environ.</i>, vol. 178, pp. 31–41, 2016.",
        "N. Gorelick, M. Hancher, M. Dixon, S. Ilyushchenko, D. Thau, and R. Moore, “Google Earth Engine: Planetary-scale "
        "geospatial analysis for everyone,” <i>Remote Sens. Environ.</i>, vol. 202, pp. 18–27, 2017.",
        "Food and Agriculture Organization of the United Nations, “Global Administrative Unit Layers (GAUL) 2015,” "
        "FAO, Rome, Italy, 2015. [Online]. Available: https://developers.google.com/earth-engine/datasets/catalog/FAO_GAUL_2015_level2",
        "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in <i>Proc. 22nd ACM SIGKDD Int. Conf. "
        "Knowl. Discov. Data Min.</i>, 2016, pp. 785–794.",
        "G. Ke <i>et al.</i>, “LightGBM: A highly efficient gradient boosting decision tree,” in <i>Adv. Neural Inf. "
        "Process. Syst.</i>, vol. 30, 2017, pp. 3146–3154.",
        "L. Breiman, “Random forests,” <i>Mach. Learn.</i>, vol. 45, no. 1, pp. 5–32, 2001.",
        "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in <i>Adv. Neural Inf. "
        "Process. Syst.</i>, vol. 30, 2017, pp. 4765–4774.",
        "F. X. Diebold and R. S. Mariano, “Comparing predictive accuracy,” <i>J. Bus. Econ. Statist.</i>, vol. 13, no. 3, "
        "pp. 253–263, 1995.",
        "D. Harvey, S. Leybourne, and P. Newbold, “Testing the equality of prediction mean squared errors,” <i>Int. J. "
        "Forecast.</i>, vol. 13, no. 2, pp. 281–291, 1997.",
        "J. X. L. Wang and J. K. Angell, “Air stagnation climatology for the United States (1948–1998),” NOAA Air "
        "Resources Laboratory, Silver Spring, MD, USA, ATLAS No. 1, 1999.",
        "F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>J. Mach. Learn. Res.</i>, vol. 12, "
        "pp. 2825–2830, 2011.",
        "K. P. Vadrevu <i>et al.</i>, “Trends in vegetation fires in South and Southeast Asian countries,” <i>Sci. Rep.</i>, "
        "vol. 9, Art. no. 7422, 2019.",
        "World Health Organization, <i>WHO Global Air Quality Guidelines: Particulate Matter (PM2.5 and PM10), Ozone, "
        "Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide</i>. Geneva, Switzerland: WHO, 2021.",
        "F. Liu <i>et al.</i>, “Abrupt decline in tropospheric nitrogen dioxide over China after the outbreak of "
        "COVID-19,” <i>Sci. Adv.</i>, vol. 6, no. 28, Art. no. eabc2992, 2020.",
        "K. L. Chan, E. Khorsandi, S. Liu, F. Baier, and P. Valks, “Estimation of surface NO₂ concentrations over Germany "
        "from TROPOMI satellite observations using a machine learning method,” <i>Remote Sens.</i>, vol. 13, no. 5, "
        "Art. no. 969, 2021.",
    ]
    return {"title": title, "authors": authors, "affiliation": affiliation, "abstract": abstract,
            "keywords": keywords, "body": body, "references": references}
