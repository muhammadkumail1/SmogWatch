"""Builds paper/SmogWatch_presentation.pptx from the figures and result tables. Run: python paper/make_slides.py"""
import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
S = json.load(open(RES / "summary.json", encoding="utf-8"))
T = json.load(open(ROOT / "paper" / "findings.json", encoding="utf-8"))
stats = json.load(open(RES / "dataset_stats.json", encoding="utf-8"))
reg = pd.read_csv(RES / "table_regression_test.csv", index_col=0)
clf = pd.read_csv(RES / "table_classification_test.csv", index_col=0)
abl = pd.read_csv(RES / "table_ablation.csv", index_col=0)

INK, INK2, ACCENT, ACCENT2, LIGHT = (RGBColor(0x0b, 0x0b, 0x0b), RGBColor(0x52, 0x51, 0x4e),
                                     RGBColor(0x1c, 0x5c, 0xab), RGBColor(0xb2, 0x3a, 0x1e), RGBColor(0xf4, 0xf8, 0xfd))
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def text(slide, x, y, w, h, content, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, bullets=False):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    items = content if isinstance(content, list) else [content]
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = ("•  " if bullets else "") + item
        run.font.size, run.font.bold, run.font.color.rgb, run.font.name = Pt(size), bold, color, "Calibri"
        p.space_after = Pt(8 if bullets else 2)
    return box


def header(slide, title, number):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, Inches(1.0))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    text(slide, Inches(0.5), Inches(0.18), Inches(11.5), Inches(0.7), title, 30, True, RGBColor(255, 255, 255))
    text(slide, Inches(12.2), Inches(7.0), Inches(1), Inches(0.4), str(number), 12, color=INK2, align=PP_ALIGN.RIGHT)
    text(slide, Inches(0.5), Inches(7.0), Inches(8), Inches(0.4), "Lahore SmogWatch · NO₂ forecasting with Sentinel-5P & GEE",
         11, color=INK2)


def picture(slide, path, x, y, max_w, max_h):
    pic = slide.shapes.add_picture(str(path), x, y)
    ratio = min(max_w / pic.width, max_h / pic.height)
    pic.width, pic.height = int(pic.width * ratio), int(pic.height * ratio)
    pic.left = int(x + (max_w - pic.width) / 2)
    return pic


def table(slide, df, x, y, w, row_h=0.36, font=13, highlight=None):
    rows, cols = df.shape[0] + 1, df.shape[1] + 1
    shape = slide.shapes.add_table(rows, cols, x, y, w, Inches(row_h * rows))
    t = shape.table
    for j, c in enumerate([df.index.name or "Model"] + list(df.columns)):
        cell = t.cell(0, j); cell.text = str(c)
        cell.fill.solid(); cell.fill.fore_color.rgb = ACCENT
        para = cell.text_frame.paragraphs[0]; para.runs[0].font.size = Pt(font); para.runs[0].font.bold = True
        para.runs[0].font.color.rgb = RGBColor(255, 255, 255)
    for i, (idx, r) in enumerate(df.iterrows(), 1):
        for j, v in enumerate([idx] + list(r.values)):
            cell = t.cell(i, j); cell.text = str(v)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xfd, 0xe8, 0xdc) if idx == highlight else (LIGHT if i % 2 else RGBColor(255, 255, 255))
            run = cell.text_frame.paragraphs[0].runs[0]
            run.font.size = Pt(font); run.font.color.rgb = INK; run.font.bold = idx == highlight
    return shape


def slide_fig(title, fig, bullets, n, fig_w=8.2):
    s = prs.slides.add_slide(BLANK); header(s, title, n)
    picture(s, FIG / fig, Inches(0.4), Inches(1.25), Inches(fig_w), Inches(5.6))
    text(s, Inches(0.6 + fig_w), Inches(1.4), Inches(12.6 - fig_w), Inches(5.4), bullets, 17, bullets=True)
    return s


BR, BC = S["best_regression_model"], S["best_classifier"]
n = 1
# 1 title ---------------------------------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH); bg.fill.solid(); bg.fill.fore_color.rgb = ACCENT
bg.line.fill.background()
text(s, Inches(0.8), Inches(1.6), Inches(11.7), Inches(1.5), "Lahore SmogWatch", 54, True, RGBColor(255, 255, 255))
text(s, Inches(0.8), Inches(2.8), Inches(11.7), Inches(1.4),
     "Machine Learning-Based Next-Day NO₂ Forecasting Using Sentinel-5P and Google Earth Engine", 26,
     color=RGBColor(0xcd, 0xe2, 0xfb))
text(s, Inches(0.8), Inches(4.6), Inches(11.7), Inches(1.5), [", ".join(T["authors"]), T["affiliation"],
     "Data Science Course Project"], 18, color=RGBColor(255, 255, 255))

# 2 problem -------------------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Problem & Objectives", n)
text(s, Inches(0.6), Inches(1.3), Inches(6), Inches(5.5), [
    "Lahore is among the most polluted cities in the world; every winter, smog closes schools and fills hospitals.",
    "NO₂ (traffic, industry, brick kilns) is harmful and forms ozone & PM2.5.",
    "Very few ground stations → satellites can fill the gap.",
    "Question: can free satellite + weather data and ML forecast tomorrow's NO₂ and warn of smog days?"], 19, bullets=True)
text(s, Inches(7.0), Inches(1.3), Inches(5.8), Inches(0.5), "Objectives", 22, True, ACCENT)
text(s, Inches(7.0), Inches(1.9), Inches(5.8), Inches(5), [
    "Build a GEE pipeline fusing 4 datasets (2019–2025)",
    "Engineer novel features: upwind fires, stagnation, spatial lag",
    "Compare 6 ML models + 2 baselines (tuned, leakage-free)",
    "Explain the drivers (SHAP) and build an early-warning map"], 18, bullets=True)

# 3 data ----------------------------------------------------------------------------------------
n += 1; s = slide_fig("Study Area & Data (Google Earth Engine)", "fig_study_area.png", [
    "Sentinel-5P TROPOMI → tropospheric NO₂ (target)",
    "ERA5-Land daily → temperature, humidity, wind, rain, radiation",
    "NASA FIRMS → active fires in districts + 8 compass sectors (300 km)",
    "FAO GAUL → 8 district boundaries",
    f"{stats['n_rows']:,} district-days (2019–2025)"], n, 6.4)

# 4 pipeline ------------------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Methodology Pipeline", n)
picture(s, FIG / "fig_pipeline.png", Inches(1.5), Inches(1.2), Inches(10.3), Inches(5.7))

# 5 preprocessing & features --------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Preprocessing & Feature Engineering", n)
text(s, Inches(0.6), Inches(1.3), Inches(6), Inches(0.5), "Preprocessing", 22, True, ACCENT)
text(s, Inches(0.6), Inches(1.9), Inches(6), Inches(5), [
    "Keep NO₂ only if ≥ 25% of district pixels are valid (clouds/fog)",
    f"Gaps ≤ 2 days interpolated ({stats['pct_interp']:.0f}%), longer gaps filled with training-only climatology ({stats['pct_clim']:.0f}%) + flag",
    "Target never filled; unit conversion (mol/m² → µmol/m², K → °C)",
    "StandardScaler fitted inside each training fold (no leakage)",
    "Time split: train 2019–23 · validate 2024 · test 2025"], 16, bullets=True)
text(s, Inches(6.9), Inches(1.3), Inches(6), Inches(0.5), f"{stats['n_features']} features, 3 novel groups", 22, True, ACCENT2)
text(s, Inches(6.9), Inches(1.9), Inches(6), Inches(5), [
    "★ Upwind fire index: Σ fires × max(0, cos(wind-from − sector direction))",
    "★ Stagnation: calm & dry index, stagnant-day run length, days since rain",
    "★ Spatial lag: mean NO₂ of neighbouring districts",
    "NO₂ lags (1–7 d), rolling mean/std, climatology anomaly",
    "Wind speed/direction, RH, diurnal temperature range, calendar, COVID flag"], 16, bullets=True)

# 6-8 EDA ---------------------------------------------------------------------------------------
n += 1; slide_fig("EDA: Where is NO₂ highest?", "fig_no2_seasonal_maps.png", T["slide_eda_where"], n, 8.8)
n += 1; slide_fig("EDA: When? Seasonal cycle & COVID lockdown", "fig_lahore_timeseries.png", T["slide_eda_when"], n, 8.4)
n += 1; slide_fig("EDA: Why? Stagnation & fires", "fig_wind_stagnation.png", T["slide_eda_why"], n, 8.4)

# 9 models --------------------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Models & Hyperparameter Tuning", n)
models = pd.DataFrame({"Regression": ["Persistence, Climatology", "Ridge", "SVR (RBF)", "Random Forest", "XGBoost", "LightGBM", "MLP"],
                       "Classification": ["Persistence", "Logistic Regression", "SVC (RBF)", "Random Forest", "XGBoost", "LightGBM", "MLP"]},
                      index=pd.Index(["Baselines", "Linear", "Kernel", "Bagging", "Boosting", "Boosting", "Neural net"], name="Family"))
table(s, models, Inches(0.6), Inches(1.4), Inches(7.2), 0.5, 15)
text(s, Inches(8.3), Inches(1.4), Inches(4.6), Inches(5), [
    "RandomizedSearchCV (8–30 candidates per model)",
    "4-fold TimeSeriesSplit: always validate on the future",
    "Select on 2024, refit on 2019–24, test once on 2025",
    "Regression: next-day NO₂",
    f"Classification: high-NO₂ day (> {S['high_threshold']:.0f} µmol/m², 75th pct)"], 17, bullets=True)

# 10 regression results -------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Results: Next-Day NO₂ Forecast (2025 test)", n)
rt = reg[["RMSE", "MAE", "R²", "Skill vs persistence (%)"]].rename(columns={"Skill vs persistence (%)": "Skill %"})
rt = rt.apply(lambda col: col.map(lambda v: f"{v:.3f}" if col.name == "R²" else (f"{v:.1f}" if col.name == "Skill %" else f"{v:.2f}")))
rt.index.name = "Model"
table(s, rt, Inches(0.5), Inches(1.3), Inches(6.3), 0.42, 14, highlight=BR)
picture(s, FIG / "fig_lahore_forecast_2025.png", Inches(7.0), Inches(1.3), Inches(6.0), Inches(2.6))
text(s, Inches(7.0), Inches(4.2), Inches(6.0), Inches(2.6), T["slide_regression"], 16, bullets=True)

# 11 classification -----------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Results: High-NO₂ Day Early Warning", n)
ct = clf.map(lambda v: f"{v:.3f}"); ct.index.name = "Model"
table(s, ct, Inches(0.5), Inches(1.3), Inches(6.6), 0.42, 13, highlight=BC)
picture(s, FIG / "fig_roc_confusion.png", Inches(7.2), Inches(1.3), Inches(5.9), Inches(3.0))
text(s, Inches(7.2), Inches(4.5), Inches(5.9), Inches(2.4), T["slide_classification"], 16, bullets=True)

# 12 comparative analysis -----------------------------------------------------------------------
n += 1; slide_fig("Comparative Analysis: season & significance", "fig_rmse_by_season.png", T["slide_comparison"], n, 7.6)

# 13 ablation -----------------------------------------------------------------------------------
n += 1; slide_fig("Do the novel features help? (Ablation)", "fig_ablation.png", T["slide_ablation"], n, 8.2)

# 14 SHAP ---------------------------------------------------------------------------------------
n += 1; slide_fig("Explainability: what drives the forecast? (SHAP)", "fig_shap_summary.png", T["slide_shap"], n, 6.6)

# 15 application --------------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Real-World Application: SmogWatch Early-Warning Map", n)
picture(s, FIG / "fig_forecast_map_peak_day.png", Inches(0.4), Inches(1.2), Inches(12.5), Inches(4.4))
text(s, Inches(0.6), Inches(5.7), Inches(12.2), Inches(1.3), T["slide_application"], 16, bullets=True)

# 16 conclusion ---------------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK); header(s, "Conclusions & Future Work", n)
text(s, Inches(0.6), Inches(1.3), Inches(6.2), Inches(0.5), "Conclusions", 22, True, ACCENT)
text(s, Inches(0.6), Inches(1.9), Inches(6.2), Inches(5), T["slide_conclusions"], 16, bullets=True)
text(s, Inches(7.1), Inches(1.3), Inches(5.8), Inches(0.5), "Future work", 22, True, ACCENT2)
text(s, Inches(7.1), Inches(1.9), Inches(5.8), Inches(5), T["slide_future"], 16, bullets=True)

# 17 thanks -------------------------------------------------------------------------------------
n += 1; s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH); bg.fill.solid(); bg.fill.fore_color.rgb = ACCENT
bg.line.fill.background()
text(s, Inches(0.8), Inches(2.6), Inches(11.7), Inches(1.2), "Thank you! Questions?", 48, True,
     RGBColor(255, 255, 255), PP_ALIGN.CENTER)
text(s, Inches(0.8), Inches(3.9), Inches(11.7), Inches(1.2),
     "Code, data and models: see project folder (notebooks 01–05, app.py)", 20, color=RGBColor(0xcd, 0xe2, 0xfb),
     align=PP_ALIGN.CENTER)

out = ROOT / "paper" / "SmogWatch_presentation.pptx"
prs.save(out)
print("saved", out, "-", n, "slides")
