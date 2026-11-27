"""
Lahore SmogWatch - early-warning dashboard

Run with:   streamlit run app.py

Two modes (sidebar):
  * Live forecast : pulls the latest satellite, weather and fire data from Google
                    Earth Engine and forecasts TOMORROW's NO2 for every district.
                    Needs `earthengine authenticate` once and GEE_PROJECT in src/config.py.
  * 2025 replay   : pick any day of the 2025 test year (offline, no Earth Engine).
"""
import json
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config as C
from src import plotstyle as P

warnings.filterwarnings("ignore", category=DeprecationWarning)   # GAUL 2015 notice from Earth Engine
P.apply()
st.set_page_config(page_title="Lahore SmogWatch", layout="wide")

LIVE_TTL_S = 3 * 3600      # new satellite / GFS data arrives a few times a day


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
@st.cache_data
def load_static():
    pred = pd.read_csv(C.RESULTS / "predictions_test_2025.csv", parse_dates=["date", "target_date"])
    summary = json.load(open(C.RESULTS / "summary.json", encoding="utf-8"))
    gdf = gpd.read_file(C.DATA_RAW / "districts.geojson")
    return pred, summary, gdf


def level(p):
    if p >= 0.7:
        return "HIGH RISK"
    if p >= 0.4:
        return "ELEVATED"
    return "NORMAL"


def draw_map(g, col, title, thr):
    fig, ax = plt.subplots(figsize=(7, 6))
    g.plot(column=col, cmap=P.NO2_SEQ, vmin=0, vmax=max(thr * 2, g[col].max()),
           edgecolor="#0b0b0b", linewidth=0.7, legend=True, ax=ax,
           legend_kwds={"label": "Forecast NO₂ (µmol/m²)"})
    for name, r in g.iterrows():
        pt = r.geometry.representative_point()
        ax.text(pt.x, pt.y, f"{name}\n{r[col]:.0f}", ha="center", fontsize=8)
    ax.set_axis_off()
    ax.set_title(title)
    return fig


def color_warning(v):
    return {"HIGH RISK": "background-color:#f8d0cc", "ELEVATED": "background-color:#fbe7c0"}.get(v, "")


pred, summary, gdf = load_static()
best_reg, best_clf, thr = summary["best_regression_model"], summary["best_classifier"], summary["high_threshold"]

st.sidebar.title("Lahore SmogWatch")
mode = st.sidebar.radio("Mode", ["Live forecast", "2025 replay"])
st.sidebar.caption(f"Forecast model: **{best_reg}**  \nWarning model: **{best_clf}**  \n"
                   f"High-NO₂ threshold: {thr:.0f} µmol/m²")


# ---------------------------------------------------------------------------
# Live mode
# ---------------------------------------------------------------------------
@st.cache_data(ttl=LIVE_TTL_S, show_spinner=False)
def get_live():
    from src import live
    return live.run_live(best_reg=best_reg, best_clf=best_clf)


def live_page():
    if st.sidebar.button("Refresh now"):
        get_live.clear()
    try:
        with st.spinner("Fetching the latest Sentinel-5P, GFS and FIRMS data from Google Earth Engine…"):
            r = get_live()
    except Exception as exc:
        import ee
        if isinstance(exc, ee.EEException) or "earthengine" in type(exc).__module__.lower():
            hint = ("Could not reach Google Earth Engine. Run `earthengine authenticate` once and check "
                    "`GEE_PROJECT` in src/config.py.")
        elif "joblib" in repr(exc) or "decompress" in str(exc) or "pickle" in str(exc).lower():
            hint = ("Could not load the trained models (models/smogwatch_models.joblib). The file may be "
                    "damaged; re-run notebook 04 to recreate it.")
        else:
            hint = "The live forecast failed."
        st.error(f"{hint}\n\nDetails: {type(exc).__name__}: {exc}")
        st.stop()

    now, hist, av = r["now"], r["history"], r["availability"]
    st.title(f"Next-day NO₂ forecast for {r['target']:%A %d %b %Y}")
    st.caption(f"Based on observations up to {r['base']:%d %b %Y} · data fetched "
               f"{r['fetched_at']:%d %b %H:%M} UTC (refreshes every {LIVE_TTL_S // 3600} h)")

    g = gdf.set_index("region").join(now[["forecast", "ens_min", "ens_max", "p_high", "no2_obs"]])
    g["warning"] = g["p_high"].apply(level)

    lhr = g.loc["Lahore"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lahore forecast", f"{lhr.forecast:.0f} µmol/m²",
              f"{lhr.forecast - lhr.no2_obs:+.0f} vs today" if pd.notna(lhr.no2_obs) else None,
              delta_color="inverse")
    m2.metric("Lahore P(high day)", f"{lhr.p_high:.0%}", lhr.warning, delta_color="off")
    m3.metric("Districts at HIGH RISK", f"{(g.warning == 'HIGH RISK').sum()} / {len(g)}")
    m4.metric("Districts ELEVATED", f"{(g.warning == 'ELEVATED').sum()} / {len(g)}")

    c1, c2 = st.columns([3, 2])
    with c1:
        st.pyplot(draw_map(g, "forecast", f"Forecast NO₂ for {r['target']:%d %b %Y}", thr))
    with c2:
        table = pd.DataFrame({
            "Today (obs.)": g["no2_obs"], "Forecast": g["forecast"],
            "Model range": [f"{a:.0f}–{b:.0f}" for a, b in zip(g.ens_min, g.ens_max)],
            "P(high day)": g["p_high"], "Warning": g["warning"],
        }).sort_values("Forecast", ascending=False)
        st.dataframe(table.style.format({"Today (obs.)": "{:.1f}", "Forecast": "{:.1f}", "P(high day)": "{:.0%}"},
                                        na_rep="cloudy")
                     .map(color_warning, subset=["Warning"]), width="stretch")
        st.caption("Model range = lowest and highest forecast of the 6 trained models. "
                   "'cloudy' = no valid satellite pixels today (filled from recent days).")

    st.subheader("Recent weeks: forecast vs. satellite observation")
    district = st.selectbox("District", C.DISTRICTS, index=0)
    h = hist[hist.district == district].set_index("target_date")
    chart = pd.DataFrame({"Observed": h["next_obs"], "Forecast (1 day ahead)": h["forecast"]})
    st.line_chart(chart)
    ok = h.dropna(subset=["next_obs"])
    if len(ok):
        rmse = ((ok.forecast - ok.next_obs) ** 2).mean() ** 0.5
        rmse_p = ((ok.no2_lag1 - ok.next_obs) ** 2).mean() ** 0.5
        st.caption(f"{district}, last {len(ok)} days with an observation: RMSE {rmse:.1f} µmol/m² "
                   f"(persistence {rmse_p:.1f}).")

    with st.expander("Data sources and caveats"):
        st.markdown(f"""
| Input | Final product (used in the research) available until | Near-real-time source used after that |
|---|---|---|
| NO₂ | Sentinel-5P OFFL: **{av['offl']:%d %b}** | Sentinel-5P NRTI: **{av['nrti']:%d %b}** |
| Weather | ERA5-Land: **{av['era5']:%d %b}** | NOAA GFS 0.25° (bias-corrected to ERA5-Land) |
| Fires | NASA FIRMS: **{av['firms']:%d %b}** | same |

* The models were trained on ERA5-Land weather and OFFL NO₂. For the most recent days, GFS weather
  is used instead. It is shifted per district by its mean difference from ERA5-Land over the last
  14 overlapping days. GFS has no surface pressure or solar radiation, so these are filled with
  2019–2025 climatology. Live skill may therefore be a little lower than in the paper.
* NO₂ is the satellite tropospheric column (~13:30 local overpass), not surface concentration.
* Prototype for research use, not an official air-quality warning.
""")
        if len(r["bias"]):
            st.caption("GFS → ERA5-Land correction applied (added to GFS; K for temperatures, m/s for wind):")
            st.dataframe(r["bias"].rename(columns=lambda c: c.replace("_component_of_wind_10m", " wind")
                                          .replace("temperature_2m", "T2m").replace("dewpoint_", "dew "))
                         .round(2), width="stretch")


# ---------------------------------------------------------------------------
# 2025 replay mode (original prototype)
# ---------------------------------------------------------------------------
def replay_page():
    st.title("Lahore SmogWatch: 2025 replay")
    st.caption(f"Sentinel-5P + ERA5-Land + NASA FIRMS via Google Earth Engine · forecast model: **{best_reg}** · "
               f"warning model: **{best_clf}** · high-NO₂ threshold = {thr:.0f} µmol/m²")

    dates = sorted(pred.target_date.dt.date.unique())
    default = pd.Timestamp(summary["peak_test_day"]).date()
    day = st.select_slider("Forecast for day", options=dates, value=default if default in dates else dates[-1])
    today = pred[pred.target_date.dt.date == day].set_index("district")

    g = gdf.set_index("region").join(today[[f"reg_{best_reg}", f"prob_{best_clf}", "target_no2"]])
    g["warning"] = g[f"prob_{best_clf}"].apply(level)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.pyplot(draw_map(g, f"reg_{best_reg}", f"Forecast NO₂ for {day}", thr))
    with c2:
        table = g[[f"reg_{best_reg}", "target_no2", f"prob_{best_clf}", "warning"]].rename(columns={
            f"reg_{best_reg}": "Forecast", "target_no2": "Observed", f"prob_{best_clf}": "P(high day)",
            "warning": "Warning"})
        st.dataframe(table.sort_values("Forecast", ascending=False).style.format(
            {"Forecast": "{:.1f}", "Observed": "{:.1f}", "P(high day)": "{:.0%}"})
            .map(color_warning, subset=["Warning"]), width="stretch")
        st.metric("Districts at HIGH RISK", f"{(g['warning'] == 'HIGH RISK').sum()} / {len(g)}")

    st.subheader("Lahore: forecast vs. observation (2025)")
    lhr = pred[pred.district == "Lahore"].set_index("target_date")[["target_no2", f"reg_{best_reg}"]]
    st.line_chart(lhr.rename(columns={"target_no2": "Observed", f"reg_{best_reg}": "Forecast"}))


live_page() if mode == "Live forecast" else replay_page()
