"""
Lahore SmogWatch - live (near-real-time) forecast.

The research dataset uses the "final" products, which arrive with a delay:
Sentinel-5P OFFL NO2 about 1 week late, ERA5-Land weather about 5-8 days late.
To forecast TOMORROW we fill the most recent days with near-real-time sources
that are also in Google Earth Engine:

  * NO2      : Sentinel-5P NRTI (available a few hours after the overpass)
  * weather  : NOAA GFS 0.25 deg (00 UTC run, hours 1-24 = that UTC day),
               bias-corrected per district against ERA5-Land over the days
               where both exist (GFS is ~10 degC drier in dew point over Punjab)
  * fires    : NASA FIRMS (already near-real-time)

GFS has no surface pressure / solar radiation band, so these two are filled
with the district's day-of-year climatology from the 2019-2025 record.

Main entry point: run_live() -> dict with the forecast and the recent history.
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import ee
import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import features as F
from . import gee_extract as G

S5P_NRTI = "COPERNICUS/S5P/NRTI/L3_NO2"
GFS = "NOAA/GFS0P25"
HISTORY_DAYS = 70          # >= 60 so 'days since rain' and 7-day stats are fully warmed up
WARMUP_DAYS = 10           # first days of the window are not shown as hindcasts
BIAS_DAYS = 14             # overlap days used for the GFS -> ERA5-Land bias correction
CACHE = C.DATA_RAW / "live_cache"

# ERA5 band -> (GFS band, daily aggregation); temperatures are converted degC -> K
GFS_MAP = {
    "temperature_2m": ("temperature_2m_above_ground", "mean"),
    "temperature_2m_min": ("temperature_2m_above_ground", "min"),
    "temperature_2m_max": ("temperature_2m_above_ground", "max"),
    "dewpoint_temperature_2m": ("dew_point_temperature_2m_above_ground", "mean"),
    "u_component_of_wind_10m": ("u_component_of_wind_10m_above_ground", "mean"),
    "v_component_of_wind_10m": ("v_component_of_wind_10m_above_ground", "mean"),
}
BIAS_BANDS = list(GFS_MAP)                  # additive bias correction for these
CLIM_BANDS = ["surface_pressure", "surface_solar_radiation_downwards_sum"]   # not in GFS


_ee_ready = False


def init_ee():
    global _ee_ready
    if not _ee_ready:
        ee.Initialize(project=C.GEE_PROJECT)
        _ee_ready = True


# ---------------------------------------------------------------------------
# What is available right now?
# ---------------------------------------------------------------------------
def _last_day(collection_id, lookback_days=40):
    pt = ee.Geometry.Point(C.CENTER_LON, C.CENTER_LAT)
    now = ee.Date(dt.datetime.utcnow().strftime("%Y-%m-%d")).advance(1, "day")
    ms = (ee.ImageCollection(collection_id).filterBounds(pt)
          .filterDate(now.advance(-lookback_days, "day"), now)
          .aggregate_max("system:time_start").getInfo())
    return pd.Timestamp(ms, unit="ms").normalize()


def availability():
    """Last day available in each source (UTC dates)."""
    with ThreadPoolExecutor(4) as pool:
        futs = {k: pool.submit(_last_day, cid) for k, cid in
                {"offl": C.S5P_NO2, "nrti": S5P_NRTI, "era5": C.ERA5_LAND, "firms": C.FIRMS}.items()}
        return {k: f.result() for k, f in futs.items()}


# ---------------------------------------------------------------------------
# Near-real-time daily images (same band names as the research pipeline)
# ---------------------------------------------------------------------------
def gfs_daily(day):
    """GFS daily aggregate for one UTC day, in ERA5-Land band names and units.

    Uses the 00 UTC run of that day (forecast hours 1-24); if it is not in
    Earth Engine yet, the previous day's run (hours 25-48) covers the same hours.
    """
    start = ee.Date(day)
    base = ee.ImageCollection(GFS).filterDate(start.advance(-1, "day"), start.advance(1, "day"))
    today_run = (base.filter(ee.Filter.eq("creation_time", start.millis()))
                     .filter(ee.Filter.rangeContains("forecast_hours", 1, 24)))
    prev_run = (base.filter(ee.Filter.eq("creation_time", start.advance(-1, "day").millis()))
                    .filter(ee.Filter.rangeContains("forecast_hours", 25, 48)))
    col = ee.ImageCollection(ee.Algorithms.If(today_run.size().gte(24), today_run, prev_run))

    imgs = {}
    for era5_band, (gfs_band, how) in GFS_MAP.items():
        s = col.select(gfs_band)
        img = {"mean": s.mean(), "min": s.min(), "max": s.max()}[how]
        if "temperature" in era5_band:
            img = img.add(273.15)
        imgs[era5_band] = img.rename(era5_band)
    masked = ee.Image.constant(0).updateMask(0)
    imgs["surface_pressure"] = masked.rename("surface_pressure")
    # precipitation_rate (kg m-2 s-1 = mm/s) -> daily total in metres, like ERA5-Land
    imgs["total_precipitation_sum"] = (col.select("precipitation_rate").mean()
                                       .multiply(86400 / 1000).rename("total_precipitation_sum"))
    imgs["surface_solar_radiation_downwards_sum"] = masked.rename("surface_solar_radiation_downwards_sum")
    empty = ee.Image.constant([0] * len(C.ERA5_BANDS)).rename(C.ERA5_BANDS).updateMask(0)
    full = ee.Image.cat([imgs[b] for b in C.ERA5_BANDS])
    return ee.Image(ee.Algorithms.If(col.size().gt(0), full, empty)).toFloat()


def make_image_fn(offl_last, era5_last):
    """Per-day choice of source: final product when it exists, else near-real-time."""
    def image_fn(day):
        d = pd.Timestamp(day)
        no2_src = C.S5P_NO2 if d < offl_last else S5P_NRTI      # last OFFL day may be incomplete
        no2 = G._daily_or_empty(ee.ImageCollection(no2_src), day, [C.S5P_BAND]).rename("no2")
        if d <= era5_last:
            met = G._daily_or_empty(ee.ImageCollection(C.ERA5_LAND), day, C.ERA5_BANDS)
        else:
            met = gfs_daily(day)
        return no2.addBands(met)
    return image_fn


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def _chunks(start, end, size=31):
    """[start, end] inclusive -> list of (chunk_start, chunk_end_exclusive)."""
    out, a = [], pd.Timestamp(start)
    end_excl = pd.Timestamp(end) + pd.Timedelta(days=1)
    while a < end_excl:
        b = min(a + pd.Timedelta(days=size), end_excl)
        out.append((a, b))
        a = b
    return out


def _fetch_chunk(a, b, districts, fire_regions, image_fn, final):
    """Download one chunk; chunks made only of final products are cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"{a:%Y%m%d}_{b:%Y%m%d}"
    met_f, fire_f = CACHE / f"met_{tag}.csv", CACHE / f"fire_{tag}.csv"
    if final and met_f.exists() and fire_f.exists():
        return pd.read_csv(met_f), pd.read_csv(fire_f)
    met, fire = G._month_tables(a, b, districts, fire_regions, image_fn=image_fn)
    if final:
        met.to_csv(met_f, index=False)
        fire.to_csv(fire_f, index=False)
    return met, fire


def _gfs_overlap(days, districts):
    """GFS district means on days that also have ERA5-Land (for the bias correction)."""
    img = G._stack_days(days, gfs_daily)
    fc = img.reduceRegions(collection=districts, reducer=ee.Reducer.mean(), scale=11132, tileScale=4)
    rows = []
    for p in (f["properties"] for f in G._strip(fc).getInfo()["features"]):
        for d in days:
            key = d.replace("-", "")
            rows.append({"date": d, "district": p["region"],
                         **{b: p.get(f"{b}__{key}") for b in BIAS_BANDS}})
    return pd.DataFrame(rows)


def _assemble_raw(met_df, fire_df):
    """Same layout as data/raw/lahore_smogwatch_raw.csv (see notebook 01)."""
    keep = ["date", "region", "no2_mean", "no2_count", "ones_count"] + [b + "_mean" for b in C.ERA5_BANDS]
    met = met_df[keep].copy()
    met.columns = [c[:-5] if c.endswith("_mean") else c for c in met.columns]
    met = met.rename(columns={"no2_count": "no2_pixels", "ones_count": "total_pixels", "region": "district"})

    fire_wide = fire_df.pivot_table(index="date", columns="region", values="count", aggfunc="sum").fillna(0)
    fire_in = (fire_wide[[d for d in C.DISTRICTS if d in fire_wide.columns]].reset_index()
               .melt(id_vars="date", var_name="district", value_name="fires_in_district"))
    sectors = fire_wide[[c for c in fire_wide.columns if c.startswith("sector_")]].add_prefix("fire_").reset_index()
    raw = (met.merge(fire_in, on=["date", "district"], how="left")
              .merge(sectors, on="date", how="left"))
    for s in C.SECTORS:
        raw[f"fire_sector_{s}"] = raw.get(f"fire_sector_{s}", 0)
    raw["date"] = pd.to_datetime(raw["date"])
    return raw.sort_values(["district", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Climatologies from the research dataset
# ---------------------------------------------------------------------------
def _climatologies():
    hist = pd.read_csv(C.DATA_RAW / "lahore_smogwatch_raw.csv", parse_dates=["date"],
                       usecols=["date", "district"] + CLIM_BANDS)
    hist["doy"] = hist["date"].dt.day_of_year
    met_clim = (hist.groupby(["district", "doy"])[CLIM_BANDS].mean()
                    .groupby(level=0).transform(lambda s: s.rolling(15, center=True, min_periods=1).mean())
                    .reset_index())
    no2_clim = (pd.read_csv(C.DATA_PROCESSED / "lahore_smogwatch_all_days.csv", usecols=["district", "doy", "no2_clim"])
                  .drop_duplicates(["district", "doy"]))
    return met_clim, no2_clim


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_live(models_path=C.MODELS / "smogwatch_models.joblib", best_reg="XGBoost", best_clf="MLP"):
    init_ee()
    avail = availability()
    base = avail["nrti"]                                   # latest day with a satellite NO2 overpass
    target = base + pd.Timedelta(days=1)
    start = base - pd.Timedelta(days=HISTORY_DAYS - 1)

    districts = G.get_districts()
    fire_regions = G.get_fire_regions(districts)
    image_fn = make_image_fn(avail["offl"], avail["era5"])
    final_until = min(avail["offl"] - pd.Timedelta(days=1), avail["era5"], avail["firms"] - pd.Timedelta(days=3))

    overlap_days = [d.strftime("%Y-%m-%d") for d in
                    pd.date_range(avail["era5"] - pd.Timedelta(days=BIAS_DAYS - 1), avail["era5"])]
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(_fetch_chunk, a, b, districts, fire_regions, image_fn,
                            b - pd.Timedelta(days=1) <= final_until)
                for a, b in _chunks(start, base)]
        gfs_job = pool.submit(_gfs_overlap, overlap_days, districts) if avail["era5"] < base else None
        parts = [j.result() for j in jobs]
        gfs_ov = gfs_job.result() if gfs_job else None

    raw = _assemble_raw(pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts]))
    raw["met_source"] = np.where(raw["date"] <= avail["era5"], "ERA5-Land", "GFS (bias-corrected)")
    raw["no2_source"] = np.where(raw["date"] < avail["offl"], "S5P OFFL", "S5P NRTI")

    # --- GFS -> ERA5-Land bias correction (per district, additive) -------------
    bias = pd.DataFrame()
    if gfs_ov is not None:
        gfs_ov["date"] = pd.to_datetime(gfs_ov["date"])
        era = raw[raw["date"].isin(gfs_ov["date"])][["date", "district"] + BIAS_BANDS]
        m = era.merge(gfs_ov, on=["date", "district"], suffixes=("_era", "_gfs"))
        bias = pd.DataFrame({b: (m[f"{b}_era"] - m[f"{b}_gfs"]).groupby(m["district"]).mean() for b in BIAS_BANDS})
        is_gfs = raw["met_source"].str.startswith("GFS")
        for b in BIAS_BANDS:
            raw.loc[is_gfs, b] += raw.loc[is_gfs, "district"].map(bias[b]).fillna(0)
        lo, hi = raw[["temperature_2m_min", "temperature_2m_max"]].min(axis=1), raw[
            ["temperature_2m_min", "temperature_2m_max"]].max(axis=1)
        raw["temperature_2m_min"], raw["temperature_2m_max"] = lo, hi

    # --- fill variables GFS does not provide with climatology ----------------
    met_clim, no2_clim = _climatologies()
    raw["doy"] = raw["date"].dt.day_of_year
    raw = raw.merge(met_clim, on=["district", "doy"], how="left", suffixes=("", "_clim"))
    for b in CLIM_BANDS:
        raw[b] = raw[b].fillna(raw[f"{b}_clim"])
    raw = raw.drop(columns=["doy"] + [f"{b}_clim" for b in CLIM_BANDS])

    # --- same feature pipeline as the research -----------------------------
    df = F.clean(raw.drop(columns=["met_source", "no2_source"]))
    df = F.add_meteo_features(df)
    df = F.add_fire_features(df)
    df = F.add_no2_history(df, clim=no2_clim)
    df = F.add_calendar(df)
    df = pd.concat([df, F.district_dummies(df)], axis=1)
    df = df.merge(raw[["date", "district", "met_source", "no2_source"]], on=["date", "district"], how="left")
    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    df["next_obs"] = df.groupby("district")["no2_obs"].shift(-1)

    bundle = joblib.load(models_path)
    feats, thr = bundle["features"], float(bundle["threshold"])
    for f in feats:
        if f not in df.columns:
            df[f] = 0
    df = df[df[feats].notna().all(axis=1)].copy()     # drops the first days (lags not warmed up)
    X = df[feats].astype(float)
    df["forecast"] = bundle["reg"][best_reg].predict(X)
    df["p_high"] = bundle["clf"][best_clf].predict_proba(X)[:, 1]
    all_reg = np.column_stack([m.predict(X) for m in bundle["reg"].values()])
    df["ens_min"], df["ens_max"] = all_reg.min(axis=1), all_reg.max(axis=1)

    now = df[df["date"] == base].set_index("district")
    hist = df[df["date"] >= start + pd.Timedelta(days=WARMUP_DAYS)]
    return {
        "base": base, "target": target, "threshold": thr, "availability": avail,
        "best_reg": best_reg, "best_clf": best_clf,
        "now": now, "history": hist, "bias": bias,
        "fetched_at": dt.datetime.utcnow(),
    }
