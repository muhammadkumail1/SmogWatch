"""
Lahore SmogWatch - cleaning and feature engineering.

Main entry point: build_dataset(raw_df) -> (dataset, info)

Golden rule used everywhere: **only information available on day t is used to
predict NO2 on day t+1**, and anything "learned" from data (thresholds,
climatology, scalers) is computed from the TRAINING years only.
"""
import numpy as np
import pandas as pd

from . import config as C

MIN_COVERAGE = 0.25          # need >= 25 % of district pixels seen by the satellite
MAX_INTERP_GAP = 2           # fill gaps of at most 2 consecutive days
SECTOR_BEARING = {name: i * 45.0 for i, name in enumerate(C.SECTORS)}

# Pakistan national COVID-19 lockdown
LOCKDOWN = ("2020-03-23", "2020-05-09")


# ---------------------------------------------------------------------------
# 1) Cleaning and unit conversion
# ---------------------------------------------------------------------------
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    # satellite coverage = fraction of the district's pixels with a valid NO2 value
    df["coverage"] = (df["no2_pixels"] / df["total_pixels"]).clip(0, 1)

    # NO2: mol/m2 -> micromol/m2  (85 is easier to read than 0.000085)
    df["no2"] = df["no2"] * 1e6
    df.loc[df["coverage"] < MIN_COVERAGE, "no2"] = np.nan   # too few pixels -> unreliable
    df.loc[df["no2"] < 0, "no2"] = np.nan                     # negative column = retrieval noise

    # ERA5-Land unit conversions
    for col in ["temperature_2m", "temperature_2m_min", "temperature_2m_max", "dewpoint_temperature_2m"]:
        df[col] = df[col] - 273.15                                # K -> deg C
    df["surface_pressure"] = df["surface_pressure"] / 100         # Pa -> hPa
    df["total_precipitation_sum"] = df["total_precipitation_sum"] * 1000          # m -> mm
    df["surface_solar_radiation_downwards_sum"] = df["surface_solar_radiation_downwards_sum"] / 1e6  # J -> MJ/m2

    df = df.rename(columns={
        "temperature_2m": "t2m", "temperature_2m_min": "t2m_min", "temperature_2m_max": "t2m_max",
        "dewpoint_temperature_2m": "d2m", "u_component_of_wind_10m": "u10", "v_component_of_wind_10m": "v10",
        "surface_pressure": "sp", "total_precipitation_sum": "precip", "surface_solar_radiation_downwards_sum": "ssrd",
    })

    # weather has very few gaps -> short forward/backward fill per district
    met_cols = ["t2m", "t2m_min", "t2m_max", "d2m", "u10", "v10", "sp", "precip", "ssrd"]
    df[met_cols] = df.groupby("district")[met_cols].transform(lambda s: s.ffill(limit=3).bfill(limit=3))

    fire_cols = [c for c in df.columns if c.startswith("fire")]
    df[fire_cols] = df[fire_cols].fillna(0)
    return df


# ---------------------------------------------------------------------------
# 2) Meteorological features
# ---------------------------------------------------------------------------
def relative_humidity(t_c, td_c):
    """Magnus formula. Inputs in deg C, output in %."""
    a, b = 17.625, 243.04
    return 100 * np.exp(a * td_c / (b + td_c)) / np.exp(a * t_c / (b + t_c))


def add_meteo_features(df):
    df["wind_speed"] = np.hypot(df["u10"], df["v10"])
    # meteorological convention: direction the wind blows FROM, 0 = north, 90 = east
    df["wind_dir"] = (270 - np.degrees(np.arctan2(df["v10"], df["u10"]))) % 360
    df["wind_dir_sin"] = np.sin(np.radians(df["wind_dir"]))
    df["wind_dir_cos"] = np.cos(np.radians(df["wind_dir"]))
    df["rh"] = relative_humidity(df["t2m"], df["d2m"]).clip(0, 100)
    df["dtr"] = df["t2m_max"] - df["t2m_min"]                      # diurnal temperature range

    # --- NEW: stagnation features ------------------------------------------
    # A day is "stagnant" when wind is weak and it is dry: pollutants cannot be
    # blown away or washed out (after Wang & Angell's air-stagnation definition).
    dry = (df["precip"] < 1.0).astype(float)
    df["stagnant_day"] = ((df["wind_speed"] < 3.2) & (df["precip"] < 1.0)).astype(int)
    df["stagnation_index"] = dry / (df["wind_speed"] + 0.5)        # high = calm and dry

    # consecutive stagnant days and days since meaningful rain (accumulation effect)
    def run_length(s):
        grp = (s != s.shift()).cumsum()
        return s.groupby(grp).cumsum()

    df["stagnant_run"] = df.groupby("district")["stagnant_day"].transform(run_length)
    out = []
    for _, g in df.groupby("district", sort=False):
        counter, vals = 0, []
        for r in (g["precip"] >= 1.0).values:
            counter = 0 if r else counter + 1
            vals.append(counter)
        out.append(pd.Series(vals, index=g.index))
    df["days_since_rain"] = pd.concat(out).clip(upper=60)
    return df


# ---------------------------------------------------------------------------
# 3) Fire features
# ---------------------------------------------------------------------------
def add_fire_features(df):
    sector_cols = [f"fire_sector_{s}" for s in C.SECTORS]
    df["fires_total_300km"] = df[sector_cols].sum(axis=1)

    # --- NEW: upwind fire index ---------------------------------------------
    # Weight each sector's fire count by how well it lines up with the direction
    # the wind is blowing FROM. A sector exactly upwind gets weight 1, one 90 deg
    # away gets 0, downwind sectors get 0. Fires downwind cannot reach Lahore.
    ufi = np.zeros(len(df))
    for s in C.SECTORS:
        diff = np.radians(df["wind_dir"].values - SECTOR_BEARING[s])
        weight = np.clip(np.cos(diff), 0, None)
        ufi += weight * df[f"fire_sector_{s}"].values
    df["upwind_fire_index"] = ufi
    df["log_upwind_fire"] = np.log1p(ufi)
    df["log_fires_total"] = np.log1p(df["fires_total_300km"])
    # fire smoke accumulates -> 3-day sum of upwind fires
    df["upwind_fire_3d"] = df.groupby("district")["upwind_fire_index"].transform(
        lambda s: s.rolling(3, min_periods=1).sum())
    return df


# ---------------------------------------------------------------------------
# 4) NO2 history features (lags, rolling, spatial lag)
# ---------------------------------------------------------------------------
def add_no2_history(df, train_end=C.TRAIN_END, clim=None):
    """`clim` (district, doy, no2_clim) can be passed in, e.g. by the live
    dashboard, whose recent data window contains no training years."""
    df["no2_obs"] = df["no2"]                            # true observation (may be NaN)
    # short gaps -> linear interpolation inside each district
    df["no2_filled"] = df.groupby("district")["no2"].transform(
        lambda s: s.interpolate(limit=MAX_INTERP_GAP, limit_area="inside"))
    # remaining gaps -> district day-of-year climatology from TRAINING years only
    df["doy"] = df["date"].dt.day_of_year
    if clim is None:
        train = df[df["date"] <= train_end]
        clim = (train.groupby(["district", "doy"])["no2"].mean()
                     .groupby(level=0).transform(lambda s: s.rolling(31, center=True, min_periods=1).mean()))
        clim = clim.rename("no2_clim").reset_index()
    df = df.merge(clim, on=["district", "doy"], how="left")
    df["no2_clim"] = df.groupby("district")["no2_clim"].transform(lambda s: s.ffill().bfill())
    df["no2_was_missing"] = df["no2_filled"].isna().astype(int)
    df["no2_feat"] = df["no2_filled"].fillna(df["no2_clim"])

    g = df.groupby("district")["no2_feat"]
    for lag in (1, 2, 3, 7):
        df[f"no2_lag{lag}"] = g.shift(lag - 1)            # lag1 = today's value (day t)
    df["no2_roll3"] = g.transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["no2_roll7"] = g.transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["no2_std7"] = g.transform(lambda s: s.rolling(7, min_periods=2).std())
    df["no2_anomaly"] = df["no2_feat"] - df["no2_clim"]

    # --- NEW: spatial lag = mean of the OTHER districts today ----------------
    day_sum = df.groupby("date")["no2_feat"].transform("sum")
    day_n = df.groupby("date")["no2_feat"].transform("count")
    df["no2_spatial_lag"] = (day_sum - df["no2_feat"]) / (day_n - 1)
    return df


# ---------------------------------------------------------------------------
# 5) Calendar / event features
# ---------------------------------------------------------------------------
def add_calendar(df):
    target_day = df["date"] + pd.Timedelta(days=1)       # we forecast tomorrow
    doy = target_day.dt.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["month"] = target_day.dt.month
    df["dow"] = target_day.dt.day_of_week
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["smog_season"] = df["month"].isin([10, 11, 12, 1]).astype(int)
    df["covid_lockdown"] = target_day.between(*LOCKDOWN).astype(int)
    df["year"] = df["date"].dt.year
    return df


# ---------------------------------------------------------------------------
# 6) Targets
# ---------------------------------------------------------------------------
def add_targets(df, train_end=C.TRAIN_END, pct=0.75):
    df["target_no2"] = df.groupby("district")["no2_obs"].shift(-1)       # tomorrow's REAL value
    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    thr = df.loc[df["target_date"] <= train_end, "target_no2"].quantile(pct)
    df["target_high"] = (df["target_no2"] > thr).astype(float)
    df.loc[df["target_no2"].isna(), "target_high"] = np.nan
    return df, float(thr)


# ---------------------------------------------------------------------------
# Feature groups (used for the ablation study)
# ---------------------------------------------------------------------------
BASE_METEO = ["t2m", "t2m_min", "t2m_max", "d2m", "rh", "sp", "precip", "ssrd",
              "wind_speed", "wind_dir_sin", "wind_dir_cos", "dtr"]
NO2_HISTORY = ["no2_lag1", "no2_lag2", "no2_lag3", "no2_lag7", "no2_roll3", "no2_roll7",
               "no2_std7", "no2_anomaly", "no2_clim", "no2_was_missing"]
CALENDAR = ["doy_sin", "doy_cos", "is_weekend", "smog_season", "covid_lockdown"]
STAGNATION = ["stagnant_day", "stagnation_index", "stagnant_run", "days_since_rain"]
FIRE = ["fires_in_district", "log_fires_total", "log_upwind_fire", "upwind_fire_3d"]
SPATIAL = ["no2_spatial_lag"]

FEATURE_GROUPS = {
    "Base (NO2 history + meteorology + calendar)": NO2_HISTORY + BASE_METEO + CALENDAR,
    "+ Stagnation": STAGNATION,
    "+ Fire (upwind index)": FIRE,
    "+ Spatial lag": SPATIAL,
}


def district_dummies(df):
    return pd.get_dummies(df["district"], prefix="d", dtype=int)


def all_features(df):
    feats = []
    for cols in FEATURE_GROUPS.values():
        feats += cols
    return feats + list(district_dummies(df).columns)


def build_dataset(raw):
    df = clean(raw)
    df = add_meteo_features(df)
    df = add_fire_features(df)
    df = add_no2_history(df)
    df = add_calendar(df)
    df, thr = add_targets(df)
    df = pd.concat([df, district_dummies(df)], axis=1)
    df["split"] = np.where(df["target_date"] <= C.TRAIN_END, "train",
                           np.where(df["target_date"] <= C.VAL_END, "val", "test"))
    return df, {"high_threshold": thr}
