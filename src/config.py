"""
Lahore SmogWatch - shared project settings.

Every notebook imports this file so that dates, districts and folder paths
are defined in exactly one place.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"            # CSVs straight from Google Earth Engine
DATA_PROCESSED = ROOT / "data" / "processed"  # cleaned + feature-engineered tables
FIGURES = ROOT / "figures"                   # every plot used in the paper / slides
MODELS = ROOT / "models"                     # saved trained models
RESULTS = ROOT / "results"                   # metric tables (CSV)

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, MODELS, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Study period and area
# ---------------------------------------------------------------------------
START_DATE = "2019-01-01"
END_DATE = "2026-01-01"          # exclusive -> data covers 2019-01-01 ... 2025-12-31

# FAO GAUL 2015 level-2 names (ADM0 = Pakistan, ADM1 = Punjab).
# In GAUL every name ends with " District" (e.g. "Lahore District"); we strip it.
# Note: Nankana Sahib does not exist in GAUL 2015 (it is still part of Sheikhupura).
DISTRICTS = [
    "Lahore",
    "Kasur",
    "Sheikhupura",
    "Gujranwala",
    "Sialkot",
    "Narowal",
    "Faisalabad",
    "Okara",
]
GAUL_SUFFIX = " District"
GEE_PROJECT = "august-throne-479013-d8"

# Centre of the study area (roughly Lahore) - used for the directional fire sectors
CENTER_LON, CENTER_LAT = 74.35, 31.52
FIRE_RADIUS_KM = 300            # fires within 300 km can plausibly reach Lahore in 1-2 days
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]

# ---------------------------------------------------------------------------
# Google Earth Engine collection IDs
# ---------------------------------------------------------------------------
S5P_NO2 = "COPERNICUS/S5P/OFFL/L3_NO2"
S5P_BAND = "tropospheric_NO2_column_number_density"
ERA5_LAND = "ECMWF/ERA5_LAND/DAILY_AGGR"
ERA5_BANDS = [
    "temperature_2m",
    "temperature_2m_min",
    "temperature_2m_max",
    "dewpoint_temperature_2m",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "surface_pressure",
    "total_precipitation_sum",
    "surface_solar_radiation_downwards_sum",
]
FIRMS = "FIRMS"
GAUL_L2 = "FAO/GAUL/2015/level2"

# ---------------------------------------------------------------------------
# Modelling split (time based - never random for forecasting!)
# ---------------------------------------------------------------------------
TRAIN_END = "2023-12-31"
VAL_END = "2024-12-31"         # validation = 2024, test = 2025
RANDOM_STATE = 42
