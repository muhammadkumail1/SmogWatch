"""
Lahore SmogWatch - Google Earth Engine data extraction.

What this module does
---------------------
For every day between START_DATE and END_DATE and for every study district it
asks Google Earth Engine for:

1. Sentinel-5P TROPOMI tropospheric NO2 (district mean + number of valid pixels)
2. ERA5-Land daily meteorology (district mean of each weather variable)
3. NASA FIRMS active fires
      - number of fire pixels inside each district
      - number of fire pixels in 8 compass sectors (N, NE, ... NW) within
        300 km of Lahore  -> later turned into the "upwind fire index"

The work is done month by month (one server request per month) and every month
is cached as its own CSV, so if the internet drops you can simply re-run and it
continues where it stopped.
"""
import math
import time

import ee
import pandas as pd

from . import config as C


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def get_districts():
    """FAO GAUL level-2 polygons for the study districts (Punjab, Pakistan)."""
    gaul = (
        ee.FeatureCollection(C.GAUL_L2)
        .filter(ee.Filter.eq("ADM0_NAME", "Pakistan"))
        .filter(ee.Filter.eq("ADM1_NAME", "Punjab"))
        .filter(ee.Filter.inList("ADM2_NAME", [d + C.GAUL_SUFFIX for d in C.DISTRICTS]))
    )
    # keep only the short name ("Lahore District" -> "Lahore") so the table stays small
    return gaul.map(lambda f: ee.Feature(
        f.geometry(), {"region": ee.String(f.get("ADM2_NAME")).replace(C.GAUL_SUFFIX, "")}))


def sector_polygon(index, radius_km=C.FIRE_RADIUS_KM, steps=12):
    """A 45-degree 'pizza slice' centred on compass direction number `index`.

    index 0 = North, 1 = North-East, ... 7 = North-West.
    Built on the client with simple spherical maths (good enough at 300 km).
    """
    centre_bearing = index * 45.0
    coords = [[C.CENTER_LON, C.CENTER_LAT]]
    for k in range(steps + 1):
        bearing = math.radians(centre_bearing - 22.5 + 45.0 * k / steps)
        dlat = (radius_km / 111.32) * math.cos(bearing)
        dlon = (radius_km / (111.32 * math.cos(math.radians(C.CENTER_LAT)))) * math.sin(bearing)
        coords.append([C.CENTER_LON + dlon, C.CENTER_LAT + dlat])
    coords.append([C.CENTER_LON, C.CENTER_LAT])
    return ee.Geometry.Polygon([coords], None, False)


def get_fire_regions(districts):
    """Districts + 8 compass sectors, all in one FeatureCollection."""
    sectors = [
        ee.Feature(sector_polygon(i), {"region": "sector_" + name})
        for i, name in enumerate(C.SECTORS)
    ]
    return districts.merge(ee.FeatureCollection(sectors))


# ---------------------------------------------------------------------------
# Daily images
# ---------------------------------------------------------------------------
def _daily_or_empty(collection, day, band_names):
    """Mean of all images on `day`; a fully masked image if there are none.

    Without this guard Earth Engine would crash on cloudy days where
    Sentinel-5P has no image at all.
    """
    start = ee.Date(day)
    daily = collection.filterDate(start, start.advance(1, "day")).select(band_names)
    empty = ee.Image.constant([0] * len(band_names)).rename(band_names).updateMask(0)
    return ee.Image(ee.Algorithms.If(daily.size().gt(0), daily.mean(), empty)).toFloat()


def no2_weather_image(day):
    """One multi-band image for one day: NO2 + 9 ERA5-Land variables."""
    s5p = ee.ImageCollection(C.S5P_NO2)
    era5 = ee.ImageCollection(C.ERA5_LAND)
    no2 = _daily_or_empty(s5p, day, [C.S5P_BAND]).rename("no2")
    met = _daily_or_empty(era5, day, C.ERA5_BANDS)
    return no2.addBands(met)


def fire_image(day):
    """1 where FIRMS detected an active fire on `day`, masked elsewhere."""
    firms = ee.ImageCollection(C.FIRMS)
    t21 = _daily_or_empty(firms, day, ["T21"])
    return t21.gt(0).selfMask().rename("fire")


def _with_suffix(img, suffix):
    """Rename every band b -> b__suffix (e.g. no2 -> no2__20240101)."""
    return img.rename(img.bandNames().map(lambda b: ee.String(b).cat("__" + suffix)))


def _stack_days(days, image_fn):
    """Put all days of a month side by side as bands of ONE image.

    Earth Engine limits how many separate calculations ("aggregations") can run
    at the same time. Stacking 31 days x 10 variables into one 310-band image
    lets us reduce a whole month with a single reduceRegions call.
    """
    stacked = None
    for d in days:
        img = _with_suffix(image_fn(d), d.replace("-", ""))
        stacked = img if stacked is None else stacked.addBands(img)
    return stacked


# ---------------------------------------------------------------------------
# Monthly extraction
# ---------------------------------------------------------------------------
def _month_tables(month_start, month_end, districts, fire_regions, image_fn=None):
    """Download one month and return two long tables (one row per region-day).

    `image_fn(day)` builds the NO2 + weather image (default: no2_weather_image);
    the live dashboard swaps in near-real-time sources for the latest days.
    """
    image_fn = image_fn or no2_weather_image
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(month_start, month_end, inclusive="left")]

    # --- NO2 + weather: mean and valid-pixel count per district -----------------
    # The constant 'ones' band is never masked: its count = all pixels in the
    # district, so no2_count / ones_count = satellite coverage fraction.
    met_img = _stack_days(days, image_fn).addBands(ee.Image.constant(1).rename("ones").toFloat())
    mean_count = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)
    met_fc = met_img.reduceRegions(collection=districts, reducer=mean_count, scale=1113.2, tileScale=4)

    # --- fires: number of fire pixels per district / sector -----------------------
    fire_img = _stack_days(days, fire_image)
    fire_fc = fire_img.reduceRegions(collection=fire_regions, reducer=ee.Reducer.count(), scale=1000, tileScale=4)

    met_props = [f["properties"] for f in _strip(met_fc).getInfo()["features"]]
    fire_props = [f["properties"] for f in _strip(fire_fc).getInfo()["features"]]

    met_rows, fire_rows = [], []
    bands = ["no2"] + C.ERA5_BANDS
    for p in met_props:
        for d in days:
            key = d.replace("-", "")
            row = {"date": d, "region": p["region"], "ones_count": p.get("ones_count"),
                   "no2_count": p.get(f"no2__{key}_count", 0)}
            for b in bands:
                row[f"{b}_mean"] = p.get(f"{b}__{key}_mean")
            met_rows.append(row)
    for p in fire_props:
        for d in days:
            fire_rows.append({"date": d, "region": p["region"],
                              "count": p.get(f"fire__{d.replace('-', '')}", 0)})
    return pd.DataFrame(met_rows), pd.DataFrame(fire_rows)


def _strip(fc):
    """Drop geometries before downloading: we only need the numbers."""
    return fc.map(lambda f: ee.Feature(None, f.toDictionary()))


def extract_all(start=C.START_DATE, end=C.END_DATE, out_dir=C.DATA_RAW, retries=4,
                workers=6, verbose=True):
    """Extract every month in [start, end) and cache each month as CSV.

    Several months are requested at the same time (`workers` threads) because
    Earth Engine is a cloud service and most of the time is spent waiting.
    Returns two DataFrames: (met_df, fire_df) for the full period.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache = out_dir / "monthly_cache"
    cache.mkdir(parents=True, exist_ok=True)

    districts = get_districts()
    fire_regions = get_fire_regions(districts)

    edges = list(pd.date_range(start, end, freq="MS")) + [pd.Timestamp(end)]
    jobs = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if a < b]

    def run(m0, m1):
        tag = m0.strftime("%Y-%m")
        met_file, fire_file = cache / f"met_{tag}.csv", cache / f"fire_{tag}.csv"
        if met_file.exists() and fire_file.exists():
            return tag, "cached"
        for attempt in range(1, retries + 1):
            try:
                met_df, fire_df = _month_tables(m0, m1, districts, fire_regions)
                met_df.to_csv(met_file, index=False)
                fire_df.to_csv(fire_file, index=False)
                return tag, "done"
            except Exception as exc:  # network hiccups / EE 'too many requests'
                print(f"  {tag} attempt {attempt} failed: {str(exc)[:120]}", flush=True)
                time.sleep(20 * attempt)
        raise RuntimeError(f"Could not extract {tag} after {retries} attempts")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, a, b) for a, b in jobs]
        statuses = []
        for k, fut in enumerate(as_completed(futures), 1):
            tag, status = fut.result()
            statuses.append(status)
            if verbose and status == "done":
                print(f"  [{k}/{len(jobs)}] {tag} downloaded", flush=True)
    if verbose:
        print(f"{len(jobs)} months ready ({statuses.count('cached')} from cache, "
              f"{statuses.count('done')} newly downloaded)")

    met_df = pd.concat(pd.read_csv(p) for p in sorted(cache.glob("met_*.csv")))
    fire_df = pd.concat(pd.read_csv(p) for p in sorted(cache.glob("fire_*.csv")))
    return met_df, fire_df


def export_district_geojson(path):
    """Save district boundaries locally (used for the maps / Streamlit app)."""
    import json

    simplified = get_districts().map(lambda f: f.simplify(200))
    gj = simplified.getInfo()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(gj, fh)
    return gj


MAP_BBOX = (72.4, 29.9, 75.6, 32.8)      # lon_min, lat_min, lon_max, lat_max
MAP_RES = 0.02                          # degrees (~2 km)


def seasonal_no2_grid(months, start=C.START_DATE, end=C.END_DATE):
    """Mean tropospheric NO2 (umol/m2) on a regular lon/lat grid for given months.

    Returned as a numpy array (rows = latitude from north to south) so it can be
    plotted with matplotlib without any extra GIS software.
    """
    import numpy as np

    col = (ee.ImageCollection(C.S5P_NO2).select(C.S5P_BAND)
           .filterDate(start, end)
           .filter(ee.Filter.Or(*[ee.Filter.calendarRange(m, m, "month") for m in months])))
    img = col.mean().multiply(1e6).rename("no2").unmask(-9999)
    x0, y0, x1, y1 = MAP_BBOX
    width, height = int(round((x1 - x0) / MAP_RES)), int(round((y1 - y0) / MAP_RES))
    request = {
        "expression": img,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": width, "height": height},
            "affineTransform": {"scaleX": MAP_RES, "shearX": 0, "translateX": x0,
                                "shearY": 0, "scaleY": -MAP_RES, "translateY": y1},
            "crsCode": "EPSG:4326",
        },
    }
    arr = ee.data.computePixels(request)["no2"].astype(float)
    arr[arr <= -9999] = np.nan
    return arr


def sector_geojson(path):
    """Save the 8 fire sectors locally (for the study-area map)."""
    import json

    fc = ee.FeatureCollection(
        [ee.Feature(sector_polygon(i), {"region": "sector_" + n}) for i, n in enumerate(C.SECTORS)]
    )
    gj = fc.getInfo()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(gj, fh)
    return gj
