"""v3 weather: everything the moisture balance needs, in one hourly table.

v2's loader carried irradiance, wind and air temperature. The drying model also
needs **relative humidity** (for vapour pressure deficit) and **hourly rainfall**,
so v3 loads both sources and aligns them on one calendar:

    PVGIS TMY    -> DNI, GHI, DHI, air temperature, RH, wind speed/direction
    Open-Meteo   -> hourly precipitation (PVGIS carries no rain at all)

Both are free and need no API key.
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib


@dataclass
class Weather:
    times: pd.DatetimeIndex
    solar_zenith: np.ndarray
    solar_azimuth: np.ndarray
    dni: np.ndarray
    ghi: np.ndarray
    dhi: np.ndarray
    dni_extra: np.ndarray
    temp_air: np.ndarray          # degC
    rel_humidity: np.ndarray      # percent
    wind_speed: np.ndarray        # m/s at 10 m
    wind_dir: np.ndarray          # degrees the wind blows FROM
    rain_mm: np.ndarray           # mm in the hour
    source: str

    @property
    def elevation(self):
        return 90.0 - self.solar_zenith

    def sun_vectors(self):
        el = np.radians(self.elevation)
        az = np.radians(self.solar_azimuth)
        return np.c_[np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]

    @property
    def month(self):
        return self.times.month.values


def _openmeteo(lat, lon, year):
    """Rain AND wind from one source, for one real year.

    Wind must come from the same series as rain. Wind-driven rain is driven by
    the *correlation* between them -- storms are windy, fair weather is calm.
    Pairing a TMY's synthetic wind with a real year's rain destroys that
    correlation: the model then sees real storms arriving on average winds and
    under-reports driving rain on walls by roughly a third.
    """
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat:.4f}&longitude={lon:.4f}"
           f"&start_date={year}-01-01&end_date={year}-12-31"
           "&hourly=precipitation,wind_speed_10m,wind_direction_10m,"
           "temperature_2m,relative_humidity_2m"
           "&timezone=UTC&wind_speed_unit=ms")
    with urllib.request.urlopen(url, timeout=60) as r:
        h = json.loads(r.read().decode())["hourly"]
    f = lambda k: np.nan_to_num(np.array(h[k], dtype=float))
    return (pd.to_datetime(h["time"], utc=True),
            dict(rain_mm=f("precipitation"), wind_speed=f("wind_speed_10m"),
                 wind_dir=f("wind_direction_10m"), temp_air=f("temperature_2m"),
                 rel_humidity=np.clip(f("relative_humidity_2m"), 1, 100)))


def _pick(om, om_key, frame, col, fallback, n):
    """Open-Meteo first, then the TMY, then a constant -- and say which.

    Written as a function rather than `om.get(k, frame[c])` because Python
    evaluates that default eagerly: the TMY lookup would run, and warn, even
    when Open-Meteo had the data all along.
    """
    if om_key in om:
        return om[om_key]
    if col in getattr(frame, "columns", ()):
        return np.nan_to_num(frame[col].values, nan=fallback)
    print(f"  (no {col} from either source; holding it at {fallback})")
    return np.full(n, float(fallback))


def _openmeteo_radiation(lat, lon, year):
    """Hourly DNI, GHI and DHI for one real year, as a fallback for PVGIS.

    Open-Meteo serves these as means over the PRECEDING hour, stamped at the
    start of the interval, which is the same convention the rest of the loader
    assumes. DNI comes direct from the API rather than being back-computed
    from GHI and DHI, so a low sun cannot blow it up by dividing by a cosine
    close to zero.
    """
    url = ("https://archive-api.open-meteo.com/v1/archive"
           f"?latitude={lat:.4f}&longitude={lon:.4f}"
           f"&start_date={year}-01-01&end_date={year}-12-31"
           "&hourly=shortwave_radiation,direct_normal_irradiance,diffuse_radiation"
           "&timezone=UTC")
    with urllib.request.urlopen(url, timeout=90) as r:
        h = json.loads(r.read().decode())["hourly"]
    f = lambda k: np.nan_to_num(np.array(h[k], dtype=float))
    return pd.DataFrame(
        {"ghi": f("shortwave_radiation"),
         "dni": f("direct_normal_irradiance"),
         "dhi": f("diffuse_radiation")},
        index=pd.to_datetime(h["time"], utc=True))


# ---------------------------------------------------------------- cache
# Both sources are fetched over the network on every run, which is slow and
# fails outright behind a proxy or a strict TLS setup. One successful fetch is
# now enough: the raw frames land in irradiance/cache/ and later runs read them.
CACHE = Path(__file__).resolve().parents[2] / "cache"


def _cached(name: str, fetch, rows: int = 8760):
    """Read the frame from disk if it is there, otherwise fetch it and keep it.

    Written through a temp file and renamed, so an interrupted run can never
    leave a half-written CSV behind: a truncated file still parses as a valid
    frame, and silently wrong weather is worse than no cache. The row count is
    checked on read as a second guard.
    """
    f = CACHE / name
    if f.exists():
        try:
            df = pd.read_csv(f, index_col=0, parse_dates=True)
            if len(df) == rows:
                return df
            print(f"  (cache {name}: {len(df)} rows, want {rows} -- refetching)")
        except Exception:                                      # noqa: BLE001
            pass                                               # corrupt: refetch
    df = fetch()
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f.suffix + ".part")
        df.to_csv(tmp)
        tmp.replace(f)
    except Exception:                                          # noqa: BLE001
        pass                                                   # read-only: fine
    return df


def load(lat, lon, tz, altitude=0.0, year=2023) -> Weather:
    loc = pvlib.location.Location(lat, lon, tz, altitude)
    times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="1h", tz=tz)
    if len(times) != 8760:
        raise ValueError(f"{year} is a leap year; use a 365-day year")
    sp = loc.get_solarposition(times)
    extra = pvlib.irradiance.get_extra_radiation(times).values

    src = []
    sel = None
    try:
        tmy = _cached(f"pvgis_tmy_{lat:.3f}_{lon:.3f}.csv",
                      lambda: pvlib.iotools.get_pvgis_tmy(
                          lat, lon, map_variables=True, timeout=60)[0])
        if tmy.index.tz is None:
            tmy.index = tmy.index.tz_localize("UTC")
        tmy = tmy.tz_convert(tz).sort_index()
        tmy = tmy[~tmy.index.duplicated(keep="first")]
        tmy["_k"] = list(zip(tmy.index.month, tmy.index.day, tmy.index.hour))
        tmy = tmy.drop_duplicates("_k").set_index("_k")
        sel = tmy.reindex(list(zip(times.month, times.day, times.hour))).ffill().bfill()
        src.append("PVGIS TMY")
    except Exception as exc:                                   # noqa: BLE001
        # PVGIS is blocked on some networks outright -- the host refuses the
        # connection, which no certificate bundle fixes. Rather than fail the
        # whole run, fall back to Open-Meteo's reanalysis irradiance for the
        # same real year.
        #
        # This is not purely a degradation. The module's own argument for
        # taking rain and wind from one real year is that their correlation is
        # physical; taking irradiance from a synthetic typical year breaks the
        # same correlation between cloud, rain and sunshine. The fallback puts
        # every variable on one real calendar. What it loses is that a single
        # year is not a typical year, so totals carry that year's weather.
        print(f"  (PVGIS unavailable: {type(exc).__name__}; "
              f"using Open-Meteo reanalysis irradiance for {year})")

    if sel is None:
        rad = _cached(f"openmeteo_rad_{lat:.3f}_{lon:.3f}_{year}.csv",
                      lambda: _openmeteo_radiation(lat, lon, year))
        if rad.index.tz is None:
            rad.index = rad.index.tz_localize("UTC")
        rad = rad.tz_convert(tz)
        sel = rad.reindex(times, method="nearest",
                          tolerance=pd.Timedelta("1h")).ffill().bfill()
        src.append(f"Open-Meteo reanalysis irradiance {year}")

    # Surface weather (rain, wind, temperature, humidity) all come from
    # Open-Meteo for ONE REAL YEAR so they stay mutually consistent. PVGIS
    # supplies irradiance only -- a TMY's wind cannot be paired with a real
    # year's rain without breaking the storm/wind correlation that drives WDR.
    om = {}
    try:
        def _fetch_om():
            t, c = _openmeteo(lat, lon, year)
            return pd.DataFrame(c, index=t)

        om_df = _cached(f"openmeteo_{lat:.3f}_{lon:.3f}_{year}.csv", _fetch_om)
        if om_df.index.tz is None:
            om_df.index = om_df.index.tz_localize("UTC")
        t_om, cols = om_df.index, {c: om_df[c].values for c in om_df.columns}
        for k, v in cols.items():
            sr = pd.Series(v, index=t_om).tz_convert(tz)
            om[k] = np.nan_to_num(sr.reindex(
                times, method="nearest", tolerance=pd.Timedelta("1h")).values)
        rain_mm = om["rain_mm"]
        src.append(f"Open-Meteo ERA5 surface {year} (rain+wind+T+RH)")
    except Exception as exc:                                   # noqa: BLE001
        print(f"  (Open-Meteo unavailable: {type(exc).__name__}; "
              f"falling back to TMY wind, no rain)")
        rain_mm = np.zeros(len(times))
        src.append("NO RAIN DATA (TMY wind)")

    return Weather(
        times=times,
        solar_zenith=sp["apparent_zenith"].values,
        solar_azimuth=sp["azimuth"].values,
        dni=np.nan_to_num(sel["dni"].values),
        ghi=np.nan_to_num(sel["ghi"].values),
        dhi=np.nan_to_num(sel["dhi"].values),
        dni_extra=extra,
        # The TMY carries air temperature, humidity and wind as well, so it can
        # stand in if Open-Meteo is the thing that failed. On the Open-Meteo
        # radiation fallback those columns do not exist, hence the guard: with
        # both sources down there is no weather and the run should say so
        # rather than quietly model a still, bone-dry year.
        temp_air=_pick(om, "temp_air", sel, "temp_air", 10.0, len(times)),
        rel_humidity=np.clip(
            _pick(om, "rel_humidity", sel, "relative_humidity", 80.0, len(times)),
            1, 100),
        wind_speed=_pick(om, "wind_speed", sel, "wind_speed", 2.0, len(times)),
        wind_dir=_pick(om, "wind_dir", sel, "wind_direction", 180.0, len(times)),
        rain_mm=rain_mm,
        source=" + ".join(src),
    )
