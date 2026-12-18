"""Reading a tile of the released simulations.

Layout of the release (see its README):
  <release>/_tools/sfc.py                 decoder of the .sfc files
  <release>/<Town>/<x>_<y>/days_000-030.sfc ... days_334-364.sfc
  <release>/<Town>/<x>_<y>/static.tif

The emulators were trained on the daytime hours with the sun at least 5 deg
above the horizon at the tile centre ("kept hours"). Only these hours can be
predicted.
"""
from __future__ import annotations

import glob
import math
import os
import sys
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from .inputs import sky_emission

HOURS = 365 * 24


def import_decoder(release: str, decoder: Optional[str] = None):
    """The sfc module of the release (<release>/_tools/sfc.py)."""
    path = decoder or os.path.join(release, "_tools")
    if os.path.isfile(os.path.join(path, "sfc.py")):
        sys.path.insert(0, path)
    try:
        import sfc  # noqa: E402
    except ImportError:
        raise SystemExit(f"decoder sfc.py not found in {path}. Copy the "
                         "_tools folder of the release next to the towns, "
                         "or give its path with --decoder.") from None
    return sfc


def solar_position(doy0: int, hour: float, lat: float, lon: float,
                   tz: float = 1.0) -> Tuple[float, float]:
    """Azimuth (from north, clockwise) and elevation in degrees at the
    instant hour:00 of day doy0 (0-based), CET without daylight saving
    (NOAA approximation, as used for the training data)."""
    hr = hour
    g = 2.0 * math.pi / 365.0 * (doy0 + (hr - 12.0) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g)
           - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g)
           - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    tst = hr * 60.0 + eqt + 4.0 * lon - 60.0 * tz
    ha = math.radians(tst / 4.0 - 180.0)
    la = math.radians(lat)
    cz = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)
    zen = math.acos(max(-1.0, min(1.0, cz)))
    elev = 90.0 - math.degrees(zen)
    den = math.cos(la) * math.sin(zen)
    if abs(den) < 1e-12:
        return 180.0, elev
    ca = (math.sin(dec) - math.sin(la) * cz) / den
    az = math.degrees(math.acos(max(-1.0, min(1.0, ca))))
    return (az if ha < 0 else 360.0 - az), elev


def tile_centre_latlon(transform, width: int, height: int) -> Tuple[float, float]:
    from rasterio.warp import transform as warp
    a, b, c, d, e, f = transform[:6]
    x = c + a * width / 2 + b * height / 2
    y = f + d * width / 2 + e * height / 2
    lon, lat = warp("EPSG:3794", "EPSG:4326", [x], [y])
    return lat[0], lon[0]


def find_tiles(release: str, towns: Optional[Iterable[str]] = None) -> List[Tuple[str, str]]:
    """(town, tile) of every tile in the release, sorted by "<town>_<tile>"."""
    out = []
    for town_dir in sorted(glob.glob(os.path.join(release, "*"))):
        town = os.path.basename(town_dir)
        if not os.path.isdir(town_dir) or town.startswith("_"):
            continue
        for tile_dir in sorted(glob.glob(os.path.join(town_dir, "*_*"))):
            if glob.glob(os.path.join(tile_dir, "days_*.sfc")):
                out.append((town, os.path.basename(tile_dir)))
    out.sort(key=lambda tt: f"{tt[0]}_{tt[1]}")
    if towns:
        towns = set(towns)
        bad = towns - {t for t, _ in out}
        if bad:
            raise SystemExit(f"towns not in the release: {sorted(bad)}")
        out = [tt for tt in out if tt[0] in towns]
    return out


class ReleaseTile:
    """One tile of the release: weather of the whole year, static fields,
    solar geometry and the kept hours, and access to the hourly bands."""

    def __init__(self, release: str, town: str, tile: str, sfc, elev_min: float = 5.0,
                 read_static: bool = True):
        self.release, self.town, self.tile = release, town, tile
        self.name = f"{town}_{tile}"
        self.dir = os.path.join(release, town, tile)
        self.sfc = sfc
        self.files = sorted(glob.glob(os.path.join(self.dir, "days_*.sfc")))
        self.headers = [sfc.read_header(f) for f in self.files]
        h0 = self.headers[0]
        self.H, self.W = h0["height"], h0["width"]
        self.transform = list(h0["transform"])
        self.crs = h0.get("crs", "EPSG:3794")
        days = sorted(d for h in self.headers for d in h["days"])
        if days != list(range(365)):
            raise SystemExit(f"{self.name}: the files do not cover days 0-364")

        # weather of the whole year
        fields = list(h0["forcing"].keys())
        fo = {f: np.full(HOURS, np.nan) for f in fields}
        for h in self.headers:
            hy = np.array(h["hours_of_year"], int)
            for f in fields:
                fo[f][hy] = np.array(h["forcing"][f], float)
        lai_day = np.full(365, np.nan)
        for h in self.headers:
            lai = h.get("lai")
            if isinstance(lai, list) and len(lai) == len(h["days"]):
                lai_day[np.array(h["days"])] = np.array(lai, float)
        self.forcing = fo

        # solar geometry and the kept hours
        self.lat, self.lon = tile_centre_latlon(self.transform, self.W, self.H)
        az, el = np.zeros(HOURS), np.zeros(HOURS)
        for hy in range(HOURS):
            az[hy], el[hy] = solar_position(hy // 24, hy % 24, self.lat, self.lon)
        keep = np.where(el >= elev_min)[0]
        self.hy = keep
        self.day = keep // 24
        self.n = len(keep)
        self.index = {int(h): i for i, h in enumerate(keep)}
        self.sun_elev = el[keep].astype(np.float32)
        self.sun_azim = az[keep].astype(np.float32)

        # station inputs of the kept hours
        cloud = fo["cloud"].astype(np.float64)
        if np.nanmax(cloud) > 1.5:
            cloud = cloud / 100.0
        rain = np.nan_to_num(fo.get("rain", np.zeros(HOURS)).astype(np.float64))
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([rain, rain]))])  # cyclic year

        def past(hours):
            i = keep + HOURS
            return (cs[i + 1] - cs[i + 1 - hours]).astype(np.float32)

        lai = lai_day.astype(np.float64)
        lai = np.nan_to_num(lai, nan=float(np.nanmean(lai)) if np.isfinite(lai).any() else 0.0)
        self.station = {
            "ta": fo["ta"][keep].astype(np.float32),
            "rh": fo["rh"][keep].astype(np.float32),
            "wind": fo["ws"][keep].astype(np.float32),
            "cloud": cloud[keep].astype(np.float32),
            "ghi": fo["ghi"][keep].astype(np.float32),
            "dhi": fo["dhi"][keep].astype(np.float32),
            "lai": lai[self.day].astype(np.float32),
            "rain_24h": past(24),
            "rain_7d": past(24 * 7),
        }
        self.sky_emis = np.array([
            sky_emission(float(fo["ta"][h]), float(fo["rh"][h]), float(cloud[h]),
                         float(fo["ghi"][h]), float(fo["dhi"][h]),
                         float(self.sun_elev[k])) for k, h in enumerate(keep)],
            np.float32)
        self.static = self.static_names = None
        if read_static:
            self.read_static()

    def read_static(self) -> None:
        import rasterio
        with rasterio.open(os.path.join(self.dir, "static.tif")) as src:
            self.static = src.read().astype(np.float32)
            self.static_names = [d or f"band{i + 1}" for i, d in enumerate(src.descriptions)]
        if self.static.shape[1:] != (self.H, self.W):
            raise SystemExit(f"{self.name}: static.tif does not match {self.H}x{self.W}")

    def hours(self, days: Optional[Iterable[int]] = None) -> Iterator[Tuple[int, int]]:
        """(kept frame index, hour of year) of the kept hours, in time order."""
        days = None if days is None else set(int(d) for d in days)
        for i, h in enumerate(self.hy):
            if days is None or int(h) // 24 in days:
                yield i, int(h)

    def frames(self, bands: List[str], days: Optional[Iterable[int]] = None
               ) -> Iterator[Tuple[int, int, Dict[str, np.ndarray]]]:
        """Decoded bands of the kept hours, in time order: yields
        (kept frame index, hour of year, {band: float32 (H, W)}). With days,
        only the files that hold them are decoded, up to the last one."""
        if not bands:                    # nothing to decode
            for i, h in self.hours(days):
                yield i, h, {}
            return
        days = None if days is None else sorted(set(int(d) for d in days))
        last = days[-1] if days else 364
        for f, hdr in zip(self.files, self.headers):
            if days is not None and not set(hdr["days"]) & set(days):
                continue
            for di, hr, values in self.sfc.frames(f, bands, hdr):
                doy = hdr["days"][di]
                if doy > last:
                    break
                i = self.index.get(doy * 24 + hr)
                if i is not None:
                    yield i, doy * 24 + hr, dict(zip(bands, values))
            if hdr["days"][-1] >= last:
                break
