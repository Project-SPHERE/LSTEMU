"""Reading a tile of the released simulations (SimulationFactory V1.0).

Files of a town that are used (see the README of the dataset):
  <release>/<Town>/static.tif                       static fields
  <release>/<Town>/<Town>_<x>_<y>_inputs.zip        weather and leaf area index
  <release>/<Town>/days_000-030.tar.xz ...          hourly fields, per month

The standalone emulator needs only the first two. A monthly archive does
not have to be unpacked: its GeoTIFFs are read one by one through the
temporary folder of the system. When the unpacked folder (days_000-030/) lies
next to the archive, or instead of it, that folder is read, which is faster.

The emulators were trained on the daytime hours with the sun at least 5 deg
above the horizon at the tile centre ("kept hours"). Only these hours can be
predicted. The release also holds the hours with a lower sun, which are
skipped here.
"""
from __future__ import annotations

import csv
import io
import json
import lzma
import math
import os
import shutil
import tarfile
import tempfile
import zipfile
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

from .inputs import sky_emission, to_values

HOURS = 365 * 24
SIZE = 1000                       # cells of 1 m per side of a tile
CRS = "EPSG:3794"
WEATHER = ("ta", "rh", "ws", "wd", "ghi", "dhi", "rain", "cloud")
MONTHS = ("000-030", "031-058", "059-089", "090-119", "120-150", "151-180",
          "181-211", "212-242", "243-272", "273-303", "304-333", "334-364")
# The 13 tiles, in the order in which the frame subset of the paper was drawn
TILES = (("Celje", "520_121"), ("Domzale", "468_111"), ("Kamnik", "469_119"),
         ("Koper", "400_44"), ("Kranj", "450_122"), ("Ljubljana", "461_101"),
         ("Maribor", "549_157"), ("Murska_Sobota", "589_169"),
         ("Nova_Gorica", "395_91"), ("Novo_mesto", "513_73"), ("Ptuj", "567_142"),
         ("Slovenska_Bistrica", "543_139"), ("Vrhnika", "445_91"))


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
    """(town, tile) of the given towns, by default of all 13. The towns do not
    have to be downloaded, ReleaseTile checks that."""
    if not os.path.isdir(release):
        raise SystemExit(f"{release} is not a folder")
    if not towns:
        return list(TILES)
    bad = set(towns) - {t for t, _ in TILES}
    if bad:
        raise SystemExit(f"unknown towns: {sorted(bad)}. The release has "
                         + ", ".join(t for t, _ in TILES))
    return [tt for tt in TILES if tt[0] in set(towns)]


def read_weather(path: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Hourly weather (8760 values per variable) and daily leaf area index
    (365 values) from the *_inputs.zip of a town."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        tmy = [n for n in names if n.replace("\\", "/").endswith("/tmy.csv")]
        lai = [n for n in names if n.replace("\\", "/").endswith("lai/lai.txt")]
        if len(tmy) != 1 or len(lai) != 1:
            raise SystemExit(f"{path}: expected one tmy.csv and one lai.txt")
        with z.open(tmy[0]) as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, "utf-8-sig")))
        lai_day = np.array(z.read(lai[0]).split(), dtype=np.float64)
    if len(rows) != HOURS or len(lai_day) != 365:
        raise SystemExit(f"{path}: expected {HOURS} hours and 365 days, found "
                         f"{len(rows)} and {len(lai_day)}")
    return {k: np.array([float(r[k]) for r in rows]) for k in WEATHER}, lai_day


def _read_layers(src, layers: np.ndarray, path: str, count: int) -> np.ndarray:
    """The 8-bit codes of some layers of an open GeoTIFF, (n, H, W). The file
    is pixel-interleaved, so all layers of a strip of rows are read at once."""
    from rasterio.windows import Window
    if (src.count, src.height, src.width) != (count, SIZE, SIZE):
        raise SystemExit(f"{path}: {src.count} x {src.height} x {src.width}, "
                         f"expected {count} x {SIZE} x {SIZE}")
    out = np.empty((len(layers), SIZE, SIZE), np.uint8)
    for r in range(0, SIZE, 64):
        n = min(64, SIZE - r)
        out[:, r:r + n] = src.read(window=Window(0, r, SIZE, n))[layers]
    return out


class Month:
    """The hourly fields of one month of a town."""

    def __init__(self, town_dir: str, days: str):
        self.key = f"days_{days}"
        self.first, self.last = (int(d) for d in days.split("-"))
        self.folder = os.path.join(town_dir, self.key)
        self.archive = self.folder + ".tar.xz"

    def read(self, bands: List[str], wanted: Dict[Tuple[int, int], int]):
        """(meta, order, {band: codes}) of the wanted (day, hour) pairs, with
        order the pairs in the order of the first axis of the codes."""
        if os.path.isfile(os.path.join(self.folder, self.key + ".json")):
            return self._from_folder(bands, wanted)
        if os.path.isfile(self.archive):
            return self._from_archive(bands, wanted)
        raise SystemExit(f"{self.archive} is missing. Download it, or choose other days.")

    def _select(self, meta, bands, wanted):
        unknown = [b for b in bands if b not in meta["bands"]]
        if unknown:
            raise SystemExit(f"{self.folder}: no fields {unknown}")
        pairs = list(zip(meta["layers"]["day_of_year"], meta["layers"]["hour"]))
        layers = [k for k, p in enumerate(pairs) if p in wanted]
        order = [pairs[k] for k in layers]
        missing = sorted(set(wanted) - set(order))
        if missing:
            raise SystemExit(f"{self.folder}: no layers for (day, hour) {missing[:5]}")
        return np.array(layers, int), order, len(pairs)

    def _from_folder(self, bands, wanted):
        import rasterio
        with open(os.path.join(self.folder, self.key + ".json"), encoding="utf-8") as f:
            meta = json.load(f)
        layers, order, count = self._select(meta, bands, wanted)
        codes = {}
        for b in bands:
            p = os.path.join(self.folder, f"{self.key}_{b}.tif")
            with rasterio.open(p) as src:
                codes[b] = _read_layers(src, layers, p, count)
        return meta, order, codes

    def _from_archive(self, bands, wanted):
        import rasterio
        meta, codes, pending = None, {}, {}
        # One pass in file order, with one GeoTIFF at a time (0.5 GB) in a temporary
        # folder. lzma.open also reads archives of several xz streams, which the
        # stream mode of tarfile itself (r|xz) does not.
        with tempfile.TemporaryDirectory(prefix="lstemu_") as tmp, \
                lzma.open(self.archive) as raw, \
                tarfile.open(fileobj=raw, mode="r|", bufsize=1 << 20) as tar:
            for m in tar:
                name = os.path.basename(m.name)
                if name == self.key + ".json":
                    meta = json.loads(tar.extractfile(m).read().decode("utf-8"))
                    layers, order, count = self._select(meta, bands, wanted)
                else:
                    b = name[len(self.key) + 1:-4] if name.endswith(".tif") else None
                    if b not in bands:
                        continue
                    pending[b] = os.path.join(tmp, name)
                    with open(pending[b], "wb") as f:
                        shutil.copyfileobj(tar.extractfile(m), f, 1 << 20)
                if meta is None:         # the JSON comes later in the archive
                    continue
                for b, p in pending.items():
                    with rasterio.open(p) as src:
                        codes[b] = _read_layers(src, layers, p, count)
                    os.remove(p)
                pending.clear()
                if len(codes) == len(bands):
                    break
        missing = [b for b in bands if b not in codes]
        if meta is None or missing:
            raise SystemExit(f"{self.archive}: incomplete, no "
                             + ("JSON" if meta is None else f"fields {missing}")
                             + ". Check it with SHA256SUMS.txt.")
        return meta, order, codes


class ReleaseTile:
    """One tile of the release: weather of the whole year, static fields,
    solar geometry and the kept hours, and access to the hourly fields.

    With read_static=False only the geometry and the kept hours are set, which
    needs no files."""

    def __init__(self, release: str, town: str, tile: str, elev_min: float = 5.0,
                 read_static: bool = True):
        self.release, self.town, self.tile = release, town, tile
        self.name = f"{town}_{tile}"
        self.dir = os.path.join(release, town)
        self.H = self.W = SIZE
        x, y = (int(v) for v in tile.split("_"))
        self.transform = [1.0, 0.0, x * 1000.0, 0.0, -1.0, (y + 1) * 1000.0]
        self.crs = CRS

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
        self.forcing = self.station = self.sky_emis = None
        self.static = self.static_names = None
        if read_static:
            self.read_weather()
            self.read_static()

    def _file(self, name: str) -> str:
        p = os.path.join(self.dir, name)
        if not os.path.isfile(p):
            raise SystemExit(f"{p} is missing. Download it from the dataset.")
        return p

    def read_weather(self) -> None:
        fo, lai = read_weather(self._file(f"{self.name}_inputs.zip"))
        self.forcing, keep = fo, self.hy
        cloud = fo["cloud"]
        rain = np.nan_to_num(fo["rain"])
        cs = np.concatenate([[0.0], np.cumsum(np.concatenate([rain, rain]))])  # cyclic year

        def past(hours):
            i = keep + HOURS
            return (cs[i + 1] - cs[i + 1 - hours]).astype(np.float32)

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

    def read_static(self) -> None:
        import rasterio
        with rasterio.open(self._file("static.tif")) as src:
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
        """Fields of the kept hours, in time order: yields (kept frame index,
        hour of year, {band: float32 (H, W)}). With days, only the months that
        hold them are read. A whole month needs about 0.5 GB of memory per
        field."""
        if not bands:                    # nothing to read
            for i, h in self.hours(days):
                yield i, h, {}
            return
        todo = list(self.hours(days))
        for key in MONTHS:
            month = Month(self.dir, key)
            part = [(i, h) for i, h in todo if month.first <= h // 24 <= month.last]
            if not part:
                continue
            meta, order, codes = month.read(list(bands), {(h // 24, h % 24): i for i, h in part})
            pos = {p: k for k, p in enumerate(order)}
            for i, h in part:
                d, hr = h // 24, h % 24
                out = {}
                for b in bands:
                    s = meta["band_scales"][b]
                    out[b] = to_values(codes[b][pos[d, hr]], s["lo"][hr], s["hi"][hr])
                yield i, h, out
            del codes
