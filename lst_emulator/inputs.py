"""Input channels of the emulator, built exactly as in training.

Order of the channels (31, or 33 with the irradiance history):
  static     height, slope, aspect_sin, aspect_cos, svf, albedo, emissivity,
             wind_shelter, mat_ground, mat_asphalt, mat_trees, mat_water,
             mat_roof
  sun        sun_elev, sun_az_sin, sun_az_cos, cos_inc
  radiation  direct, diffuse, shadowing, reflected_sw, longwave_sky
  station    ta, rh, wind, cloud, ghi, dhi, lai, rain_24h, rain_7d
  history    k_cum, k_prev            (reference emulator only)

The standalone emulator hides direct, diffuse, shadowing and reflected_sw
(they are set to zero inside the network) and computes longwave_sky from the
station weather and the sky view factor instead of taking it from the
simulator.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

MAT_CODES = (0, 1, 5, 13, 14)
MAT_NAMES = ("mat_ground", "mat_asphalt", "mat_trees", "mat_water", "mat_roof")
STATIC_CH = ("height", "slope", "aspect_sin", "aspect_cos", "svf", "albedo",
             "emissivity", "wind_shelter") + MAT_NAMES
SUN_CH = ("sun_elev", "sun_az_sin", "sun_az_cos", "cos_inc")
CASCADE_CH = ("direct", "diffuse", "shadowing")
RAD_CH = ("reflected_sw", "longwave_sky")
STATION_CH = ("ta", "rh", "wind", "cloud", "ghi", "dhi", "lai", "rain_24h",
              "rain_7d")
HIST_CH = ("k_cum", "k_prev")
STATION_SCALE = {"ta": 40.0, "rh": 100.0, "wind": 10.0, "cloud": 1.0,
                 "ghi": 1000.0, "dhi": 500.0, "lai": 5.0, "rain_24h": 20.0,
                 "rain_7d": 50.0}
LW_SCALE = 500.0
SIGMA = 5.670374419e-8

# release bands each model reads for every hour (labels not included)
BANDS_REFERENCE = ("direct", "diffuse", "shadowing", "reflected_sw", "longwave_sky")
BANDS_LABELS = ("lst", "longwave_sky", "longwave_surr", "direct")


def channel_names(history: bool) -> List[str]:
    names = list(STATIC_CH + SUN_CH + CASCADE_CH + RAD_CH + STATION_CH)
    return names + (list(HIST_CH) if history else [])


def sky_emission(ta: float, rh: float, cloud: float, ghi: float, dhi: float,
                 sun_elev_deg: float) -> float:
    """sigma T_a^4 eps_sky of the simulator: Brutsaert clear-sky emissivity
    from the Tetens vapour pressure and the Walton cloud correction, with the
    cloud fraction by day taken from the diffuse fraction of the station
    irradiance. W m-2 for a full sky."""
    T = ta + 273.15
    e_s = 6.112 * math.exp(17.62 * ta / (243.12 + ta))           # hPa
    e_a = max(e_s * min(max(rh, 0.0), 100.0) / 100.0, 0.5)
    eps_cs = 1.24 * (e_a / T) ** (1.0 / 7.0)
    cf = min(max(cloud, 0.0), 1.0)
    mu = math.sin(math.radians(sun_elev_deg))
    bh, dh = max(ghi - dhi, 0.0), max(dhi, 0.0)
    if mu > 0.0 and bh + dh > 20.0:
        kd = dh / (bh + dh)
        kd_clear = min(max(0.05 + 0.25 * max(1.0 - min(max(mu, 0.0), 1.0), 0.0) ** 1.5,
                           0.05), 0.35)
        cf = min(max((kd - kd_clear) / (0.95 - kd_clear), 0.0), 1.0)
    N = 10.0 * cf
    eps = min(max(eps_cs, 0.0), 1.0) * (1 + 0.0224 * N - 0.0035 * N ** 2 + 0.00028 * N ** 3)
    return SIGMA * T ** 4 * min(max(eps, 0.0), 1.0)


def sky_view_tilted(svf: np.ndarray, slope_rad: np.ndarray) -> np.ndarray:
    """Sky view with the tilt correction of the simulator (at most +1.8 %)."""
    b = 0.01 * np.clip(np.degrees(slope_rad), 0.0, 90.0)
    k3 = np.clip(0.7629 * b ** 4 - 2.2215 * b ** 3 + 1.7483 * b ** 2 + 0.054 * b,
                 0.0, 0.2)
    return np.clip(svf + 0.09 * k3, 0.0, 1.0)


def static_fields(static: np.ndarray, names: List[str]) -> np.ndarray:
    """The 13 static channels from the 8 bands of static.tif."""
    g = lambda n: np.asarray(static[names.index(n)])        # noqa: E731
    h = g("height")
    h = (h - np.nanmedian(h)) / 30.0
    slope, aspect = g("slope"), g("aspect")
    mat = g("material_class")
    onehot = [(mat == c).astype(np.float32) for c in MAT_CODES]
    f = [h, slope / (math.pi / 2), np.sin(aspect), np.cos(aspect),
         g("svf"), g("albedo"), g("emissivity"), g("wind_shelter")]
    return np.nan_to_num(np.stack(f + onehot).astype(np.float32))


def to_values(q: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Values of 8-bit codes, with the formula of the dataset."""
    v = (lo + q.astype(np.float32) * np.float32((hi - lo) / 254)).astype(np.float32)
    v[q == 255] = np.nan
    return v


def quantize(v: np.ndarray) -> np.ndarray:
    """The irradiance history as the training data stored it: 8-bit codes on
    a range from 0 to the frame's maximum, decoded again."""
    top = max(float(v.max()), 1.0)
    q = np.clip(np.rint(v / top * 254), 0, 254).astype(np.uint8)
    return to_values(q, np.float64(0.0), top)


class History:
    """Irradiance history of one tile, fed with the kept hours in time order:
    k_cum, the direct and diffuse irradiance summed over the earlier kept
    hours of the same day (Wh m-2), and k_prev, that of the previous kept
    hour (W m-2), both 0 at the first kept hour of a day."""

    def __init__(self, shape):
        self.kcum = np.zeros(shape, np.float64)
        self.kprev = np.zeros(shape, np.float64)
        self.last_hy = None

    def step(self, hy: int, direct: np.ndarray, diffuse: np.ndarray):
        """Returns (k_cum, k_prev) of hour hy, then adds hour hy."""
        if self.last_hy is None or not (self.last_hy == hy - 1
                                        and self.last_hy // 24 == hy // 24):
            self.kcum[:] = 0.0
            self.kprev[:] = 0.0
        out = quantize(self.kcum), quantize(self.kprev)
        K = np.nan_to_num(direct) + np.nan_to_num(diffuse)
        self.kcum += K
        self.kprev = K.astype(np.float64)
        self.last_hy = hy
        return out


class InputBuilder:
    """Builds the input of one model for one kept hour of a tile."""

    def __init__(self, tile, config: dict):
        self.tile = tile
        self.cfg = config
        self.static = static_fields(tile.static, tile.static_names)
        self.formula = config["lsky"] == "formula"
        self.view = (sky_view_tilted(self.static[4], self.static[1] * (math.pi / 2))
                     if self.formula else None)

    def build(self, i: int, bands: Optional[Dict[str, np.ndarray]] = None,
              hist=None):
        """Input of kept frame i of the tile.

        bands: the release bands of this hour (direct, diffuse, shadowing,
        reflected_sw, longwave_sky). Bands the model hides may be missing.
        hist: (k_cum, k_prev) of this hour, for a model with history.
        Returns x (C, H, W) float16, L_sky (H, W) float32 and T_a."""
        t, st = self.tile, self.static
        H, W = st.shape[1:]
        bands = bands or {}
        zero = np.zeros((H, W), np.float32)
        b = lambda n: bands.get(n, zero)                     # noqa: E731
        if self.formula:
            lsky = (float(t.sky_emis[i]) * self.view).astype(np.float32)
        else:
            if "longwave_sky" not in bands:
                raise ValueError("this model needs the longwave_sky band")
            lsky = bands["longwave_sky"]
        el = math.radians(float(t.sun_elev[i]))
        az = math.radians(float(t.sun_azim[i]))
        slope = st[1] * (math.pi / 2)
        asp = np.arctan2(st[2], st[3])
        cos_inc = (math.sin(el) * np.cos(slope)
                   + math.cos(el) * np.sin(slope) * np.cos(az - asp))
        ones = np.ones((H, W), np.float32)
        sun = [ones * math.sin(el), ones * math.sin(az), ones * math.cos(az),
               np.clip(cos_inc, -1, 1).astype(np.float32)]
        cas = [np.nan_to_num(b("direct")) / 1000.0, np.nan_to_num(b("diffuse")) / 500.0,
               np.nan_to_num(b("shadowing"))]
        rad = [np.nan_to_num(b("reflected_sw")) / 200.0, np.nan_to_num(lsky) / LW_SCALE]
        stn = [ones * (float(t.station[s][i]) / STATION_SCALE[s]) for s in STATION_CH]
        chans = [st] + [np.stack(v) for v in (sun, cas, rad, stn)]
        if self.cfg["history"]:
            if hist is None:
                raise ValueError("this model needs the irradiance history")
            kc, kp = hist
            chans.append(np.stack([np.nan_to_num(kc) / 8000.0,
                                   np.nan_to_num(kp) / 1000.0]).astype(np.float32))
        x = np.concatenate(chans).astype(np.float16)
        if x.shape[0] != len(self.cfg["channels"]):
            raise ValueError(f"built {x.shape[0]} channels, the model expects "
                             f"{len(self.cfg['channels'])}")
        return x, np.nan_to_num(lsky).astype(np.float32), float(t.station["ta"][i])

    def needed_bands(self) -> List[str]:
        """Release bands this model reads (the hidden ones are skipped)."""
        need = [] if self.formula else ["longwave_sky"]
        for n in ("direct", "diffuse", "shadowing", "reflected_sw"):
            if n not in self.cfg["drop_inputs"]:
                need.append(n)
        if self.cfg["history"]:
            need += [n for n in ("direct", "diffuse") if n not in need]
        return need
