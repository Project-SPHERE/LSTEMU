"""
Hourly 1 m maps of land surface temperature (LST) and incoming longwave
radiation (L_in) for a tile of the released data, written as GeoTIFFs.

  python predict.py --release <release> --town Maribor --days 195 --hours 14
  python predict.py --release <release> --town Ptuj --model reference --days 181 182
  python predict.py --release <release> --town Celje --days 0-364 --hours 12 --out maps

Days are 0-based days of the typical meteorological year (0 = 1 January,
195 = 15 July), hours are CET without daylight saving (0-23). Without
--hours, all hours of the chosen days are predicted for which the emulator
was trained, those with the sun at least 5 degrees above the horizon.

Models (--model):
  standalone  needs only the static fields and the station weather of the
              release (default)
  reference   more accurate, also reads the simulator's shadow, irradiance,
              reflected shortwave and sky longwave fields of each hour
  a path      any released model file

Output: <out>/<town>_<tile>_d<DDD>_h<HH>_<model>.tif with two float32 bands,
"lst" [deg C] and "l_in" [W m-2], EPSG:3794. NaN where the inputs have no
data and in the outer 32 pixels of the tile, where the network lacks spatial
context and which the paper left out of all evaluations (--edge 0 keeps
them).
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from lst_emulator.inputs import History, InputBuilder
from lst_emulator.model import load_model
from lst_emulator.release import ReleaseTile, find_tiles, import_decoder
from lst_emulator.run import pick_device, predict_frame

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_days(items):
    out = []
    for it in items:
        if "-" in it:
            a, b = it.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(it))
    bad = [d for d in out if not 0 <= d <= 364]
    if bad:
        raise SystemExit(f"days must lie in 0-364: {bad}")
    return sorted(set(out))


def write_tif(path, lst, lin, t: ReleaseTile, tags: dict) -> None:
    import rasterio
    from rasterio.transform import Affine
    with rasterio.open(path, "w", driver="GTiff", width=t.W, height=t.H, count=2,
                       dtype="float32", crs=t.crs, transform=Affine(*t.transform[:6]),
                       nodata=np.nan, compress="deflate", predictor=3,
                       tiled=True) as w:
        w.write(lst.astype(np.float32), 1)
        w.write(lin.astype(np.float32), 2)
        w.set_band_description(1, "lst")
        w.set_band_description(2, "l_in")
        w.update_tags(1, units="deg C")
        w.update_tags(2, units="W m-2")
        w.update_tags(**tags)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="folder of the released data")
    ap.add_argument("--town", required=True)
    ap.add_argument("--model", default="standalone",
                    help="standalone, reference or the path of a model file")
    ap.add_argument("--days", nargs="+", required=True,
                    help="0-based days of the year, single or ranges (181-211)")
    ap.add_argument("--hours", nargs="*", type=int, default=None,
                    help="hours of the day, CET (default: all daytime hours)")
    ap.add_argument("--out", default="predictions")
    ap.add_argument("--decoder", default=None,
                    help="folder of sfc.py (default <release>/_tools)")
    ap.add_argument("--device", default=None, help="cuda or cpu")
    ap.add_argument("--no-amp", action="store_true", help="full precision on the GPU")
    ap.add_argument("--edge", type=int, default=None,
                    help="border of the tile written as NaN, in pixels "
                         "(default 32, as in the paper, 0 keeps the whole tile)")
    a = ap.parse_args()

    days = parse_days(a.days)
    path = (os.path.join(HERE, "models", a.model + ".pt")
            if a.model in ("standalone", "reference") else a.model)
    name = os.path.splitext(os.path.basename(path))[0]
    device = pick_device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    model, cfg = load_model(path, device)
    edge = cfg.get("edge", 32) if a.edge is None else max(a.edge, 0)

    sfc = import_decoder(a.release, a.decoder)
    tiles = find_tiles(a.release, [a.town])
    os.makedirs(a.out, exist_ok=True)
    for town, tile in tiles:
        t = ReleaseTile(a.release, town, tile, sfc, elev_min=cfg.get("elev_min", 5.0))
        ib = InputBuilder(t, cfg)
        bands = ib.needed_bands()
        static_ok = np.isfinite(t.static).all(0)
        if edge:
            static_ok[:edge], static_ok[-edge:] = False, False
            static_ok[:, :edge], static_ok[:, -edge:] = False, False
        wanted = {(d, h) for d in days for h in (a.hours if a.hours is not None else range(24))}
        kept = {(hy // 24, hy % 24) for _i, hy in t.hours(days)}
        skipped = sorted(wanted - kept)
        if a.hours is not None and skipped:
            print(f"{t.name}: skipped {len(skipped)} hours with the sun below "
                  f"{cfg.get('elev_min', 5.0):g} deg, for which the emulator was not "
                  f"trained: " + ", ".join(f"d{d:03d} h{h:02d}" for d, h in skipped[:8])
                  + (" ..." if len(skipped) > 8 else ""))
        hist = History((t.H, t.W)) if cfg["history"] else None
        n, t0 = 0, time.time()
        for i, hy, v in t.frames(bands, days):
            h = hist.step(hy, v["direct"], v["diffuse"]) if hist else None
            d, hr = hy // 24, hy % 24
            if (d, hr) not in wanted:
                continue
            x, lsky, ta = ib.build(i, v, h)
            lst, lin = predict_frame(model, x, lsky, ta, device, amp)
            ok = static_ok.copy()
            if "direct" in v:
                ok &= np.isfinite(v["direct"])
            lst[~ok], lin[~ok] = np.nan, np.nan
            fo = {f: float(t.forcing[f][hy]) for f in t.forcing}
            dst = os.path.join(a.out, f"{t.name}_d{d:03d}_h{hr:02d}_{name}.tif")
            write_tif(dst, lst, lin, t, dict(model=name, day_of_year=d, hour=hr,
                                             hour_of_year=hy,
                                             **{f"forcing_{k}": v_ for k, v_ in fo.items()}))
            n += 1
        print(f"{t.name}: {n} maps written to {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
