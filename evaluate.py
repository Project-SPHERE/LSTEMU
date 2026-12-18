"""
Reproduces the test results of the released emulators in the paper.

Both models are evaluated on the test strips (the eastern 15 % of the columns,
without a 32-pixel border) of the same random 10 % of the kept hours of the 13
tiles as in the paper. The models were trained on the western 70 % of the
columns, so the test pixels are new locations.

  python evaluate.py --release <release>
  python evaluate.py --release <release> --towns Ptuj Celje
  python evaluate.py --release <release> --models models/standalone.pt

The test frames are drawn over all tiles of the release folder in a fixed
order, so keep all 13 tiles there, also when evaluating only some towns.
The results of the paper are in paper_evaluation.json.

Decoding the hourly bands takes most of the time: about 10 to 15 minutes per
tile on a 16-core computer, about 3 hours for all 13 tiles. A GPU is used
when available.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

from lst_emulator.inputs import BANDS_LABELS, History, InputBuilder
from lst_emulator.metrics import Stats, test_mask
from lst_emulator.model import load_model
from lst_emulator.release import ReleaseTile, find_tiles, import_decoder
from lst_emulator.run import pick_device, predict_frame

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODELS = [os.path.join(HERE, "models", "reference.pt"),
                  os.path.join(HERE, "models", "standalone.pt")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="folder of the released data")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--towns", nargs="*", default=None, help="default: all 13")
    ap.add_argument("--decoder", default=None, help="folder of sfc.py "
                    "(default <release>/_tools)")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--no-amp", action="store_true",
                    help="full precision on the GPU (the paper used mixed precision)")
    ap.add_argument("--data-frac", type=float, default=0.1,
                    help="share of the kept hours tested, drawn as in the paper (0.1)")
    ap.add_argument("--frame-seed", type=int, default=0,
                    help="seed of that draw (paper: 0)")
    ap.add_argument("--out", default="evaluation.json")
    a = ap.parse_args()

    device = pick_device(a.device)
    amp = device.type == "cuda" and not a.no_amp
    models = []
    for p in a.models:
        m, cfg = load_model(p, device)
        name = os.path.splitext(os.path.basename(p))[0]
        if name in [n for n, _, _ in models] or name == "best":
            name = os.path.basename(os.path.dirname(os.path.abspath(p)))
        models.append((name, m, cfg))
    data_frac, frame_seed = a.data_frac, a.frame_seed
    print(f"device {device}{' with mixed precision' if amp else ''}, models "
          + ", ".join(n for n, _, _ in models))

    sfc = import_decoder(a.release, a.decoder)
    all_tiles = find_tiles(a.release)
    # the frame subset is drawn over all tiles in order, as in training
    rng = np.random.default_rng(frame_seed)
    subsets = {}
    for town, tile in all_tiles:
        t = ReleaseTile(a.release, town, tile, sfc, read_static=False)
        subsets[t.name] = set(np.where(rng.random(t.n) < data_frac)[0].tolist())
    todo = find_tiles(a.release, a.towns)

    stats = {n: Stats() for n, _, _ in models}
    per_town = {n: defaultdict(Stats) for n, _, _ in models}
    t_start = time.time()
    for town, tile in todo:
        t0 = time.time()
        t = ReleaseTile(a.release, town, tile, sfc)
        builders = [InputBuilder(t, cfg) for _, _, cfg in models]
        bands = list(dict.fromkeys(list(BANDS_LABELS)
                                   + [b for ib in builders for b in ib.needed_bands()]
                                   + ["diffuse"]))
        hist = History((t.H, t.W)) if any(c["history"] for _, _, c in models) else None
        sub = subsets[t.name]
        n_done = 0
        for i, hy, v in t.frames(bands):
            h = hist.step(hy, v["direct"], v["diffuse"]) if hist else None
            if i not in sub:
                continue
            lst = v["lst"]
            lin = v["longwave_sky"] + v["longwave_surr"]
            valid = np.isfinite(lst) & np.isfinite(lin) & np.isfinite(v["direct"])
            for (name, model, cfg), ib in zip(models, builders):
                x, lsky, ta = ib.build(i, v, h if cfg["history"] else None)
                pt, pl = predict_frame(model, x, lsky, ta, device, amp)
                m = test_mask(valid.copy(), cfg["edge"])
                pred, true = {"ts": pt, "lin": pl}, {"ts": lst, "lin": lin}
                stats[name].add(pred, true, m)
                per_town[name][town].add(pred, true, m)
            n_done += 1
        print(f"{t.name}: {n_done} test frames ({(time.time() - t0) / 60:.1f} min)",
              flush=True)

    out = {"release": a.release, "towns": [tw for tw, _ in todo],
           "data_frac": data_frac, "frame_seed": frame_seed,
           "device": str(device), "amp": amp,
           "minutes": round((time.time() - t_start) / 60, 1), "models": {}}
    print()
    print(f"{'model':14} {'RMSE LST':>9} {'R2 LST':>7} {'RMSE L_in':>10} {'R2 L_in':>8}")
    for name, _, _ in models:
        r = stats[name].result()
        out["models"][name] = dict(r, per_town={tw: s.result() for tw, s in
                                                sorted(per_town[name].items())})
        if not r:
            print(f"{name:14} no test pixels")
            continue
        print(f"{name:14} {r['rmse_ts']:7.2f} K {r['r2_ts']:7.3f} "
              f"{r['rmse_lin']:6.2f} W/m2 {r['r2_lin']:7.3f}")
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"written {a.out}")


if __name__ == "__main__":
    main()
