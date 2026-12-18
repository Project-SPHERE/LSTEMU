# LSTEMU

This implementation is supplementary material for the paper *Physics-Informed Deep Learning Emulation of High-Resolution Urban Land Surface Temperature* by Marko Bizjak, Niko Lukač, Jihui Yuan and Andreas Holzinger (University of Maribor, Osaka Metropolitan University, BOKU University Vienna), under review.

**Version: 1.0**

## Description

Deep learning emulator of the hourly land surface temperature (LST) at 1 m, trained on simulations of [LSTGPU](https://github.com/SAMPA-Project/LSTGPU) for 13 Slovenian towns over a typical meteorological year. A U-Net of depth 4 (4.33 M parameters, receptive field of about 230 m) predicts the LST and the incoming longwave radiation (L_in) of a 1 km tile for every daylight hour, with the sun at least 5° above the horizon. Physics enters the released models in two ways.

- **Residual formulation.** The output heads predict LST as an anomaly from the air temperature, LST = T_a + ΔT, and L_in as a correction to its sky component, L_in = L_sky + ΔL.
- **Irradiance history.** The irradiance summed over the earlier hours of the day and that of the previous hour carry the memory of the heat stored in the materials.

Two models are released.

- **`reference`** takes the static fields of the tile, the station weather, the irradiance history and the shadow, direct, diffuse, reflected shortwave and sky longwave fields of the simulator.
- **`standalone`** takes only the static fields and the station weather, and computes the sky longwave with the formula of the simulator.

## Installation

Requires Python 3.10 or newer. A GPU is recommended.

```bash
git clone https://github.com/Project-SPHERE/LSTEMU
cd LSTEMU
pip install -r requirements.txt
```

## Running

```
python predict.py --release <dir> --town <Town> --days <days> [options]
```

`--help` lists every option. The ones that matter for a run are `--days` (days of the year counted from 0, single days or ranges such as `181-211`), `--hours` (hours of the day in CET without daylight saving, by default all daylight hours of the chosen days), `--model` (`standalone`, the default, or `reference`), `--out` (the output folder, `predictions` by default) and `--edge` (the border of the tile written as NaN, 32 pixels by default as in the paper, 0 keeps the whole tile).

## Inputs

The emulator runs on the simulated data of the paper, available at [dataset link]. Keep the layout of the data record.

```
<dir>/_tools/sfc.py                     decoder of the .sfc files
<dir>/<Town>/<x>_<y>/static.tif         static fields of the tile
<dir>/<Town>/<x>_<y>/days_000-030.sfc   hourly results and station weather, one file per month
...
```

The towns are Celje, Domzale, Kamnik, Koper, Kranj, Ljubljana, Maribor, Murska_Sobota, Nova_Gorica, Novo_mesto, Ptuj, Slovenska_Bistrica and Vrhnika, with one tile each.

## Output

In `--out`, one raster per predicted hour, `<Town>_<x>_<y>_dDDD_hHH_<model>.tif` (DDD = day of the year from 0, HH = hour), with two 32-bit float bands at 1 m in EPSG:3794 (Slovenia 1996 / D96/TM), `lst` (°C) and `l_in` (W m-2). Cells without data and the border of the tile, where the network lacks spatial context, are NaN.

## Example

```bash
python predict.py --release <dir> --town Maribor --days 195 --hours 14
python predict.py --release <dir> --town Ptuj --model reference --days 181-187
```

The first command writes the standalone map of Maribor for 15 July at 14 h, `predictions/Maribor_549_157_d195_h14_standalone.tif`. The second writes the reference maps of every daylight hour in the first week of July in Ptuj. The network needs about 12 ms per map on an RTX 4090 and a few seconds on a CPU. The reference model also decodes the hourly fields of the simulator, which takes about half a minute per month on a computer with several cores.

## Evaluation

```bash
python evaluate.py --release <dir>
```

This evaluates both models on the test strips of the paper, the eastern 15 % of the columns of a fixed random 10 % of the daylight hours (5,319 frames), and writes the results, also per town, to `evaluation.json`. The models were trained on the western 70 % of the columns of all daylight hours, so the test pixels are new locations. Keep all 13 tiles in `<dir>`, since the test hours are drawn over all of them. With a GPU and 16 cores the evaluation takes about 3 hours, mostly for decoding. The results of the paper are in `paper_evaluation.json`.

| Model | RMSE LST | R² LST | RMSE L_in |
|---|---|---|---|
| `reference` | 1.08 K | 0.804 | 1.66 W m-2 |
| `standalone` | 1.42 K | 0.652 | 2.07 W m-2 |

## Source layout

| Path | Contents |
|---|---|
| `predict.py` | hourly maps of LST and L_in as GeoTIFFs |
| `evaluate.py` | test results of the paper |
| `paper_evaluation.json` | the results of `evaluate.py` in the paper, also per town |
| `models/` | the two released models, weights and configuration, loaded with `weights_only=True` |
| `lst_emulator/model.py` | the U-Net with the residual heads |
| `lst_emulator/inputs.py` | the input channels, the sky longwave formula and the irradiance history |
| `lst_emulator/release.py` | reading of the data, solar position and daylight hours |
| `lst_emulator/metrics.py` | test strips, RMSE and R² |
| `lst_emulator/run.py` | running a model on one hour |

## Acknowledgement

The authors acknowledge financial support from the Slovenian Research and Innovation Agency (Research Project No. J7-70247 SPHERE, and Research Core Funding No. P2-0041).

## Licence

The code and the trained models are licensed under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (`LICENSE`). You may use, modify and share them for any noncommercial purpose, including research and teaching, provided you keep the `Required Notice` line of `LICENSE` and cite the paper above. Commercial use needs the authors' permission. The simulated data are not part of this repository and keep the licence stated in their data record.
