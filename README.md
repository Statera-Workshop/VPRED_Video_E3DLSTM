# VPRED_Video_E3DLSTM

**PAI-SG Phase 11 `E3D-LSTM` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| E3D-LSTM | `prediction.world_dynamics` | self_supervised (future frames are the target) | from_scratch, S budget | pass | 0.759 | 5 / 5 |

## Method

3D-convolutional gates and attention recall over past cell states.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Wang et al., Eidetic 3D LSTM: A model for video prediction and beyond, ICLR 2019

## Results

Data: Moving-FL36: two FashionLetters36 object crops moving with constant velocity and bouncing, 64x64 grey, observe 5 frames, predict 5; 512 fixed test sequences.

Value: skill = 1 - MSE / MSE of repeating the last observed frame (higher is better, 0 = no gain).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `vp_e3dlstm` | 0.759 | 0.000 | 0.000 | 1.642 -> 0.903 | pass |
| 778 | `vp_e3dlstm_s778` | 0.731 | 0.000 | 0.000 | 1.911 -> 0.982 | pass |
| 779 | `vp_e3dlstm_s779` | 0.732 | 0.000 | 0.000 | 1.715 -> 0.983 | pass |
| 780 | `vp_e3dlstm_s780` | 0.737 | 0.000 | 0.000 | 1.705 -> 0.976 | pass |
| 781 | `vp_e3dlstm_s781` | 0.734 | 0.000 | 0.000 | 1.730 -> 0.982 | pass |

All 5 finished seeds: mean 0.739, range 0.731 - 0.759 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| params | 1181296 |
| bs | 32 |
| eval_mse_model | 0.0092 |
| eval_mse_copy_last | 0.0381 |
| eval_mse_per_step | [0.0056, 0.0075, 0.0093, 0.0109, 0.0126] |
| train_min | 19.0 |
| peak_vram_gb | 0.77 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `vp_e3dlstm_model.pth` (4.7 MB), SHA-256 `9f60acf69464dc13365debe1d16ac1c4d142618da145f9733ff7a5463dbe3234`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vpred.py --model e3dlstm --minutes 25 --name vp_e3dlstm
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
