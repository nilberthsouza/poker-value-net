# Checkpoint v0.4 (river value network, per-combo architecture)

`model.onnx` (5,962,240 bytes) is **not** stored in git. Check a copy with `sha256sum -c model.onnx.sha256`.
Copies: the owner's Google Drive (`poker-value-net/artifacts_p2_combo/`) and `export/artifacts_p2_combo/` (git-ignored).

Changes from v0.3: a new architecture (`--kind combo`, `ComboNet`) that runs the same small network on every one of
the 1326 combos and shares information between them by pooling under the two ranges; 10,000 extra training spots
with large turn bets (0.66 and 1.0 pot). 0.96M parameters (v0.3 had 10.35M).

Measured on 600 new turn spots (seed 777, never used for training), IP call/fold, engine as truth:

| | v0.2 | v0.3 | MLP + big-bet data | **v0.4** | goal |
|---|---|---|---|---|---|
| value error, test (% pot) | 5.36 | 3.16 | 3.14 | **1.06** | |
| same decision as engine | 85.9% | 89.9% | 89.9% | **92.5%** (±1.1) | >92% |
| EV lost (% pot) | 0.79 | 0.24 | 0.24 | **0.10** | <0.3 |
| call-value error (% pot) | 15.1 | 7.5 | 7.3 | **4.4** | <8 |

By bet size (0.33 / 0.5 / 0.66 / 1.0 pot): same decision 94 / 93 / 91 / 91%, EV lost 0.04 / 0.06 / 0.10 / 0.22%,
call-value error 2.4 / 3.9 / 4.9 / 7.2%.

What the experiment says: adding large-bet data alone to the old network changed almost nothing (the 3rd column);
the gain comes from the architecture. The zero-sum loss term (`--zero-sum`) slowed early training and was not used.
Not measured: full-tree exploitability. Not a solver: a learned approximation for river spots only.

Train: `python -m model.run train --kind combo --data "data/river_eq/shard_?????.npz" "data/river_proto/shard_?????.npz" "data/river_big/shard_?????.npz" --epochs 40 --bs 128` (GPU, about 2 h on a T4).
