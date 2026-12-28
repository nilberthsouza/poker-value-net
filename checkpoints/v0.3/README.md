# Checkpoint v0.3 (river value network with hand-strength features)

`model.onnx` (42,866,222 bytes) is **not** stored in git. Check a copy with `sha256sum -c model.onnx.sha256`.
Copies: the owner's Google Drive (`poker-value-net/artifacts_hand/`) and `export/artifacts_hand/` (git-ignored).

Change from v0.2: the network also receives, per combo, hand strength percentile, equity against each range (card
removal included) and blocker share, computed inside the model by `model/handeval.py`. 10.35M parameters.

| | v0.2 | v0.3 | goal |
|---|---|---|---|
| value error, test (% pot) | 5.36 | **3.16** | |
| same decision as engine | 87% | **91%** | >92% |
| EV lost | 0.83% pot | **0.24% pot** | <0.3% |
| call-value error | 14.3% pot | **7.1% pot** | <8% |

By bet size (0.33 / 0.5 / 0.66 / 1.0 pot): same decision 93 / 92 / 91 / 84%, EV lost 0.07 / 0.16 / 0.18 / 0.65%,
call-value error 4.2 / 6.4 / 8.0 / 11.9%. Measured on 200 turn spots, IP call/fold, engine as truth.
Not measured: full-tree exploitability. Not a solver: a learned approximation for river spots only.

Train: `python -m model.run train --data "data/river_eq/shard_?????.npz" "data/river_proto/shard_?????.npz" --epochs 40 --bs 128` (GPU).
