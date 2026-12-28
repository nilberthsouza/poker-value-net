# Checkpoint v0.2 (river value network, prototype)

`model.onnx` (27.8 MB) is **not** stored in git (see the root README: weights go to Releases / Hugging Face Hub).
This folder keeps everything needed to identify and audit it:

| file | content |
|---|---|
| `model.onnx.sha256` | checksum of the ONNX file (27,832,912 bytes) |
| `model_card.json` | inputs/outputs, metrics, training data, decision-level results, limitations |
| `results.json` | training run: test/hard/val error, per-texture error, per-epoch history |
| `decision_impact.json` | `tools/decision_impact.py` on 200 turn spots against the engine |

Where the file lives today: the owner's Google Drive (`poker-value-net/artifacts/model.onnx`) and a local copy in
`export/artifacts_colab/` (git-ignored). Check a copy with `sha256sum -c model.onnx.sha256`.

Status: **not yet accurate enough to replace a solver** (87% same call/fold decision as the engine, 0.83% of the pot lost,
14.3% error on the call value; goal: >92%, <0.3%, <8%). Trained with `notebooks`-compatible code on a Colab T4:
`python -m model.run train --data "data/river_eq/shard_?????.npz" "data/river_proto/shard_?????.npz" --epochs 40 --bs 128`.
