"""Regenerates notebooks/01_train_value_net.ipynb."""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
 md("# 01 - Train the value network\nApproximates a poker solver's per-hand values (river, heads-up). It is an approximation, not a solver.\n\nRuns locally or on Colab. On Colab, first run `!git clone <repo-url> && %cd poker-value-net && pip install -r requirements.txt`."),
 code("""import os, sys, json, glob
sys.path.insert(0, os.path.abspath('..') if os.path.exists('../poker_notation') else '.')
if os.path.exists('../poker_notation'): os.chdir('..')

# --- parameters -------------------------------------------------------------
DATA = ['data/river_smoke/shard_?????.npz']   # add 'data/river_proto/shard_?????.npz' for the prototype set
EPOCHS = int(os.environ.get('EPOCHS', 30))
SEED = 0
OUT = os.environ.get('OUT', 'runs/notebook')
LEARNING_CURVE = os.environ.get('LEARNING_CURVE', '1') == '1'
os.makedirs(OUT, exist_ok=True)"""),
 md("## 1. Load data and validate the schema\nShards carry `schema_version`; a different major version is rejected. Spots are also validated against `schemas/spot.schema.json`."),
 code("""import numpy as np, jsonschema
from model.data import load_shards, board_key
from poker_notation import index_to_combo
from export.export import combos_hash

d = load_shards(DATA)
print(len(d), 'spots; converged only; strata:', dict(zip(*np.unique(d.stratum, return_counts=True))))

schema = json.load(open('schemas/spot.schema.json'))
for i in range(0, len(d), max(1, len(d)//50)):          # validate a sample of 50 spots
    n = int((d.board[i] >= 0).sum())
    from poker_notation import index_to_card
    jsonschema.validate({'schema_version': '1.0', 'street': 'river', 'board': [index_to_card(int(c)) for c in d.board[i][:n]],
        'pot': float(d.pot[i]), 'stacks_effective': float(d.stack[i]), 'range_oop': d.w_oop[i].tolist(),
        'range_ip': d.w_ip[i].tolist(), 'bet_sizes': [float(x) for x in d.bets[i] if x == x], 'to_act': 'oop'}, schema)
print('schema ok; combo table hash', combos_hash()[:12])"""),
 md("## 2. Split by board\n80/10/10 by board (equal up to suit renaming never crosses sets) plus a *hard* set: extreme SPR on rare textures, whose boards are removed from every other set."),
 code("""from model.data import split_by_board
split = split_by_board(d, seed=SEED)
print({k: len(v) for k, v in split.items()})
keys = {k: {board_key(d.board[i]) for i in v} for k, v in split.items()}
assert not (keys['train'] & keys['val'] or keys['train'] & keys['test'] or keys['val'] & keys['test'] or keys['hard'] & keys['train'])
print('no board shared between sets')"""),
 md("## 3. Model\nResidual MLP (dense + LayerNorm + residual). A latent-attention model over per-combo card embeddings (`model/nets.py: CardAttn`) was compared in `python -m model.run compare` and was worse and ~20x slower on the short experiment, so the MLP is used."),
 code("""from model.nets import build
m = build('resmlp')
print(sum(p.numel() for p in m.parameters()), 'parameters')
m"""),
 md("## 4. Train\nHuber loss weighted by range weight (zero-weight combos do not count), random suit permutation as augmentation, AdamW + one-cycle schedule, early stopping on validation, best checkpoint saved."),
 code("""from model.train import train, evaluate
r = train(d, split, kind='resmlp', epochs=EPOCHS, seed=SEED, ckpt=f'{OUT}/best.pt')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
h = r['history']
plt.plot([x['epoch'] for x in h], [x['val_wmae_pct_pot'] for x in h]); plt.xlabel('epoch'); plt.ylabel('val wMAE (% pot)')
plt.savefig(f'{OUT}/val_curve.png', dpi=100); plt.show()"""),
 md("## 5. Evaluate and learning curve\nMetric: range-weighted mean absolute error of the values, in % of the pot. `by_stratum` is per board texture. The exploitability of a strategy that uses this network as a terminal value is **not** measured yet (roadmap)."),
 code("""res = {'test': evaluate(r['model'], d, split['test']), 'hard': evaluate(r['model'], d, split['hard']) if len(split['hard']) else None,
       'val_best': r['best_val'], 'params': r['params'], 'n_train': r['n_train'], 'seconds': r['seconds'], 'history': h}
json.dump(res, open(f'{OUT}/results.json', 'w'), indent=2)
print(json.dumps({k: res[k] for k in ('test', 'hard')}, indent=2))"""),
 code("""if LEARNING_CURVE:
    from model.train import learning_curve
    lc = learning_curve(d, split, kind='resmlp', epochs=max(5, EPOCHS // 2), seed=SEED)
    json.dump(lc, open(f'{OUT}/learning_curve.json', 'w'), indent=2)
    for row in lc: print(row)
    plt.plot([x['n_train'] for x in lc], [x['val_wmae_pct_pot'] for x in lc], 'o-'); plt.xscale('log')
    plt.xlabel('training spots'); plt.ylabel('val wMAE (% pot)'); plt.savefig(f'{OUT}/learning_curve.png', dpi=100); plt.show()
    print('If the metric still falls when the data doubles, generate more data.')"""),
 md("## 6. Export\nONNX (`model.onnx`, main format), TorchScript (`model.pt`) and `model_card.json`. Then check that the ONNX output matches PyTorch."),
 code("""from export.export import export
from export.verify import verify
ds_info = {'spots': len(d), 'schema_version': '1.0', 'sources': DATA, 'seed_split': SEED}
card = export(f'{OUT}/best.pt', f'{OUT}/artifacts', f'{OUT}/results.json', ds_info)
print(verify(f'{OUT}/best.pt', f'{OUT}/artifacts', DATA, n=16))"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "notebooks/01_train_value_net.ipynb")
print("written")
