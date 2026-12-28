# poker-value-net

**EN** | [PT](#português)

A value network that approximates, in milliseconds, what a poker solver computes in seconds to hours:
the expected value of every hand in a heads-up No-Limit Hold'em spot. It also defines a neutral,
versioned notation for spots and solver labels that other projects can use.

> **Scope.** This project *approximates* a solver. It is not a solver and does not guarantee optimal
> play. Current model: river only, heads-up, no rake, trained on a small dataset, not accurate enough to replace a solver (see Results).

## How it works
Supervised learning on solver outputs (the DeepStack idea of a *value network*), not reinforcement
learning. A solver labels many river spots (random ranges, plus ranges taken from solved turn equilibria); a residual MLP learns spot (board, pot, stack,
bet sizes, both 1326-combo ranges) -> value of each combo, in fractions of the pot.

## Install
```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```
Python 3.10+. Notation and inference need only `numpy` (+ `onnxruntime` to run the model).

## Layout
| path | content |
|---|---|
| `docs/SPEC.md`, `schemas/` | notation spec 1.0, JSON Schemas, `combos.json` (the 1326-combo table) |
| `poker_notation/` | cards, combos, range text <-> vectors, suit isomorphism |
| `adapters/gto_advisor.py` | the only code that knows the gtoadvisor-engine CLI format |
| `datagen/` | board/range/economy samplers, solver interface, shard generators (`generate`, `generate_eq`) |
| `tools/decision_impact.py` | decision-level evaluation against the engine (turn spots) |
| `model/` | data split, networks, training, experiments (`python -m model.run`) |
| `export/` | ONNX / TorchScript export, `model_card.json`, `verify`, inference helper |
| `notebooks/01_train_value_net.ipynb` | end-to-end notebook (load, split, train, evaluate, export) |
| `notebooks/02_train_on_colab.ipynb` | training on a Colab GPU from zips kept in Google Drive (paths are the owner's) |
| `checkpoints/` | versioned model metadata (card, results, checksums); the weights themselves are not in git |

## Notation (summary)
Cards `As`, index `rank*4+suit` (ranks `23456789TJQKA`, suits `cdhs`). Combos: 1326, index
`hi*(hi-1)/2+lo`. Ranges: 1326 weights in [0,1], not normalised. Values: fractions of the pot, pot and
stacks in bb. Positions: `oop` / `ip`. Full text: [docs/SPEC.md](docs/SPEC.md).

## Generate data, train, evaluate, export
Needs a built `gtoadvisor-engine` executable (or another backend implementing `Solver.solve`).
```bash
export GTOADVISOR_ENGINE=/path/to/gtoadvisor-engine          # Windows: set it to the .exe
python -m datagen.generate --out data/river_smoke --n 5000 --seed 0
python -m datagen.generate_eq --out data/river_eq --n 32000 --seed 7      # ranges from turn equilibria
python -m model.run train --data "data/river_smoke/shard_?????.npz" --out runs/proto
python -m model.run curve --data "data/river_smoke/shard_?????.npz" --out runs/proto
python -m export.export --ckpt runs/proto/best.pt --results runs/proto/results.json --out export/artifacts
python -m export.verify --ckpt runs/proto/best.pt --dir export/artifacts
python -m tools.decision_impact --model export/artifacts/model.onnx --n 200 --out runs/decision
```
Generation is seeded, parallel (default 4 workers; each solve can use hundreds of MB) and resumable
(finished shards are skipped). Datasets and weights are not committed: publish them with GitHub
Releases or Hugging Face Hub and link them here.

## Results (prototype)
Train/val/test split by board (suit-isomorphic boards never cross sets; spots that share a 4-card turn
board stay together). Metric: range-weighted mean absolute error of the values, in % of the pot. A
constant guess gives 36%.

**1. Random ranges** (first prototype): test error 11.0% with 8,332 training spots, 6.8% with 29,593.
The error was still falling steeply when the data doubled (learning curve 26% -> 19% -> 16% -> 11% for
1.5k / 3.8k / 7.5k / 15k spots).

**2. Does the error matter for decisions? (`tools/decision_impact.py`)** On 200 random turn spots, IP
faces a bet. The engine solves turn + river and gives the true value of calling; the network replaces the
river subtree (average over river cards, ranges from the equilibrium) and we compare the call/fold
decision with the true one. The network trained on random ranges looked fine in (1) but failed here,
because equilibrium ranges are narrow and polarised, unlike the random ones:

| model | same decision as engine | EV lost by using it | error of the call value |
|---|---|---|---|
| random ranges only (29.6k spots) | 83% | 2.2% of pot | 27.8% of pot |
| + turn-equilibrium ranges (40k spots) | 85% | 1.05% of pot | 16.6% of pot |
| **132k spots (32k equilibrium + 100k random), Colab T4 (checkpoint v0.2)** | **87%** | **0.83% of pot** | **14.3% of pot** |
| **+ hand-strength features, same data (checkpoint v0.3)** | **91%** | **0.24% of pot** | **7.1% of pot** |
| goal | >92% | <0.3% | <8% |
| reference: always call / always fold | - | 5.7% / 41.6% | - |

The table above is the 200-spot test. The same models on **600 new spots** (seed 777, never trained on; standard error ~1.1-1.4 points):

| model | same decision | EV lost | call-value error |
|---|---|---|---|
| v0.2 | 85.9% | 0.79% of pot | 15.1% |
| v0.3 | 89.9% | 0.24% | 7.5% |
| v0.3 architecture + 10k large-bet spots | 89.9% | 0.24% | 7.3% |
| **per-combo network (checkpoint v0.4)** | **92.5%** | **0.10%** | **4.4%** |
| goal | >92% | <0.3% | <8% |

Checkpoint v0.4 (`checkpoints/v0.4/`, weights not in git, 6 MB) runs one small network on each of the 1326 combos and
shares information through pooling under each range (`model/nets.py: ComboNet`, 0.96M parameters, a tenth of v0.3).
Value error on the mixed test set: 1.06% (hard set 1.24%). All three decision goals are met by the point estimate;
same-decision agreement is 92.5% +/- 1.1, so it is above the goal but not by a wide margin. Pot-size bets improved the
most (84% -> 91% same decision). Adding large-bet data to the old network changed almost nothing: the gain is from the
architecture. A zero-sum loss term (`--zero-sum`) was tried and not used (it slowed training). Full-tree
exploitability is still not measured; this is not a solver.

By bet size (0.33 / 0.5 / 0.66 / 1.0 pot), checkpoint v0.3: 93 / 92 / 91 / 84% same decision, 0.07 / 0.16 / 0.18 / 0.65% EV
lost, 4.2 / 6.4 / 8.0 / 11.9% call-value error (v0.2: 92 / 88 / 86 / 80% and 8.1 / 11.7 / 17.1 / 24.6%).
Checkpoint v0.3 (`checkpoints/v0.3/`, weights not in git) feeds the net, per combo, hand-strength percentile, equity
against each range (card removal included) and blocker share, computed inside the model (`model/handeval.py`, tested
against an independent evaluator and brute-force equity). Value error on the mixed test set: 3.2% (hard set 4.7%);
v0.2 had 5.4% (7.3%). Two of the three decision goals are met (EV lost, call-value error); same-decision agreement is
91% against the >92% goal, and pot-size bets (84%) are the remaining weak spot. Full-tree exploitability is still not measured.

**Known limitations:** river only; heads-up; no rake; at most 4 bet sizes; **not accurate enough to
replace a solver** (16.6% error on the call value; big bets are worst); the decision test covers only IP's
call/fold against one bet size with no raises, not full-tree exploitability; ranges come from synthetic
generators; training on all 132k spots needs more RAM than the development machine has, so it was done on a Colab T4
(`notebooks/` and the plain `python -m model.run train` command both work there; the GPU is used when available).

## Use it from other projects (gto-advisor included)
The model needs only the spec and ONNX; it does not depend on gto-advisor. Input: `features`
`(batch, 2714)`, output: `cfv` `(batch, 2, 1326)` (OOP, IP), fractions of the pot. Ignore combos whose
range weight is 0. Details in `export/artifacts/model_card.json`.
```python
import onnxruntime as ort
from export.infer import predict_cfv

session = ort.InferenceSession("export/artifacts/model.onnx")
spot = {...}  # a spot in the spec format (docs/SPEC.md section 5)
cfv = predict_cfv(session, spot)   # {"cfv_oop": [...1326], "cfv_ip": [...1326]}
```
The gto-advisor desktop app is Tauri 2 + React + Rust, so it could use `onnxruntime-web` in the UI or
the `ort` crate in a Tauri command. These sketches are **not tested yet**; build the 2714-vector exactly
as `export/infer.py` does.
```js
// onnxruntime-web (untested sketch)
const s = await ort.InferenceSession.create("model.onnx");
const out = await s.run({ features: new ort.Tensor("float32", featureArray, [1, 2714]) });
const cfv = out.cfv.data; // [2 * 1326]: OOP then IP
```
Adapter for gtoadvisor-engine: `adapters/gto_advisor.py` (spec spot <-> engine request/label).

## Contributing, license, roadmap
Issues and pull requests are welcome; run `pytest` first. MIT license ([LICENSE](LICENSE)).
Roadmap (in order): a per-combo architecture (shared weights over combos) and a zero-sum auxiliary loss; more bet sizes/lines (pot-size bets) and iterated data generation; turn and flop;
full-tree exploitability; Deep CFR to generate data without an external solver (future work).

---

## Português

Uma rede de valor que aproxima, em milissegundos, o que um solver de poker calcula em segundos ou horas:
o valor esperado de cada mão num spot de Texas Hold'em No-Limit heads-up. O projeto também define uma
notação neutra e versionada para spots e rótulos de solver, que outros projetos podem usar.

> **Escopo.** Este projeto *aproxima* um solver. Não é um solver e não garante estratégia ótima.
> Modelo atual: só river, heads-up, sem rake, treinado com poucos dados (veja Resultados).

**Como funciona:** aprendizado supervisionado sobre saídas de solver (a ideia de *value network* do
DeepStack), não aprendizado por reforço. Um solver rotula muitos spots de river aleatórios; um MLP
residual aprende spot (board, pot, stack, tamanhos de aposta, os dois ranges de 1326 combos) -> valor de
cada combo, em fração do pot.

**Instalação:** `pip install -r requirements.txt` e `pytest` (Python 3.10+).
**Estrutura, notação, comandos de geração/treino/exportação:** os mesmos da seção em inglês acima.

**Resultados (protótipo):** erro médio absoluto ponderado pelo range, em % do pot (um valor constante dá 36%).
Treinada só com ranges sorteados, a rede chegou a 6,8% no teste, mas isso enganava: medindo decisões em 200 spots de
turn (`tools/decision_impact.py`, IP paga ou desiste contra uma aposta, com o engine como verdade), ela acertava 83%
das decisões e perdia 2,2% do pot, porque os ranges de equilíbrio são estreitos e diferentes dos sorteados. Treinando
também com ranges de equilíbrio do turn (`datagen/generate_eq.py`) e com 132 mil spots numa GPU T4 (checkpoint v0.2) a 87% / 0,83% / 14,3%. Com features de força da mão por combo (percentil, equity contra cada range,
blockers; checkpoint v0.3, `checkpoints/v0.3/`), chegou a **91% de decisões iguais, 0,24% do pot perdido e 7,1% de erro
no valor de pagar** (meta: mais de 92%, menos de 0,3% e menos de 8%; sempre pagar perde 5,7%, sempre desistir 41,6%). Apostas pequenas
(0,33 pot) ficam em 93%, apostas de 1 pot em 84%. **Ainda não é preciso o bastante para substituir um solver**, e a
exploitability da árvore completa **não foi medida**.

**Checkpoint v0.4 (`checkpoints/v0.4/`):** uma rede pequena aplicada a cada um dos 1326 combos, com troca de informação por
pooling sob cada range (`ComboNet`, 0,96 milhão de parâmetros, um décimo do v0.3), mais 10 mil spots com apostas grandes.
Em **600 spots novos** (semente 777, nunca usados no treino): **92,5% de decisões iguais (±1,1), 0,10% do pot perdido e 4,4% de erro
no valor de pagar**, contra 89,9% / 0,24% / 7,5% do v0.3 e 85,9% / 0,79% / 15,1% do v0.2. As três metas foram atingidas pela
estimativa pontual; os 92,5% estão acima dos 92%, mas sem folga grande. Apostas de 1 pot subiram de 86% para 91%. Só acrescentar
dados de aposta grande à rede antiga não mudou quase nada: o ganho vem da arquitetura. A perda de soma zero foi testada e
não usada (atrasou o treino). Continua **não sendo um solver**, e a exploitability da árvore completa não foi medida.

**Integração:** use o ONNX (`export/artifacts/model.onnx`) com `onnxruntime` em Python
(`export/infer.py`), `onnxruntime-web` em JavaScript ou o crate `ort` em Rust (o gto-advisor é
Tauri 2 + React + Rust). Os exemplos em JS/Rust ainda não foram testados.

**Contribuir e licença:** contribuições são bem-vindas; rode `pytest` antes. Licença MIT.
