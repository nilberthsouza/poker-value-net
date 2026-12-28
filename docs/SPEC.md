# Poker notation spec, version 1.0

A neutral, versioned format for heads-up Texas Hold'em No-Limit postflop spots and solver labels.
It does not depend on any solver or application. Reference code: `poker_notation/`. JSON Schemas:
`schemas/`. Every data file carries `schema_version`; a breaking change raises the major version.

## 1. Scope
Heads-up, no rake, one effective stack, flop/turn/river. Positions are `oop` and `ip` only.
Values are fractions of the pot, pot and stacks are in big blinds (bb).

## 2. Cards
Two characters: rank `23456789TJQKA` then suit `cdhs` (`As`, `Td`).
Card index `0..51` = `rank_index * 4 + suit_index`; `2c` = 0, `2d` = 1, `Ac` = 48, `As` = 51.

## 3. Combos
1326 two-card hands. For card indices `hi > lo`: `combo_index = hi * (hi - 1) / 2 + lo`
(triangular order; `2d2c` = 0, `AsAh` = 1325). The canonical string writes the higher card index first
(`AsKd`); parsers accept either order. The full table is `schemas/combos.json`
(`sha256` of the newline-joined strings is stored there and in every model card).
Every per-hand vector uses this index.

## 4. Ranges
Vector of 1326 floats in [0, 1]. Combos using a board card have weight 0. Weights are not
normalised: their sum is information.
Text form (`parse_range` / `range_to_text`): comma-separated `spec` or `spec:weight`
(weight default 1; later tokens overwrite earlier ones):
`AsKd`, `QQ`, `AKs`, `AKo`, `AK`, `QQ+`, `ATs+`, `22-77`, `A2s-A5s`, `T9s-54s`.
The higher rank comes first; empty tokens are errors; an empty string is the empty range.

## 5. Spot (input), `schemas/spot.schema.json`
| field | type | notes |
|---|---|---|
| `schema_version` | string | `"1.0"` |
| `street` | `flop`/`turn`/`river` | must match `len(board)` 3/4/5 |
| `board` | 3 to 5 distinct cards | |
| `pot` | number, bb | pot at the start of `street` |
| `stacks_effective` | number, bb | remaining effective stack at the start of `street` |
| `range_oop`, `range_ip` | 1326 floats | |
| `bet_sizes` | list of numbers > 0 | bet sizes as a fraction of the pot, same for both players |
| `to_act` | `oop`/`ip` | first player to act on `street` (normally `oop`) |

`bet_sizes` is deliberately simple. It means: every bet or raise may use any of these fractions
(raises measured on the pot after the call), all-in is always allowed, and at most 1 raise per bet
is allowed (decision of this spec version). Adapters map it onto a solver's own tree.
Rake is zero.

## 6. Label (output), `schemas/label.schema.json`
| field | notes |
|---|---|
| `cfv_oop`, `cfv_ip` | 1326 floats: expected value of holding the combo at the root, in fractions of `pot`. 0 for combos with range weight 0 or no valid opponent combo |
| `strategy_root` | optional: `{actions: [...], frequencies: [[...1326...] per action]}` |
| `solver_meta` | `name`, `version`, `iterations`, `exploitability_pct_pot`, `converged` |

Definition: `cfv(h)` is the expected total chips the player ends with from holding `h`, counted from
the start of the street with the pot as the prize, divided by `pot`. It is conditional on the
opponent's range, restricted to opponent combos that do not share a card with `h`. So a hand that
always wins the pot has a value of at least 1, and a hand that folds has 0.

Consistency check (zero-sum, no rake): let `M(h)` be the total opponent weight compatible with `h`.
Then `sum_h w_oop(h) M(h) cfv_oop(h) / sum_h w_oop(h) M(h)` plus the same for IP equals 1 (the pot).
The test suite verifies this against the real engine (tolerance 1e-6).

Reference adapter (`adapters/gto_advisor.py`) computes it from the engine as follows:
`cfv_oop(h) = sum_a freq(a|h) * ev_bb(a|h) / pot` at the root, and
`cfv_ip(h) = sum_a P(a|h) * sum_b freq_ip(b|h,a) * ev_ip(b|h,a) / pot`, where `P(a|h)` is OOP's
probability of root action `a` against the IP hand `h` (card removal included).

## 7. Suit isomorphism
Permuting suits consistently on board, both ranges, and label vectors gives an equivalent spot.
`poker_notation` keeps the combo permutation tables for the 24 suit permutations (used for
augmentation and for the board-level split).

## 8. Versioning
`schema_version` is `MAJOR.MINOR`. Minor versions only add optional fields; readers reject an
unknown major version.
