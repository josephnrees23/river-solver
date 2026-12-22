# river-solver

A small, vectorized **CFR+** solver for heads-up poker **river subgames**, written in Python with NumPy.
Give it a five-card board, two ranges, a pot, a stack and bet sizes, and it computes an approximate
Nash-equilibrium strategy for both players and reports how exploitable that strategy is.

## Example

```bash
pip install -r requirements.txt
python -m river_solver \
  --board "Ks Qs 2h 7d 3c" \
  --oop "AA,KK,QQ,JJ,TT,99,AKs,AQs,AJs,KQs,KJs,QJs,JTs,AKo,AQo" \
  --ip  "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,KQs,KJs,QJs,JTs,T9s,AKo,AQo,AJo,KQo" \
  --pot 100 --stack 300 --iterations 1000 --plot docs/convergence.png
```

On a laptop this runs 1,000 iterations in about a second and reaches **0.03% of the pot** in exploitability.

![convergence](docs/convergence.png)

The output includes range-wide action frequencies, for example how often the out-of-position player checks
versus bets, and how each player responds to each bet size.

## Range syntax

Comma-separated tokens with an optional weight: `AA`, `AKs`, `AKo`, `AK` (both), `TT+`, `ATs+`,
specific hands like `AsKd`, and weights like `AKs:0.5`. Combos that collide with the board are removed.

## Bet sizing

Sizes are fractions of the pot: `--oop-bets 0.5,1.0`, `--ip-bets 0.5,1.0`. Raises are fractions of the pot
after calling (`--raises 1.0`), with `--max-raises` limiting how many raises are allowed. Any size that
exceeds the effective stack becomes an all-in. `--allin` always adds an all-in option.

## How it works

- **Game tree** (`tree.py`): OOP acts first, then IP. Actions are check, bet, fold, call and raise, built from the sizes above.
- **Hand strength** (`cards.py`): a 7-card evaluator picks the best five cards. A showdown matrix records which hand wins for every OOP/IP pair, and a compatibility matrix removes pairs that share a card (blockers).
- **CFR+** (`solver.py`): regret matching with regrets floored at zero and linearly weighted strategy averaging. Each node stores regrets for **every hand in the range at once**, so one traversal updates the whole range with NumPy matrix-vector products instead of looping over hands.
- **Exploitability**: a best-response pass computes how much each player could gain against the other's average strategy. The reported number is the average of the two gains as a percentage of the pot. It reaches zero at an exact equilibrium.
- **Utilities** are zero-sum: each player is credited with half of the starting pot, so a folder loses half the pot plus what they put in.

## Testing

```bash
python -m pytest
```

- Hand-category ordering, wheel straight, tie handling and range parsing.
- **An analytic check:** in a nuts-or-air versus bluff-catcher toy game with a pot-sized bet, theory says the bettor bluffs half of the air hands (one third of the betting range) and the defender calls half the time. The solver reproduces both numbers.
- On a real board, exploitability falls steadily as iterations increase.

## Limitations and next steps

- River only. There are no chance nodes, so no flop or turn solving.
- Simplified bet-size menu; no rake, no minimum-raise rules.
- Possible next steps: use Numba or a vectorized tree layout for large ranges, add turn solving with chance nodes, and add a simple strategy viewer.
