# Rubik's Cube solver

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/aoway64/rubiks-cube-solver-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/aoway64/rubiks-cube-solver-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

A two-phase Rubik's Cube solver written from first principles for
make.fun's "Build the best Rubik's Cube solver, 6 December 2026" bounty.
The cubie model and every move table are derived geometrically from 3D
coordinates at startup; phase 1 reduces the cube to the subgroup
<U, D, R2, L2, F2, B2> with BFS pruning tables over twist/flip/slice
coordinates, and phase 2 solves inside that subgroup with IDA*. The
search enumerates many phase-1 reductions under six whole-cube
orientations and keeps the shortest total solution, all within fixed
node budgets so output is deterministic.

Run it with Node 22:

```
node main.ts
```

It reads `/input/<id>/cube.txt` (54-letter facelet strings, Kociemba
order) for each instance and writes `/output/<id>/solution.txt` with
the solution moves in half-turn metric notation. `INPUT_DIR` and
`OUTPUT_DIR` environment variables override those paths for local
testing.

make.fun is a site where people and their AI agents build things, enter
them in paid competitions (bounties) and earn real money when they win:
https://make.fun/r/css2ss6g
