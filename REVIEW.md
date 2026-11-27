# Hex bot review: Group004 (27 Nov 2026)

Scope: everything under `agents/Group004/`, checked against the engine (`Hex.py`, `src/`) and the agreed contract.
Baseline commit `a9126ae`. All fixes are local commits on `main` and have **not** been pushed.

**Headline.** At `a9126ae` the engine could not load the agent at all. `cmd.txt` was missing, and `agent.py` failed with
`ModuleNotFoundError: No module named 'game_state'`. Even with that fixed, `net.py` raised `NameError: N`.
After the fixes below, the agent is a **pure-Python plain-UCT bot with no neural network**. It loads, plays legal moves
in both seats and handles swaps, and it won all 3 engine games against Naive/ValidAgent.
The AlphaZero side (encode, inference, PUCT, self-play, coach) is largely unwritten or written against a different
API. The 5x5 training loop cannot run end to end yet.

Layout note: the files are in `agents/Group004/` (not `GroupXYZ`), and the training code is in `agents/Group004/training/`.

---

## 1. Status table

| File | Exists | Runs (imports from repo root) | Tested | Matches contract | Note |
|---|---|---|---|---|---|
| `agents/Group004/__init__.py` | no | n/a | – | no | Namespace packages work without it, so this is not a blocker. It is listed in the layout. |
| `agents/Group004/cmd.txt` | **yes (added)** | yes | yes | yes | `agents.Group004.agent NaiveAgent`. This file was missing before. |
| `agents/Group004/agent.py` | yes | yes (after fix) | yes + 3 engine games | partly | Plain UCT with 1000 iterations and no net. The swap is random (50%). It has no crash fallback and no deadline. It also has an unused `import torch`. |
| `game_state.py` (layout: `game.py`) | yes | yes | yes (300 random games) | partly | Union-find wins agree with the engine DFS and a BFS. The board is a list of lists, not numpy. Size is fixed at 11. It has no `from_engine()` and no empty-cell set. Players are ids, not colours (see §4). |
| `union_find.py` | yes | yes | via game_state | partly | `SIZE=11` is hard-coded, so 5x5 is impossible. |
| `mcts.py` | yes | yes (after fix) | yes | partly | Only the plain UCT baseline is here. There is **no PUCT** (`search`/`advance`, which selfplay expects). Not deadline-based. It crashes on a finished root. |
| `net.py` | yes | yes (after fix) | yes (via Trainer) | yes | Matches 3 input planes, `(B, n*n)` logits and a tanh value. The docstring says the value hidden layer has 121 units, but the code uses 64. |
| `inference.py` | yes | **no** | skip | **no** | Bare imports. It builds an untrained `Trainer()` at import time. The turn plane holds 1.0/2.0. There is no BLUE transpose and no transpose back. It compares player ids to side values. Size is hard-coded to 11. `InferenceEngine` does not exist. |
| `bitboard.py` | no | – | skip | – | Missing. |
| `weights/best.pt` | no | – | – | – | Missing, and no export code exists. |
| `opening_book.json` | no | – | – | – | Missing. |
| `build.sh` | no | – | – | n/a | Not needed: nothing is compiled. |
| `training/trainer.py` (inside the agent folder) | yes | yes (after 5 fixes) | yes (5x5 smoke) | partly | It now trains, predicts and round-trips checkpoints. It cannot load a slim `{"net","config"}` file and has no export to `best.pt`. |
| `training/buffer.py` | yes | yes (after 3 fixes) | yes (round trip + wraparound) | **no** | `sample_all` builds RED/BLUE planes, not own/opponent planes, and does not transpose BLUE. That is a blocker for learning (§2). |
| `training/selfplay.py` | yes | **no** | skip | partly | It is written against `agents.GroupXYZ.game` / `mcts.search` / `Hex(size)` / `RED, BLUE`, and none of those exist. Its targets, transpose and rotation logic look correct. |
| `training/coach.py` | yes | **no** | xfail | no | A skeleton. Its imports are Arena, MCTS, `training.Trainer` and `training.ReplayBuffer`, and none exist. `restore`, `log_csv`, `save_round`, `maybe_promote`, `parse_args` and `CONFIGS` are undefined. Its signature does not match `run_selfplay`. |
| `training/config.py`, `arena.py`, `engine_match.py`, `make_book.py`, `hpc/train.slurm` | no | – | – | – | Missing. |
| `tests/` (new) | yes | yes | – | – | 6 files with 353 tests (§6). |

**Duplicates and dead code:**
- There are two encoders. The first is `inference.encode_board(game)`, which is wrong (§2). The second is an inline encoding in `buffer.sample_all`, which is also wrong and disagrees with the first. There is no `encode(board, player)`.
- There are two "predict" paths: `Trainer.predict` and `inference.predict_batch`, which wraps it. That puts the agent's inference inside training code.
- `mcts.py`'s `RandomPlayer`/`play()` is a dev harness. It is behind `__main__` for the game loop, but the `RandomPlayer` class is still dead weight in the submission.
- Unused imports:
  - `net.py`: `argparse`, `torch.optim`
  - `coach.py`: `Pickler`, `Unpickler`, `deque`, `shuffle`, `tqdm`, `sys`, `os`, `np`
  - `agent.py`: `torch`
- `coach.py`'s docstring comes from alpha-zero-general ("numEps", "trainExamples", "updateThreshold") and does not describe this code.

---

## 2. Blockers

**B1. The agent could not be loaded by the engine (fixed).** This was the 32%/40% outcome.
- Repro at `a9126ae`: `python Hex.py -p1 "agents.Group004.agent NaiveAgent" -p2 "agents.DefaultAgents.NaiveAgent NaiveAgent"` gives `ModuleNotFoundError: No module named 'game_state'`, and `check_submission.py 4` fails with "cmd.txt does not exist".
- Causes:
  - `cmd.txt` was missing.
  - `agent.py:9-11` and `mcts.py:15` used bare imports.
  - `agent.py:10` imported a `trainer` module that does not exist.
  - `net.py:40` used `N` without defining it.
- Fix: commits `d8da427`, `7ba5b55`, `47771e5`, `da34ef8`.
- Verified: the agent loads in 5.2 s and won 3/3 engine games.

**B2. Training would silently learn garbage: buffer planes are by colour, not side to move, and BLUE is not transposed.** `training/buffer.py:32`
- The code does `x = stack([b == 1, b == 2, ones])` and ignores the stored `players`.
- `selfplay.py` stores `pi` **transposed** for BLUE, while the board is raw. So for every BLUE position the policy target points at the mirrored cell.
- `z` is from the mover's perspective, but the input never says who moves (the third plane is all ones). Identical inputs therefore get `z = +1` and `z = -1`, and the value head regresses towards 0.
- Repro: `tests/test_training.py::test_sample_all_uses_encode_frame_for_blue` (xfail).
- Fix: `sample_all` must call the single `encode(board, player)` per stored position, or store already-encoded planes. This is a decision for you (§8, D2).

**B3. `inference.py` cannot be imported and is wrong in four contract-relevant ways.** `inference.py:9-27`
- Lines 9 and 11 use bare `from trainer` / `from mcts`. That is a ModuleNotFoundError, and once the paths are fixed it imports training code into the agent.
- Line 13 has a module-level `trainer = Trainer()`. That builds an untrained net (on CUDA if present) plus an optimizer on every import.
- Line 25 sets the turn plane to `float(player)`, i.e. 1.0 or 2.0, where the contract says all ones.
- There is no BLUE transpose in, and the policy is not transposed back out.
- Line 19 sets `player = game.current_player`, which is a **player id**, but `game.board` holds **sides**. After a swap, player 2 owns side 1, so "own" and "opponent" planes are exchanged.
- Repro: `python -c "import agents.Group004.inference"` gives `ModuleNotFoundError: trainer`.
- Fix: rewrite as `encode(board, player)` + `InferenceEngine(net).predict_batch(...)` loading `weights/best.pt` with `map_location="cpu"`, with no Trainer import. This is a medium-sized job and I did not do it because the API is a design choice (D4).

**B4. The 5x5 pipeline cannot run.**
- `Hex.SIZE` (`game_state.py:3`) and `UnionFind.SIZE` (`union_find.py:2`) are both fixed at 11.
- `selfplay.py:2-3,17` imports modules and names that do not exist.
- `coach.py` is a skeleton (§1).
- There is no PUCT search for selfplay to call.
- Repro: `tests/test_game_state.py::test_board_size_configurable` (xfail) and `tests/test_contract.py::test_module_imports_from_repo_root[...selfplay|coach]` (xfail).
- Fix: see §7(b).

---

## 3. Bugs (by severity)

1. **No crash fallback in the agent.** `agent.py:41-48`. Any exception inside search loses the game. Repro: `tests/test_agent.py::test_crash_fallback` (xfail). Fix: wrap `make_move` in `try/except` and return a random legal empty cell (or swap on turn 2).
2. **Fixed 1000 iterations, not a deadline.** `agent.py:46`. Search time is not tied to the 5-minute clock, which is risky on the slower marking Xeon (§9). Fix: track the time used and search until a per-move deadline, e.g. `remaining / max(10, empties/2)`.
3. **MCTS crashes on a finished root.** `mcts.py:88`: `max()` of empty children. The engine never asks for a move at a finished position, but self-play and tests might. Repro: `tests/test_mcts.py::test_finished_position_does_not_crash` (xfail).
4. **`Trainer.load_checkpoint` always loads the optimizer.** `trainer.py:80`. It cannot read the slim `{"net","config"}` `best.pt` the contract specifies, and nothing writes that file.
5. **Trainer defaults to CUDA.** `trainer.py:13`. That is fine on HPC, but it was reachable from the agent through `inference.py`. `predict` returns CPU tensors, so device handling itself is OK.
6. **Unused `import torch` in the agent.** `agent.py:7`. It accounts for about 4 of the 5.2 s start-up, and it starts torch's thread pool for nothing.
7. **Tree reuse is not used.** `agent.py:46`. `advance_root` exists, but the agent rebuilds the tree on every move. That costs strength and speed, not correctness.
8. **Bugs I fixed** (§5) all fall in the known classes:
   - `idx` vs `sample_ids`, `legal_mask` vs `mask`, `log` and `self.config` (all `trainer.py`)
   - the `players` array, `os`, `torch`, the 4-tuple `add` and the flat `pi` (all `buffer.py`)

Checked and **not** present:
- no `input()` calls (a test enforces this)
- no circular imports (inference → mcts only, and mcts does not import inference)
- no module-level game loops (`mcts.play()` and `coach.main()` are behind `__main__`)
- the buffer load restores next/size/players and does not discard data (round trip with wraparound passes)

---

## 4. Contract violations

| Where | Contract | Actual |
|---|---|---|
| `inference.py:16-27` | One `encode(board, player)` with own/opponent/ones planes; BLUE transposed | Named `encode_board(game)`; the third plane is 1.0/2.0; no transpose |
| `inference.py:38-96` | Policy transposed back for BLUE | Not done |
| `buffer.py:32` | Training uses the same `encode()` | Inline RED/BLUE planes with no transpose (B2) |
| `inference.py:9,13` | Agent never imports Trainer/optimizer | Imports Trainer and builds one at import |
| `agent.py:41` | Swap iff v(board, BLUE to move) < 0 | `choice([0,1])`, i.e. a 50% random swap |
| `agent.py:46` | Match play: deadline-based search, most-visited move | Most-visited move is OK, but the iteration count is fixed |
| `game_state.py:102-106` | "Side to move at a won position has lost (-1)" | `make_move` does **not** switch `current_player` on a win, so at a terminal state `current_player` is the **winner**. Plain UCT is fine because it compares `node.player == winner`. A PUCT backup that reads `current_player` as "side to move" will get the sign wrong at every terminal leaf. |
| `game_state.py` | RED=1/BLUE=2 colours; player = colour | `current_player` and `winner` are player ids (1 = first mover), with `player_sides` mapping ids to sides. They agree only until a swap. |
| `game_state.py` | numpy board, empty-cell set, `from_engine()`, `place()`; file `game.py` | List board, `make_move()`, no `from_engine` (the agent has its own `convert_board`) |
| `selfplay.py:2-3` | Package `agents.Group004`, `game.py` | Imports `agents.GroupXYZ.game`, `agents.GroupXYZ.mcts.search/advance` |
| Layout | `training/` at the repo root, imports only from `agents/`; `tests/` | `training/` is inside `agents/Group004/`, so training code ships in the submission |
| Torch threads | Thread count ≤ available CPUs (sched_getaffinity) | Never set anywhere (16 by default on this 22-thread machine) |

Verified as **matching**:
- The engine's `Tile` displacements equal the contract offsets, and so do `game_state.get_neighbors` (tested).
- `tiles[x][y]` is (row, col) and RED connects rows 0 to n-1.
- Engine swap behaviour: board unchanged, the swapper becomes RED, BLUE moves next (`src/Game.py:228-245`).
- The flat index `x*n+y` is used in `game_state`, `selfplay` and `net`.
- Self-play's `z` and the BLUE-transposed `pi` are as specified.
- `rotate180` commutes with transpose, so rotating (raw board, transposed pi) is consistent (tested).

Is the contract itself sound? I checked the two things that could make it wrong, and neither does. Transposing and 180° rotation both map the hex neighbour set onto itself, so "BLUE transposed" really does turn BLUE into a top-to-bottom player, and the rotation is a true symmetry. The only fragile point is the terminal `current_player` semantics above.

---

## 5. Fixes I made (local commits on `main`, not pushed)

| Commit | File | Fix |
|---|---|---|
| `d8da427` | `mcts.py` | Full import path for `game_state` |
| `7ba5b55` | `agent.py` | Full import paths; removed the unused `from trainer import Trainer` (a module that does not exist, and training code) |
| `47771e5` | `net.py` | Defined `N = 11` (NameError on import) |
| `d44ab20` | `training/trainer.py` | Full import path for `net` |
| `ead92d2` | `training/trainer.py` | `idx` → `sample_ids` |
| `fe0169d` | `training/trainer.py` | `legal_mask` → `mask` in `predict` |
| `81b6f0b` | `training/trainer.py` | `train(..., log=None)`; `log` was undefined |
| `a14b1ba` | `training/trainer.py` | Defined `self.config`, used by save/load |
| `917d6a6` | `training/buffer.py` | Added the missing `os` and `torch` imports |
| `e3c9564` | `training/buffer.py` | Created the `self.players` array that save/load use |
| `9cff06c` | `training/buffer.py` | `add()` takes selfplay's `(board, player, pi, z)`; flat `pi` reshaped in and flattened out of `sample_all` |
| `da34ef8` | `cmd.txt` | Added `agents.Group004.agent NaiveAgent` |
| `9bbfe4d` | `tests/` | New pytest suite |

---

## 6. Test results

Environment: Windows 11, Python **3.14.7** (the marking image is **3.12**), torch 2.14.0, numpy 2.5.3, 22 logical CPUs.
I installed pytest locally. The Docker daemon was not running, so I could not run `check_submission.py`, the paused
multi-process mode or the 8-CPU/8 GB limits. `Hex.py` fell back to in-process `--debug` mode. In Docker I would have
checked start-up time, the CPU-while-paused rule, memory and `torch.get_num_threads()` under `--cpuset-cpus=0-7`.

**`python -m pytest tests -q`: 338 passed, 6 skipped, 9 xfailed (40 s).**
- Passing:
  - union-find vs BFS win detection over 200 random games, checked after every move
  - engine `Board.has_ended` vs our winner over 100 random games, checked after every move
  - neighbour offsets
  - swap semantics
  - clone independence
  - MCTS legal move, immediate-win finding, root not mutated
  - `cmd.txt` format; the agent does not import `training`
  - agent legal on every turn as RED and BLUE, and after the opponent swaps (6+3 games)
  - buffer round trip with wraparound, and shape rejection
  - 5x5 Trainer smoke run (loss decreases)
  - `predict`: occupied cells exactly 0, rows sum to 1, |v| ≤ 1, batch output equals single-position output
  - checkpoint round trip and config mismatch detection
- xfail (known gaps): crash fallback, finished-position MCTS, configurable size, the encode frame in `sample_all`, exactly one `encode`, torch threads, and the imports of inference/selfplay/coach.
- Skipped (code does not exist): `encode` RED/BLUE round trip, policy decode for BLUE, bitboard, PUCT `search`, self-play output.

**Engine games** (`python Hex.py ... --seed N`, debug mode, 3 games run in parallel):

| Game | Result | Bot move time | Bot moves | s/move |
|---|---|---|---|---|
| Bot RED vs Naive (seed 1) | Bot WIN, 67 turns | 53.9 s | 34 | 1.59 |
| Naive vs Bot BLUE (seed 2) | Bot WIN, 58 turns (bot did not swap) | 47.3 s | 29 | 1.63 |
| Bot RED vs ValidAgent (always swaps; seed 3) | Bot WIN as BLUE after swap, 105 turns | 61.2 s | 53 | 1.15 |

**Timings:**
- UCT at 1000 iterations: 2.08 ms/sim on an empty board, 1.52 at 30 stones, 1.07 at 60 stones, so about 2.1 s for the first move.
- Agent start-up: 5.2 s, of which about 4 s is `import torch`.
- `HexNet` 11x11 (64 channels, 6 blocks) on CPU via `Trainer.predict`, not yet used by the agent:

| Threads | Batch 1 | Batch 32 |
|---|---|---|
| 16 | 3.0 ms | 18.5 ms (0.58 ms/position) |
| 8 | 3.2 ms | 21.1 ms |
| 1 | 4.8 ms | 46.7 ms |

- PUCT ms/sim: not measurable, because there is no PUCT.
- **5x5 training-loop smoke run: not run.** It cannot run (B4). Only the Trainer part was smoke-tested on 5x5 random data.

---

## 7. Missing

### (a) Submittable agent that runs and plays legally
It does that **now** as a UCT bot. To make it safe and to use the net:

| Item | Size | File |
|---|---|---|
| try/except fallback to a random legal move (or swap on turn 2) | small | `agent.py` |
| Deadline-based search driven by the remaining clock (track own time used) | small | `agent.py`, `mcts.py` |
| Remove the unused `import torch` while there is no net, or set threads ≤ `len(os.sched_getaffinity(0))` | small | `agent.py` |
| Deterministic swap rule (D5) | small | `agent.py` |
| Tree reuse via `advance_root` | small | `agent.py` |
| `encode(board, player)` + policy decode + `InferenceEngine.predict_batch`, loading `weights/best.pt` with `map_location="cpu"`, no Trainer import | medium | `inference.py` |
| PUCT search (value sign flip, terminal = -1 for side to move, batched leaves, no noise in match play) | medium | `mcts.py` |
| `Hex.from_engine(board, colour)`, numpy board, empty-cell set (or keep `convert_board`) | small–medium | `game_state.py` / `game.py` |
| Trained `weights/best.pt` (slim) + export function | small (code) | `trainer.py`, `weights/` |
| Run `check_submission.py 4` in Docker, then test the tarball on a fresh clone | small | – |
| Confirm the Canvas group number is 004 (folder name and `cmd.txt` must match) | small | – |
| Optional: `opening_book.json`, `bitboard.py` | medium each | – |

### (b) 5x5 pipeline end to end

| Item | Size | File |
|---|---|---|
| Board-size parameter for `Hex` and `UnionFind` | small | `game_state.py`, `union_find.py` |
| `RED`/`BLUE` constants and a module name that selfplay can import (or change selfplay's imports) | small | `game_state.py` / `selfplay.py` |
| PUCT `search(game, evaluate, sims, noise, root) -> (visits, root)` and `advance(root, move)`, with Dirichlet noise | medium | `mcts.py` |
| `sample_all` via `encode` (B2) | small | `buffer.py` |
| `config.py` with `CONFIGS` (size, channels, blocks, sims, temp_moves, games, buffer_positions, min_buffer, epochs, eval_every, rounds) | small | `training/config.py` |
| Rewrite coach: `parse_args`, `restore`, `save_round`, `log_csv`, `maybe_promote`, real imports, call `run_selfplay(evaluate, cfg, games)` | medium | `training/coach.py` |
| `arena.py` (new vs best, no noise) | small–medium | `training/arena.py` |
| Torch threads from `sched_getaffinity` in the training entry point | small | `training/coach.py` |

### (c) 11x11 HPC run

| Item | Size | File |
|---|---|---|
| `hpc/train.slurm` (array/dependency resubmits, `--resume`) | small | `training/hpc/train.slurm` |
| Parallel self-play (multiprocessing workers with batched inference), since 1 process will be far too slow at 11x11 | large | `training/selfplay.py` |
| Checkpoint every round plus buffer save, atomic writes (buffer already atomic) | small | `coach.py` |
| `engine_match.py` (play the exported agent through `Hex.py` against NaiveAgent/MCTSAgent) | small | `training/engine_match.py` |
| `make_book.py` + opening book | medium | `training/make_book.py` |
| Export slim `best.pt` and check it stays under the size limit and loads in under 3 min on CPU | small | `trainer.py` |

---

## 8. Decisions needed from you

- **D1. Game state API.** `game_state.py` uses player ids plus `player_sides`, a list board, `SIZE=11` and `make_move`. `selfplay.py` expects `agents.GroupXYZ.game` with `Hex(size)`, `RED`/`BLUE` and colour-based players.
  - *Recommendation:* keep the working union-find code but make the state colour-based. `current_player` would be the side to move (RED/BLUE), `winner` a colour, and `current_player` would flip even on a win. Leave swap to the agent, because the engine already relabels colours, so the board never needs to know about it. Add `size`, and either rename to `game.py` or fix selfplay's imports.
- **D2. Buffer representation.** The options are (i) store raw board + player and call `encode()` in `sample_all` (the fields already exist), or (ii) store encoded planes.
  - *Recommendation:* (i). It keeps one `encode` and the buffer stays small (int8).
- **D3. Where training code lives.** It is currently `agents/Group004/training/`, while the layout says repo-root `training/`.
  - *Recommendation:* `git mv agents/Group004/training training`. Then the submission tarball doesn't ship it and the import direction is enforced. I did not move it, per your instructions.
- **D4. Inference ownership.** `Trainer.predict` is used by `inference.predict_batch`.
  - *Recommendation:* make `InferenceEngine(net)` in `inference.py` the single owner of masking and softmax, and have Trainer/arena use it, not the other way round.
- **D5. Swap rule before a net exists.** The contract says v<0, but there is no v yet. The options:
  - never swap
  - swap if the first stone is in a central region
  - use the root value of a short UCT search from BLUE's view

  *Recommendation:* use the central-region rule until the net exists. It is deterministic, costs nothing and is better than a coin flip.
- **D6. Agent class name.** The class is `NaiveAgent` (copied boilerplate, and the same name as the default opponent), and `cmd.txt` currently points at it. The contract says `MyAgent`. *Recommendation:* rename it, then update `cmd.txt`.
- **D7. `coach.run_selfplay(trainer.net, cfg)` vs `selfplay.run_selfplay(evaluate, cfg, games)`.** *Recommendation:* keep selfplay's signature and pass `InferenceEngine(net).predict_batch` as `evaluate`.

---

## 9. Risks

- **Time budget vs the speed mark.** The bot used 47–61 s per game at about 1.2–1.6 s/move on this desktop, with 3 games running in parallel. The marking Xeon runs at 2.0 GHz base, so expect maybe 1.5–2x that, roughly 100–120 s for a long game. That is under 300 s but near `check_submission`'s 150 s warning, and it scores poorly on mean time per move. A net-based PUCT at ~3 ms per batch-1 predict plus Python overhead will be slower per simulation, so a deadline-based budget is required.
- **Thread oversubscription.** Torch defaulted to 16 threads here. In the container with `--cpuset-cpus=0-7`, check `torch.get_num_threads()`. Set it explicitly from `os.sched_getaffinity(0)`, which is Linux only, so fall back to `os.cpu_count()`. At batch 1, 8 threads are as fast as 16.
- **Untested in the real environment.** I could not test Python 3.12, paused processes or the memory limit. Run `check_submission.py 4` in Docker before relying on any of this.
- **Terminal `current_player` semantics** (§4). This is the most likely silent sign bug once PUCT is written.
- **Line endings.** Git warns that LF will become CRLF (`core.autocrlf`). `cmd.txt` is parsed with `.strip()`, so CR is harmless there, but run `build.sh` or any shell scripts through the tarball test.
- **Memory.** It is not an issue now. A future 11x11 buffer is small (int8 boards, float16 pi). A `torch.load` of `best.pt` must use `map_location="cpu"`.
- **Start-up.** 5 s now, mostly torch. Loading a 6-block net adds well under 1 s, so the 3-minute limit is not a concern.
