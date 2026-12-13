# Krumit RL Agent (`krumit-rl-agent`)

An end-to-end reinforcement learning system, **100%-parity Python simulator**, **Unity BepInEx live-game bridge**, and **IS-MCTS player** for *Meteorfall: Krumit's Tale* (Bruno, Level 5, Prestige 1–9).

> **Interactive Strategy Guide:** Open [`guides/bruno_p9_strategy_guide.html`](guides/bruno_p9_strategy_guide.html) in any browser for the full 400-seed empirical Prestige 9 Bruno Codex (sortable card pick rates, perk tiers, curse removal order, economy checkpoints, and boss counters).

---

## Highlights & Verified Benchmarks

- **Exact Unity Simulator Parity:** `2,670 / 2,670` (`100.00%`) step-by-step state parity against live Unity game replays at `~14,000` steps/sec (`tests/test_replay_parity.py`).
- **Pretrained Champion Weights Included:** [`models/bruno_l5_p9_v10.pt`](models/bruno_l5_p9_v10.pt) (15M-step Entity-Attention Transformer trained with Masked PPO + Failure-Driven Restarts + Self-Imitation Learning + 32-sim IS-MCTS Expert Iteration + KL reference anchoring).
- **Real-Game Verified:** Beat **Prestige 1 through Prestige 5** legitimately in the live *Meteorfall: Krumit's Tale* Unity client via `KrumitBridge` + IS-MCTS.

### Unseen-Seed Performance (`models/bruno_l5_p9_v10.pt`, Pure Greedy — No Search)

| Difficulty | Unseen Seeds | Greedy Win Rate | Mean Dungeons | Mean Kills |
|---|---:|---:|---:|---:|
| **Prestige 6** | 100 (`80000..80099`) | **26.0%** | 5.78 | 82.4 |
| **Prestige 7** | 100 (`80000..80099`) | **34.0%** | 5.85 | 84.8 |
| **Prestige 8** | 100 (`80000..80099`) | **26.0%** | 5.53 | 79.2 |
| **Prestige 9** | 400 (`70000..70399`) | **12.5%** (50/400) | 4.41 | 60.9 |

*(On Prestige 9, stochastic policy rollouts alone clear `4.04` dungeons and `8.5–9.0%` wins; adding 32-sim IS-MCTS rescues `31.2%` of D2 deaths and `40.6%` of D5 deaths with the exact same deck.)*

---

## Repository Structure

```text
├── sim/                     # Fast 100%-parity Python simulator (rules, RNG, effects, models)
├── rl/                      # RL environment, Entity-Attention Transformer, PPO/ExIt trainer, IS-MCTS, live player
│   ├── env.py               # Gym-style env, action masks, battle/flee previews, boss-hazard features
│   ├── model.py             # Entity-Attention Transformer + HL-Gauss distributional value head
│   ├── train_ppo.py         # Masked PPO + Boss-FDR + SIL + ExIt + KL-ref + macro credit assignment
│   ├── ismcts.py            # Information-Set MCTS with live nextTile pinning
│   ├── play_live.py         # Live Unity game runner (KrumitBridge + sim sync + IS-MCTS)
│   └── battle_calc.py       # Exact combat projection & multi-hit damage/block calculator
├── bridge/KrumitBridge/     # C# BepInEx Unity plugin exposing live JSON state & HTTP action dispatch
├── client/                  # Python HTTP client and headless game launcher for KrumitBridge
├── data/                    # Extracted Krumit's Tale card, monster, dungeon, perk, and hero catalogs
├── models/                  # Pretrained champion checkpoint (bruno_l5_p9_v10.pt)
├── guides/                  # Interactive HTML Bruno Prestige 9 strategy guide & 400-seed JSON dataset
├── scripts/                 # Fresh-seed evaluation, catalog dump, and soak testing utilities
└── tests/                   # Replay parity, Prestige 9 parity, oracle coverage, and IS-MCTS tests
```

---

## Quickstart

### 1. Install Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Verify Simulator Parity & RL Smoke Tests
```bash
python -m tests.test_replay_parity
python -m rl.smoke_test
```

### 3. Evaluate the Pretrained `v10` Model on Unseen Seeds
```bash
# Prestige 9 (200 unseen seeds)
python -m scripts.eval_fresh_seeds --ckpt models/bruno_l5_p9_v10.pt --prestige 9 --seeds 200 --stoch

# Prestige 6–8 preview
python -m scripts.eval_fresh_seeds --ckpt models/bruno_l5_p9_v10.pt --prestige 7 --seeds 100
```

### 4. Train a Policy from Scratch or Fine-Tune from `v10`
```bash
python -u -m rl.train_ppo \
  --save-dir checkpoints/bruno_l5_p9_custom \
  --init-from models/bruno_l5_p9_v10.pt \
  --total-steps 15000000 \
  --num-workers 8 --envs-per-worker 8 --rollout-steps 256 --minibatch-size 1024 \
  --d-model 192 --n-layers 3 --n-heads 6 --value-n-layers 2 --use-value-attn-pool --detach-value-trunk \
  --num-value-bins 95 --v-min -2.0 --v-max 45.0 --hl-sigma-ratio 1.5 --unified-board \
  --lr 1.8e-5 --lr-schedule cosine --critic-lr-mult 3.0 \
  --fdr-prob 0.5 --boss-fdr-ratio 0.35 --macro-coef 0.10 --macro-gamma 0.999 \
  --adaptive-ent --target-ent-micro 0.22 --target-ent-meso 0.50 --target-ent-macro 0.45 \
  --kl-ref-coef 0.025 --kl-ref-coef-end 0.005 --kl-ref-macro-mult 1.5 \
  --sil-coef 0.05 --exit-coef 0.04 --exit-every 15 --exit-sims 32 --exit-episodes 12 --exit-temp 0.2
```

### 5. Play the Real Unity Game (macOS + Steam + BepInEx)
1. Build `bridge/KrumitBridge/KrumitBridge.csproj` (set `GameDir` if your Steam library is non-default) and copy `KrumitBridge.dll` into `<GameDir>/BepInEx/plugins/`.
2. Run the live player (automatically backs up your save directory first):
```bash
python -m rl.play_live --ckpt models/bruno_l5_p9_v10.pt --prestige 6 --mcts-sims 32 --seeds 96001
```

---

## License & Disclaimer

Game assets and names belong to Slothwerks (*Meteorfall: Krumit's Tale*). This repository contains simulator logic, RL training code, and bridge tooling for research and personal gameplay automation.
