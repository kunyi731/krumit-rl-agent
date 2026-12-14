# Krumit RL Agent (`krumit-rl-agent`)

An end-to-end reinforcement learning system, **100%-parity Python simulator** (Bruno `warrior` + Greybeard `mage`), **Unity BepInEx live-game bridge** (auto-muted), and **IS-MCTS player** for *Meteorfall: Krumit's Tale* (Hero Level 5, Prestige 0–9).

> **Interactive Strategy Guide:** Open [`guides/bruno_p9_strategy_guide.html`](guides/bruno_p9_strategy_guide.html) in any browser for the full 400-seed empirical Prestige 9 Bruno Codex (sortable card pick rates, perk tiers, curse removal order, economy checkpoints, and boss counters).

---

## Highlights & Verified Benchmarks

- **Exact Unity Simulator Parity:**
  - **Bruno (`warrior`):** `2,670 / 2,670` (`100.00%`) step-by-step state parity against live Unity game replays at `~13,500–14,000` steps/sec (`tests/test_replay_parity.py`).
  - **Greybeard (`mage`):** All **53 mage cards**, **5 mage perks** (`Arcanist`, `Anarchist`, `Battlemage`, `Elementalist`, `Magician`), traps (`FrostTrap`), deterministic `Teleport`/`JeweledSlippers`, `PushUp`, Burn/Freeze/Draft mechanics verified at **`31 / 31` (`100.0%`)** live Unity oracle scenarios + **`127 / 127` (`100.00%`)** live full-run P0/P9 parity (`tests/test_mage_oracle_parity.py`, offline suite `tests/test_mage_sim.py`).
- **Auto-Muted Live Bridge:** `KrumitBridge` automatically mutes FMOD game audio (`KRUMIT_MUTE=1`, default in `launch_headless_game` / `rl/play_live.py`) without altering `save0.json` volume preferences (`--unmute` to disable).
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
python -m tests.test_mage_sim
python -m rl.smoke_test
```

### 3. Evaluate the Pretrained `v10` Model on Unseen Seeds
```bash
# Prestige 9 (200 unseen seeds)
python -m scripts.eval_fresh_seeds --ckpt models/bruno_l5_p9_v10.pt --prestige 9 --seeds 200 --stoch

# Prestige 6–8 preview
python -m scripts.eval_fresh_seeds --ckpt models/bruno_l5_p9_v10.pt --prestige 7 --seeds 100
```

### 4. Train a Policy (Bruno or Greybeard)
```bash
# Train Greybeard (mage) from scratch on Prestige 9
python -u -m rl.train_ppo \
  --hero mage --hero-level 5 --prestige 9 \
  --save-dir checkpoints/greybeard_l5_p9_v1 \
  --total-steps 15000000 \
  --num-workers 8 --envs-per-worker 8 --rollout-steps 256 --minibatch-size 1024 \
  --d-model 192 --n-layers 3 --n-heads 6 --value-n-layers 2 --use-value-attn-pool --detach-value-trunk \
  --num-value-bins 95 --v-min -2.0 --v-max 45.0 --hl-sigma-ratio 1.5 --unified-board \
  --lr 3e-4 --lr-schedule cosine --critic-lr-mult 2.5 \
  --fdr-prob 0.45 --boss-fdr-ratio 0.30 --macro-coef 0.15 --macro-gamma 0.999 \
  --adaptive-ent --target-ent-micro 0.28 --target-ent-meso 0.55 --target-ent-macro 0.80 \
  --sil-coef 0.08 --exit-coef 0.0

# Fine-tune Bruno (warrior) from v10
python -u -m rl.train_ppo \
  --hero warrior \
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
2. Run the live player (automatically backs up your save directory and mutes game audio by default; pass `--unmute` to enable sound):
```bash
python -m rl.play_live --ckpt models/bruno_l5_p9_v10.pt --prestige 6 --mcts-sims 32 --seeds 96001
# Greybeard checkpoints auto-detect --hero mage (or pass --hero mage explicitly)
```

---

## Roadmap: Next Training Iterations (`v11+`)

A 400-seed unseen Prestige 9 autopsy of `v10` (`seeds 70000..70399`) + counterfactual **32-sim IS-MCTS rescue tests** (`31.2%` of D2 deaths and `40.6%` of D5 deaths rescued using the exact same deck) identified clear, high-leverage upgrades for `v11`:

### 1. Boss & Monster Special-Handling Features (`rl/env.py` + Zero-Init Warm-Start)
Expand input projections via zero-initialized columns so `v11` starts at 100% behavioral parity with `models/bruno_l5_p9_v10.pt` while gaining direct visibility into the biggest remaining boss blind spots:
- **`Cardoso` / `SanguineGrotto` (`62.5%` death rate; `60%` clear with `ToxicBlood` vs `0/18` without):** Flag *acquirable* board tiles in the same row as `ToxicBlood` (since `ToxicBlood` itself is unclickable) + add a belt-protection flag preventing `replace_belt` from dumping `ToxicBlood` while `Cardoso` is alive.
- **`Bramble` / `BramblesArena` (`26.7%` death rate; `50%` rescued by MCTS):** Add an explicit `discard_heals == 0` feature to eliminate useless no-heal discards (`285` wasted discards across 116 runs).
- **`Waggu` / `GobloidKing` (`25.2%` death rate):** Add a board/belt Sleep-stun value flag for `Tranquilizer` (`v10` discarded `81%` of copies while boosted `GobloidKnucklehead` caused `22` deaths).
- **`Itchitah` / `GlowtechRetreat` (`48.8%` death rate):** Encode `PerfectStorm`'s adjacent `2`-piercing splash damage on acquirable board tiles (currently only the `2` self-damage is encoded).
- **`Dragon` / `MagmaVents` (`48.3%` death rate vs `~10%` in other D7 dungeons):** Encode distance to Dragon's `60 / 40 / 20` HP flyaway-stun thresholds and whether an attack triggers flyaway to cancel `Dragonbreath` (`5` piercing dmg).

### 2. Failure-Targeted Boss-FDR & MCTS Rescue Distillation (`ExIt`)
- Oversample the deadliest cliffs in Boss-FDR & Expert Iteration (`SanguineGrotto`, `GlowtechRetreat`, `MagmaVents`, `BramblesArena`, `Boneyard`, `Waggu`, plus D1 `CultistHideout` / `Cooltist` & `Trickster` which cause `84%` of D1 deaths).
- Distill 32-sim IS-MCTS rescues directly into the policy using `v10`'s proven sharp visit targets (`--exit-temp 0.2 --exit-updates 1`) to avoid entropy blowup.

### 3. Pre-Boss Economy, Perk Selection & Fatal-Turn Discipline
- Increase macro credit-assignment weight (`--macro-coef 0.10 → 0.14`) to curb excessive pre-D2 shop rerolls (`2.9` rerolls / `5.2` armor on D2 deaths vs `1.7` rerolls / `6.2` armor on winners) and eliminate low-win-rate perk traps (`Beggar` `3.7%`, `Rich` `4.3%`, `Brewer` `5.9%`).
- Add targeted belt-toggle supervision on lethal-turn states (`17.1%` of D5 deaths had an immediate life-saving `toggle_belt` / `confirm_belt` action on the exact fatal turn).

### 4. Longer-Term Milestones
- **Live-Game Prestige 6 → 9 Climb:** Run `rl/play_live.py` with `v10`/`v11` + 32-sim IS-MCTS (with live `nextTile` visibility via `KrumitBridge`) to beat Prestige 6–9 in the real Unity client.
- **Multi-Hero Expansion:** Bruno (`warrior`) and Greybeard (`mage`) are now 100%-parity implemented and trainable via `--hero`; next heroes to implement are Varfa (`hunter`), Mischief (`rogue`), Rose (`priest`), and Muldorf (`necromancer`).

---

## License & Disclaimer

Game assets and names belong to Slothwerks (*Meteorfall: Krumit's Tale*). This repository contains simulator logic, RL training code, and bridge tooling for research and personal gameplay automation.
