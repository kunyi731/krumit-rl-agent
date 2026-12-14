"""Masked PPO + Failure-Driven Restarts (FDR) trainer for Bruno (Hero Level 5, Prestige 9).

Pure tabula-rasa RL without human strategy heuristics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Allow direct execution via `python rl/train_ppo.py` as well as `python -m rl.train_ppo`.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rl.env import KrumitRLEnv, NUM_ACTIONS
from rl.exit_buffer import ExpertReplayBuffer, collect_exit_batch
from rl.model import KrumitEntityNet, hl_gauss_targets
from rl.vec_env import SubprocKrumitVecEnv, SyncKrumitVecEnv
from rl.vocab import Vocab


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Masked PPO + Failure-Driven Restarts for Krumit's Tale (Bruno L5 P9)."
    )
    parser.add_argument("--hero", type=str, default="warrior", choices=["warrior", "mage"])
    parser.add_argument("--hero-level", type=int, default=5)
    parser.add_argument("--prestige", type=int, default=9)
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--envs-per-worker", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default="cosine",
        choices=["cosine", "linear", "constant"],
    )
    parser.add_argument("--ent-coef", type=float, default=0.015)
    parser.add_argument("--ent-coef-end", type=float, default=0.005)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--val-gae-lambda", type=float, default=0.99)
    parser.add_argument("--fdr-prob", type=float, default=0.4)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--rollout-device", type=str, default="cpu")
    parser.add_argument("--train-device", type=str, default="auto")
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--eval-seeds", type=int, default=100)
    parser.add_argument(
        "--save-dir",
        type=str,
        default="checkpoints/bruno_l5_p9",
    )
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--init-from", type=str, default="")
    parser.add_argument("--init-fdr-pool", type=str, default="")
    parser.add_argument("--gem-reward-coef", type=float, default=0.005)
    parser.add_argument("--kill-reward", type=float, default=0.08)
    parser.add_argument(
        "--progressive-tier-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--macro-coef", type=float, default=0.5)
    parser.add_argument("--macro-gamma", type=float, default=0.999)
    parser.add_argument("--meta-ent-mult", type=float, default=3.0)
    parser.add_argument("--draft-explore-prob", type=float, default=0.0)
    parser.add_argument("--draft-explore-temp", type=float, default=2.5)
    parser.add_argument("--sil-coef", type=float, default=0.1)
    parser.add_argument("--sil-updates", type=int, default=2)
    parser.add_argument("--sil-capacity", type=int, default=20_000)
    parser.add_argument("--sil-min-dungeons", type=int, default=2)
    parser.add_argument(
        "--sil-include-fdr-clears",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-value-attn-pool",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--detach-value-trunk",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--value-n-layers", type=int, default=2)
    parser.add_argument("--kl-ref-coef", type=float, default=0.0)
    parser.add_argument("--kl-ref-coef-end", type=float, default=0.0)
    parser.add_argument("--kl-ref-macro-mult", type=float, default=2.0)
    parser.add_argument("--exit-coef", type=float, default=0.0)
    parser.add_argument("--exit-every", type=int, default=50)
    parser.add_argument("--exit-start-update", type=int, default=60)
    parser.add_argument(
        "--exit-clears-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--exit-sims", type=int, default=24)
    parser.add_argument("--exit-episodes", type=int, default=12)
    parser.add_argument("--exit-updates", type=int, default=3)
    parser.add_argument("--exit-capacity", type=int, default=16_000)
    parser.add_argument("--exit-max-steps", type=int, default=160)
    parser.add_argument("--exit-temp", type=float, default=1.0)
    parser.add_argument("--exit-workers", type=int, default=6)
    parser.add_argument("--critic-warmup-updates", type=int, default=15)
    parser.add_argument("--num-value-bins", type=int, default=95)
    parser.add_argument("--v-min", type=float, default=-2.0)
    parser.add_argument("--v-max", type=float, default=45.0)
    parser.add_argument("--hl-sigma-ratio", type=float, default=1.5)
    parser.add_argument("--hp-shaping-coef", type=float, default=0.25)
    parser.add_argument("--boss-dmg-shaping-coef", type=float, default=0.40)
    parser.add_argument("--boss-fdr-ratio", type=float, default=0.30)
    parser.add_argument(
        "--unified-board",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--critic-lr-mult", type=float, default=2.5)
    parser.add_argument("--soften-policy-heads", type=float, default=0.0)
    parser.add_argument(
        "--adaptive-ent",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--target-ent-micro", type=float, default=0.28)
    parser.add_argument("--target-ent-meso", type=float, default=0.55)
    parser.add_argument("--target-ent-macro", type=float, default=0.90)
    parser.add_argument("--ent-alpha-lr", type=float, default=0.05)
    parser.add_argument("--rollout-threads", type=int, default=1)
    parser.add_argument("--global-feat-dim", type=int, default=96)
    parser.add_argument("--board-feat-dim", type=int, default=58)
    parser.add_argument("--belt-feat-dim", type=int, default=24)
    parser.add_argument("--next-tile-feat-dim", type=int, default=18)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=5)
    return parser.parse_args()


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(spec)


def obs_to_tensors(
    obs: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    """Convert batched numpy observations into tensors on `device`."""
    return {
        k: torch.from_numpy(np.ascontiguousarray(v)).to(device)
        for k, v in obs.items()
    }


def sync_rollout_weights(
    train_model: nn.Module, rollout_model: nn.Module, rollout_device: torch.device
) -> None:
    """Copy updated parameters from train_model to rollout_model when devices differ."""
    if train_model is rollout_model:
        return
    state = {
        k: v.detach().to(rollout_device) for k, v in train_model.state_dict().items()
    }
    rollout_model.load_state_dict(state)


def compute_scheduled_lr(
    base_lr: float, progress: float, schedule: str, min_lr_ratio: float = 0.05
) -> float:
    """Compute annealed learning rate for training progress in [0, 1]."""
    p = min(max(progress, 0.0), 1.0)
    if schedule == "constant":
        return base_lr
    if schedule == "linear":
        factor = 1.0 - (1.0 - min_lr_ratio) * p
        return base_lr * factor
    # Cosine annealing down to min_lr_ratio * base_lr.
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * p))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)


def _run_eval_mode(
    model: KrumitEntityNet,
    device: torch.device,
    seeds: list[int],
    deterministic: bool,
    hero_class: str = "warrior",
    hero_level: int = 5,
    prestige_level: int = 9,
    max_steps: int = 2000,
    batch_size: int = 25,
    gem_clear_reward_coef: float = 0.005,
    kill_reward: float = 0.08,
    progressive_tier_reward: bool = True,
    unified_hub: bool = True,
    hp_shaping_coef: float = 0.25,
    unified_board: bool = True,
    boss_dmg_shaping_coef: float = 0.40,
) -> dict[str, Any]:
    """Run held-out full-run evaluation across fixed seeds using batched active stepping."""
    was_training = model.training
    model.eval()

    num_slots = min(batch_size, len(seeds))
    envs = [
        KrumitRLEnv(
            hero_class=hero_class,
            hero_level=hero_level,
            prestige_level=prestige_level,
            max_steps=max_steps,
            gem_clear_reward_coef=gem_clear_reward_coef,
            kill_reward=kill_reward,
            progressive_tier_reward=progressive_tier_reward,
            unified_hub=unified_hub,
            hp_shaping_coef=hp_shaping_coef,
            unified_board=unified_board,
            boss_dmg_shaping_coef=boss_dmg_shaping_coef,
        )
        for _ in range(num_slots)
    ]

    histogram: dict[str, int] = {f"D{t}": 0 for t in range(9)}
    histogram["WIN"] = 0

    victories: list[bool] = []
    dungeons_cleared_list: list[int] = []
    max_dungeon_list: list[int] = []
    monsters_killed_list: list[int] = []
    steps_list: list[int] = []
    gems_on_clear_list: list[int] = []
    truncated_count = 0
    meta_actions = {
        "open_shop": 0,
        "shop_buys": 0,
        "shop_rerolls": 0,
        "open_deck": 0,
        "deck_trashes": 0,
        "curse_removals": 0,
        "mintbox_picks": 0,
        "mintbox_skips": 0,
        "perk_picks": 0,
        "perk_skips": 0,
    }

    with torch.no_grad():
        for chunk_start in range(0, len(seeds), num_slots):
            chunk_seeds = seeds[chunk_start : chunk_start + num_slots]
            k = len(chunk_seeds)

            active = [True] * k
            obs_slots: list[dict[str, np.ndarray] | None] = [None] * k
            ep_steps = [0] * k
            ep_max_dungeon = [0] * k

            for i, seed in enumerate(chunk_seeds):
                obs_slots[i] = envs[i].reset(seed=seed)

            while any(active):
                active_indices = [i for i, is_act in enumerate(active) if is_act]
                batch_obs = {
                    key: np.stack([obs_slots[i][key] for i in active_indices], axis=0)
                    for key in obs_slots[active_indices[0]]  # type: ignore[union-attr]
                }
                obs_t = obs_to_tensors(batch_obs, device)
                actions_t, _, _, _ = model.get_action_and_value(
                    obs_t, action=None, deterministic=deterministic
                )
                actions_np = actions_t.cpu().numpy()

                for idx_pos, slot_idx in enumerate(active_indices):
                    a_id = int(actions_np[idx_pos])
                    env_s = envs[slot_idx]
                    act = env_s.decode_action(a_id)
                    atype = act.get("type")
                    if atype == "open_shop":
                        meta_actions["open_shop"] += 1
                    elif atype == "shop_buy":
                        meta_actions["shop_buys"] += 1
                    elif atype == "shop_reroll":
                        meta_actions["shop_rerolls"] += 1
                    elif atype == "open_deck":
                        meta_actions["open_deck"] += 1
                    elif atype == "deck_trash":
                        meta_actions["deck_trashes"] += 1
                        m_s = env_s.sim.meta
                        c_idx = int(act.get("index", -1))
                        if m_s is not None and 0 <= c_idx < len(m_s.hero_deck) and m_s.hero_deck[c_idx].is_curse:
                            meta_actions["curse_removals"] += 1
                    elif atype == "pick_treasure":
                        meta_actions["mintbox_picks"] += 1
                    elif atype == "skip_treasure":
                        meta_actions["mintbox_skips"] += 1
                    elif atype == "pick_perk":
                        meta_actions["perk_picks"] += 1
                    elif atype == "skip_perk":
                        meta_actions["perk_skips"] += 1

                    obs, _, terminated, truncated, info = env_s.step(a_id)
                    ep_steps[slot_idx] += 1
                    if info.get("gems_earned_on_clear", 0) > 0:
                        gems_on_clear_list.append(int(info["gems_earned_on_clear"]))
                    d_idx = int(info.get("dungeon_idx", 0))
                    if d_idx > ep_max_dungeon[slot_idx]:
                        ep_max_dungeon[slot_idx] = d_idx

                    if terminated or truncated:
                        active[slot_idx] = False
                        if truncated:
                            truncated_count += 1
                        win = bool(info.get("victory", False))
                        cleared = int(info.get("dungeons_completed", 0))
                        kills = int(info.get("monsters_killed", 0))
                        max_d = ep_max_dungeon[slot_idx]

                        victories.append(win)
                        dungeons_cleared_list.append(cleared)
                        max_dungeon_list.append(max_d)
                        monsters_killed_list.append(kills)
                        steps_list.append(ep_steps[slot_idx])

                        bucket = "WIN" if win else f"D{min(max(max_d, 0), 8)}"
                        histogram[bucket] += 1
                    else:
                        obs_slots[slot_idx] = obs

    for env in envs:
        if hasattr(env, "close"):
            env.close()

    if was_training:
        model.train()

    return {
        "win_rate": float(np.mean(victories)) if victories else 0.0,
        "mean_dungeons_cleared": (
            float(np.mean(dungeons_cleared_list)) if dungeons_cleared_list else 0.0
        ),
        "max_dungeon_reached": int(max(max_dungeon_list)) if max_dungeon_list else 0,
        "mean_monsters_killed": (
            float(np.mean(monsters_killed_list)) if monsters_killed_list else 0.0
        ),
        "mean_steps": float(np.mean(steps_list)) if steps_list else 0.0,
        "mean_gems_per_clear": (
            float(np.mean(gems_on_clear_list)) if gems_on_clear_list else 0.0
        ),
        "truncated": int(truncated_count),
        "dungeon_reach_histogram": histogram,
        "meta_actions": meta_actions,
    }


def evaluate_policy(
    model: KrumitEntityNet,
    device: torch.device,
    eval_seeds: int = 100,
    hero_class: str = "warrior",
    hero_level: int = 5,
    prestige_level: int = 9,
    max_steps: int = 2000,
    seed_start: int = 50_000,
    gem_clear_reward_coef: float = 0.005,
    kill_reward: float = 0.08,
    progressive_tier_reward: bool = True,
    unified_hub: bool = True,
    hp_shaping_coef: float = 0.25,
    unified_board: bool = True,
    boss_dmg_shaping_coef: float = 0.40,
) -> dict[str, dict[str, Any]]:
    """Evaluate policy on fixed unseen Dungeon 0 seeds (greedy and stochastic)."""
    seeds = list(range(seed_start, seed_start + eval_seeds))
    return {
        "greedy": _run_eval_mode(
            model=model,
            device=device,
            seeds=seeds,
            deterministic=True,
            hero_class=hero_class,
            hero_level=hero_level,
            prestige_level=prestige_level,
            max_steps=max_steps,
            gem_clear_reward_coef=gem_clear_reward_coef,
            kill_reward=kill_reward,
            progressive_tier_reward=progressive_tier_reward,
            unified_hub=unified_hub,
            hp_shaping_coef=hp_shaping_coef,
            unified_board=unified_board,
            boss_dmg_shaping_coef=boss_dmg_shaping_coef,
        ),
        "stochastic": _run_eval_mode(
            model=model,
            device=device,
            seeds=seeds,
            deterministic=False,
            hero_class=hero_class,
            hero_level=hero_level,
            prestige_level=prestige_level,
            max_steps=max_steps,
            gem_clear_reward_coef=gem_clear_reward_coef,
            kill_reward=kill_reward,
            progressive_tier_reward=progressive_tier_reward,
            unified_hub=unified_hub,
            hp_shaping_coef=hp_shaping_coef,
            unified_board=unified_board,
            boss_dmg_shaping_coef=boss_dmg_shaping_coef,
        ),
    }


def load_weights_partial(
    model: nn.Module, src_state: dict[str, torch.Tensor]
) -> tuple[int, int]:
    """Load exact-matching tensors and zero-pad leading slices for any expanded shapes."""
    dst_state = model.state_dict()
    exact = 0
    sliced = 0
    new_state: dict[str, torch.Tensor] = {}
    for k, dst_t in dst_state.items():
        if k not in src_state:
            new_state[k] = dst_t
            continue
        src_t = src_state[k].to(dtype=dst_t.dtype, device=dst_t.device)
        if k.startswith("value_head.") and src_t.shape != dst_t.shape:
            new_state[k] = dst_t
            continue
        if src_t.shape == dst_t.shape:
            new_state[k] = src_t
            exact += 1
        elif src_t.ndim == dst_t.ndim and all(s <= d for s, d in zip(src_t.shape, dst_t.shape)):
            padded = torch.zeros_like(dst_t)
            slices = tuple(slice(0, s) for s in src_t.shape)
            padded[slices] = src_t
            new_state[k] = padded
            sliced += 1
        else:
            new_state[k] = dst_t
    model.load_state_dict(new_state)
    return exact, sliced


def save_fdr_pool(path: Path, pool_data: dict[str, Any]) -> None:
    """Atomically persist exported FDR pool snapshots to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(pool_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_path, path)


class SILReplayBuffer:
    """Prioritized episode replay buffer for Self-Imitation Learning (Oh et al.)."""

    def __init__(self, capacity: int = 20_000) -> None:
        self.capacity = max(1, int(capacity))
        self._episodes: list[tuple[tuple[int, int, int, float, int], dict[str, np.ndarray], np.ndarray, np.ndarray]] = []
        self._seq = 0
        self.total_transitions = 0
        self._dirty = False
        self._flat_obs: dict[str, np.ndarray] | None = None
        self._flat_actions: np.ndarray | None = None
        self._flat_returns: np.ndarray | None = None

    def __len__(self) -> int:
        return self.total_transitions

    def add_episode(
        self,
        obs_list: list[dict[str, np.ndarray]],
        actions_list: list[int],
        rewards_list: list[float],
        gamma: float,
        dungeons_completed: int,
        max_dungeon: int,
        dungeons_gained: int | None = None,
        victory: bool = False,
    ) -> None:
        n = len(actions_list)
        if n == 0:
            return
        rets = np.zeros(n, dtype=np.float32)
        g = 0.0
        for t in range(n - 1, -1, -1):
            g = float(rewards_list[t]) + gamma * g
            rets[t] = g
        obs_arrs = {
            k: np.stack([o[k] for o in obs_list], axis=0) for k in obs_list[0].keys()
        }
        acts_arr = np.asarray(actions_list, dtype=np.int64)
        total_ret = float(sum(rewards_list))
        gained = int(dungeons_completed) if dungeons_gained is None else int(dungeons_gained)
        self._seq += 1
        prio = (
            1 if victory else 0,
            gained,
            int(dungeons_completed),
            total_ret,
            self._seq,
        )
        self._episodes.append((prio, obs_arrs, acts_arr, rets))
        self.total_transitions += n
        while self.total_transitions > self.capacity and len(self._episodes) > 1:
            min_idx = min(range(len(self._episodes)), key=lambda i: self._episodes[i][0])
            _, _, dropped_acts, _ = self._episodes.pop(min_idx)
            self.total_transitions -= len(dropped_acts)
        self._dirty = True

    def _rebuild(self) -> None:
        keys = self._episodes[0][1].keys()
        self._flat_obs = {
            k: np.concatenate([ep[1][k] for ep in self._episodes], axis=0) for k in keys
        }
        self._flat_actions = np.concatenate([ep[2] for ep in self._episodes], axis=0)
        self._flat_returns = np.concatenate([ep[3] for ep in self._episodes], axis=0)
        self._dirty = False

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        if self._dirty or self._flat_obs is None:
            self._rebuild()
        assert self._flat_obs is not None and self._flat_actions is not None and self._flat_returns is not None
        idx = rng.integers(0, self.total_transitions, size=batch_size)
        return (
            {k: v[idx] for k, v in self._flat_obs.items()},
            self._flat_actions[idx],
            self._flat_returns[idx],
        )


def save_checkpoint(
    path: Path,
    model: KrumitEntityNet,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    update: int,
    best_score: tuple[float, float, float],
    args: argparse.Namespace,
    vocab: Vocab,
) -> None:
    """Atomically save training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "update": update,
        "best_score": list(best_score),
        "args": vars(args),
        "vocab_sizes": {
            "tile": vocab.TILE_VOCAB_SIZE,
            "perk": vocab.PERK_VOCAB_SIZE,
            "dungeon": vocab.DUNGEON_VOCAB_SIZE,
        },
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def masked_policy_stats(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    actions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute log_prob(actions) and entropy strictly over legal actions."""
    mask = action_mask.bool()
    masked_logits = logits.masked_fill(~mask, -1e9)
    log_probs_all = torch.log_softmax(masked_logits, dim=-1)
    probs = torch.softmax(masked_logits, dim=-1)

    selected_logprob = log_probs_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    # Zero illegal entries before multiplying so illegal logits never contribute or NaN.
    safe_log_probs = torch.where(mask, log_probs_all, torch.zeros_like(log_probs_all))
    safe_probs = torch.where(mask, probs, torch.zeros_like(probs))
    entropy = -(safe_probs * safe_log_probs).sum(dim=-1)
    return selected_logprob, entropy


def _summarize_episodes(ep_buf: deque[dict[str, Any]]) -> dict[str, float]:
    if not ep_buf:
        return {}
    return {
        "count": float(len(ep_buf)),
        "return": float(np.mean([e["episode_return"] for e in ep_buf])),
        "length": float(np.mean([e["episode_length"] for e in ep_buf])),
        "dungeons": float(np.mean([e["dungeons_completed"] for e in ep_buf])),
        "max_dungeon": float(np.mean([e["max_dungeon"] for e in ep_buf])),
        "kills": float(np.mean([e["monsters_killed"] for e in ep_buf])),
        "win_rate": float(np.mean([float(e["victory"]) for e in ep_buf])),
    }


def _build_model(args: argparse.Namespace, vocab: Vocab, device: torch.device) -> KrumitEntityNet:
    return KrumitEntityNet(
        tile_vocab_size=vocab.TILE_VOCAB_SIZE,
        perk_vocab_size=vocab.PERK_VOCAB_SIZE,
        dungeon_vocab_size=vocab.DUNGEON_VOCAB_SIZE,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        num_actions=NUM_ACTIONS,
        global_feat_dim=args.global_feat_dim,
        board_feat_dim=args.board_feat_dim,
        belt_feat_dim=args.belt_feat_dim,
        use_next_tile=True,
        next_tile_feat_dim=args.next_tile_feat_dim,
        num_value_bins=args.num_value_bins,
        v_min=args.v_min,
        v_max=args.v_max,
        use_value_attn_pool=args.use_value_attn_pool,
        detach_value_trunk=args.detach_value_trunk,
        value_n_layers=args.value_n_layers,
    ).to(device)


def train(args: argparse.Namespace) -> None:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_spec = args.train_device if args.train_device != "auto" else args.device
    train_device = resolve_device(train_spec)
    rollout_device = resolve_device(args.rollout_device)
    torch.set_num_threads(
        max(1, args.rollout_threads) if train_device.type != "cpu" else 4
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = save_dir / "metrics.jsonl"

    vocab = Vocab()
    model = _build_model(args, vocab, train_device)
    if rollout_device == train_device:
        rollout_model = model
    else:
        rollout_model = _build_model(args, vocab, rollout_device)
        sync_rollout_weights(model, rollout_model, rollout_device)

    def _is_critic_param(name: str) -> bool:
        return ("value_head" in name) or ("value_attn" in name) or ("value_encoder" in name)

    critic_params = [p for n, p in model.named_parameters() if _is_critic_param(n)]
    policy_params = [p for n, p in model.named_parameters() if not _is_critic_param(n)]
    optimizer = torch.optim.AdamW(
        [
            {"params": policy_params, "lr": args.lr, "is_critic": False},
            {"params": critic_params, "lr": args.lr * args.critic_lr_mult, "is_critic": True},
        ],
        eps=1e-5,
        weight_decay=1e-4,
    )

    global_step = 0
    start_update = 0
    best_score: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    ref_model: KrumitEntityNet | None = None

    if args.resume:
        ckpt = torch.load(args.resume, map_location=train_device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt.get("global_step", 0))
        start_update = int(ckpt.get("update", 0))
        raw_best = ckpt.get("best_score", [-1.0, -1.0, -1.0])
        best_score = (float(raw_best[0]), float(raw_best[1]), float(raw_best[2]))
        sync_rollout_weights(model, rollout_model, rollout_device)
        print(
            f"[Resume] Loaded {args.resume} at step={global_step}, "
            f"update={start_update}, best_score={best_score}"
        )
        if args.kl_ref_coef > 0.0 and args.init_from:
            ref_ckpt = torch.load(args.init_from, map_location=train_device, weights_only=False)
            ref_model = _build_model(args, vocab, train_device)
            load_weights_partial(ref_model, ref_ckpt["model_state_dict"])
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            print(f"[KLRef] Loaded frozen reference policy from {args.init_from}")
    elif args.init_from:
        init_ckpt = torch.load(args.init_from, map_location=train_device, weights_only=False)
        init_sd = init_ckpt["model_state_dict"]
        exact, sliced = load_weights_partial(model, init_sd)
        # Warm-start dedicated value_encoder from transferred policy encoder layers if absent in checkpoint.
        val_warm_layers = 0
        if args.value_n_layers > 0 and not any(k.startswith("value_encoder.") for k in init_sd):
            with torch.no_grad():
                n_copy = min(len(model.value_encoder.layers), len(model.encoder.layers))
                for li in range(n_copy):
                    model.value_encoder.layers[li].load_state_dict(
                        model.encoder.layers[li].state_dict()
                    )
                    val_warm_layers += 1
                model.value_encoder_norm.load_state_dict(model.encoder_norm.state_dict())
        if args.soften_policy_heads > 0.0 and abs(args.soften_policy_heads - 1.0) > 1e-6:
            head_prefixes = (
                "head_select_board.",
                "head_target_board.",
                "head_replace_belt.",
                "head_toggle_belt.",
                "head_confirm_belt.",
                "head_cancel_belt_confirm.",
                "head_target_belt.",
                "head_pick_treasure.",
                "head_pick_perk.",
                "head_shop_buy.",
                "head_global.",
                "head_deck_trash.",
                "head_discard_board.",
            )
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name.startswith(head_prefixes):
                        p.mul_(args.soften_policy_heads)
        sync_rollout_weights(model, rollout_model, rollout_device)
        print(
            f"[InitFrom] Transferred {args.init_from} (exact={exact}, sliced={sliced}, "
            f"val_enc_warm={val_warm_layers}, soften={args.soften_policy_heads}) with fresh optimizer/schedule"
        )
        if args.kl_ref_coef > 0.0:
            ref_model = _build_model(args, vocab, train_device)
            load_weights_partial(ref_model, init_sd)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            print(
                f"[KLRef] Frozen reference policy loaded from {args.init_from} "
                f"(coef={args.kl_ref_coef}->{args.kl_ref_coef_end}, macro_mult={args.kl_ref_macro_mult})"
            )

    if args.num_workers == 0:
        vec_env: SubprocKrumitVecEnv | SyncKrumitVecEnv = SyncKrumitVecEnv(
            num_envs=max(1, args.envs_per_worker),
            hero_class=args.hero,
            hero_level=args.hero_level,
            prestige_level=args.prestige,
            max_steps=args.max_steps,
            fdr_prob=args.fdr_prob,
            base_seed=args.seed,
            gem_clear_reward_coef=args.gem_reward_coef,
            kill_reward=args.kill_reward,
            progressive_tier_reward=args.progressive_tier_reward,
            unified_hub=True,
            hp_shaping_coef=args.hp_shaping_coef,
            unified_board=args.unified_board,
            boss_dmg_shaping_coef=args.boss_dmg_shaping_coef,
            boss_fdr_ratio=args.boss_fdr_ratio,
        )
    else:
        vec_env = SubprocKrumitVecEnv(
            num_workers=args.num_workers,
            envs_per_worker=args.envs_per_worker,
            hero_class=args.hero,
            hero_level=args.hero_level,
            prestige_level=args.prestige,
            max_steps=args.max_steps,
            fdr_prob=args.fdr_prob,
            base_seed=args.seed,
            gem_clear_reward_coef=args.gem_reward_coef,
            kill_reward=args.kill_reward,
            progressive_tier_reward=args.progressive_tier_reward,
            unified_hub=True,
            hp_shaping_coef=args.hp_shaping_coef,
            unified_board=args.unified_board,
            boss_dmg_shaping_coef=args.boss_dmg_shaping_coef,
            boss_fdr_ratio=args.boss_fdr_ratio,
        )

    if args.init_fdr_pool:
        with Path(args.init_fdr_pool).open("rb") as f:
            fdr_seed_data = pickle.load(f)
        vec_env.import_fdr_pool(fdr_seed_data)
        fdr_st = vec_env.get_fdr_stats()
        boss_sz = fdr_st.get("boss_pool_sizes") or {}
        boss_msg = f" boss={boss_sz}" if boss_sz else ""
        print(f"[InitFDR] Loaded {args.init_fdr_pool} -> {fdr_st['pool_sizes']}{boss_msg}")

    num_envs = vec_env.num_envs
    batch_size = args.rollout_steps * num_envs
    num_updates = max(1, math.ceil(args.total_steps / batch_size))

    print(
        f"[Init] hero={args.hero} L{args.hero_level} P{args.prestige} | num_envs={num_envs} | batch_size={batch_size} | "
        f"minibatch_size={args.minibatch_size} | rollout_device={rollout_device} | "
        f"train_device={train_device} | total_steps={args.total_steps} | "
        f"gamma={args.gamma} | gae={args.gae_lambda}/{args.val_gae_lambda} | fdr_prob={args.fdr_prob} | "
        f"gem_coef={args.gem_reward_coef} | kill_rew={args.kill_reward} | "
        f"hp_shape={args.hp_shaping_coef} | boss_shape={args.boss_dmg_shaping_coef} | "
        f"boss_fdr={args.boss_fdr_ratio} | unified_board={args.unified_board} | "
        f"v_bins={args.num_value_bins} (max={args.v_max}) | "
        f"detach_v={args.detach_value_trunk} | val_layers={args.value_n_layers} | hl_sigma={args.hl_sigma_ratio} | "
        f"kl_ref={args.kl_ref_coef}->{args.kl_ref_coef_end}(m={args.kl_ref_macro_mult}) | "
        f"critic_lr_mult={args.critic_lr_mult} | adaptive_ent={args.adaptive_ent} | "
        f"macro_coef={args.macro_coef} | macro_gamma={args.macro_gamma} | "
        f"sil_coef={args.sil_coef} | exit_start={args.exit_start_update}(clears_only={args.exit_clears_only})"
    )

    sil_buf = SILReplayBuffer(capacity=args.sil_capacity) if args.sil_coef > 0.0 else None
    exit_buf = ExpertReplayBuffer(capacity=args.exit_capacity) if args.exit_coef > 0.0 else None
    exit_model_kwargs = {
        "d_model": args.d_model,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "num_actions": NUM_ACTIONS,
        "global_feat_dim": args.global_feat_dim,
        "board_feat_dim": args.board_feat_dim,
        "belt_feat_dim": args.belt_feat_dim,
        "use_next_tile": True,
        "next_tile_feat_dim": args.next_tile_feat_dim,
        "num_value_bins": args.num_value_bins,
        "v_min": args.v_min,
        "v_max": args.v_max,
        "use_value_attn_pool": args.use_value_attn_pool,
        "detach_value_trunk": args.detach_value_trunk,
        "value_n_layers": args.value_n_layers,
    }
    track_eps = (sil_buf is not None) or (args.macro_coef > 0.0)
    ep_obs_steps: list[list[dict[str, np.ndarray]]] = [[] for _ in range(num_envs)]
    ep_act_steps: list[list[int]] = [[] for _ in range(num_envs)]
    ep_logp_steps: list[list[float]] = [[] for _ in range(num_envs)]
    ep_val_steps: list[list[float]] = [[] for _ in range(num_envs)]
    ep_rew_steps: list[list[float]] = [[] for _ in range(num_envs)]
    rng = np.random.default_rng(args.seed + 999)
    draft_explore_ep = [
        bool(rng.random() < args.draft_explore_prob) for _ in range(num_envs)
    ]
    tier_macro_baseline = np.zeros(9, dtype=np.float32)
    tier_macro_counts = np.zeros(9, dtype=np.int64)
    tier_macro_alpha = 0.05
    log_alpha_micro = math.log(0.0005)
    log_alpha_meso = math.log(0.001)
    log_alpha_macro = math.log(0.003)

    try:
        next_obs = vec_env.reset()
        next_done = np.zeros(num_envs, dtype=bool)

        # Allocate rollout buffers matching the exact observation schema.
        obs_buf: dict[str, np.ndarray] = {
            k: np.zeros((args.rollout_steps, num_envs, *v.shape[1:]), dtype=v.dtype)
            for k, v in next_obs.items()
        }
        actions_buf = np.zeros((args.rollout_steps, num_envs), dtype=np.int64)
        logprobs_buf = np.zeros((args.rollout_steps, num_envs), dtype=np.float32)
        rewards_buf = np.zeros((args.rollout_steps, num_envs), dtype=np.float32)
        dones_buf = np.zeros((args.rollout_steps, num_envs), dtype=bool)
        values_buf = np.zeros((args.rollout_steps, num_envs), dtype=np.float32)

        full_ep_history: deque[dict[str, Any]] = deque(maxlen=200)
        fdr_ep_history: deque[dict[str, Any]] = deque(maxlen=200)

        next_eval_step = (
            ((global_step // args.eval_every) + 1) * args.eval_every
            if args.eval_every > 0
            else args.total_steps + 1
        )
        train_start_time = time.perf_counter()

        for update in range(start_update + 1, num_updates + 1):
            update_start_time = time.perf_counter()

            # Anneal learning rate and entropy coefficient.
            progress = min(1.0, global_step / max(1, args.total_steps))
            current_lr = compute_scheduled_lr(args.lr, progress, args.lr_schedule)
            current_ent_coef = args.ent_coef + progress * (args.ent_coef_end - args.ent_coef)
            current_kl_ref_coef = args.kl_ref_coef + progress * (
                args.kl_ref_coef_end - args.kl_ref_coef
            )
            for pg in optimizer.param_groups:
                pg["lr"] = current_lr * (args.critic_lr_mult if pg.get("is_critic") else 1.0)
            if args.adaptive_ent:
                ent_coef_micro = math.exp(log_alpha_micro)
                ent_coef_meso = math.exp(log_alpha_meso)
                ent_coef_macro = math.exp(log_alpha_macro)
            else:
                ent_coef_micro = current_ent_coef
                ent_coef_meso = current_ent_coef
                ent_coef_macro = current_ent_coef * args.meta_ent_mult

            macro_samples: list[tuple[dict[str, np.ndarray], int, float, float]] = []

            # Collect rollout.
            rollout_model.eval()
            for step in range(args.rollout_steps):
                global_step += num_envs
                for k, v in next_obs.items():
                    obs_buf[k][step] = v
                dones_buf[step] = next_done

                with torch.no_grad():
                    obs_t = obs_to_tensors(next_obs, rollout_device)
                    masked_logits_t, value_t = rollout_model(obs_t)
                    is_meta_step = next_obs["global_feats"][:, 75] > 0.5
                    is_early_tier = next_obs["global_feats"][:, 14] <= (2.0 / 8.0 + 1e-4)
                    use_draft_temp = (args.draft_explore_prob > 0.0) and any(
                        draft_explore_ep[i] and bool(is_meta_step[i]) and bool(is_early_tier[i])
                        for i in range(num_envs)
                    )
                    if use_draft_temp:
                        eff_logits = masked_logits_t.clone()
                        for i in range(num_envs):
                            if draft_explore_ep[i] and bool(is_meta_step[i]) and bool(is_early_tier[i]):
                                eff_logits[i] = eff_logits[i] / args.draft_explore_temp
                        dist = torch.distributions.Categorical(logits=eff_logits)
                    else:
                        dist = torch.distributions.Categorical(logits=masked_logits_t)
                    action_t = dist.sample()
                    logprob_t = dist.log_prob(action_t)

                action_np = action_t.cpu().numpy()
                logprob_np = logprob_t.cpu().numpy()
                value_np = value_t.view(-1).cpu().numpy()
                actions_buf[step] = action_np
                logprobs_buf[step] = logprob_np
                values_buf[step] = value_np

                if track_eps:
                    for env_i in range(num_envs):
                        ep_obs_steps[env_i].append({k: v[env_i].copy() for k, v in next_obs.items()})
                        ep_act_steps[env_i].append(int(action_np[env_i]))
                        ep_logp_steps[env_i].append(float(logprob_np[env_i]))
                        ep_val_steps[env_i].append(float(value_np[env_i]))

                next_obs, rewards, terminateds, truncateds, infos = vec_env.step(
                    action_np
                )
                rewards_buf[step] = rewards
                next_done = np.logical_or(terminateds, truncateds)

                if track_eps:
                    for env_i in range(num_envs):
                        ep_rew_steps[env_i].append(float(rewards[env_i]))

                final_mask = infos["_final_info"]
                if np.any(final_mask):
                    final_info_list = infos["final_info"]
                    for env_i in np.flatnonzero(final_mask):
                        idx_e = int(env_i)
                        ep = final_info_list[idx_e]
                        was_draft_exp = draft_explore_ep[idx_e]
                        if ep is not None:
                            if ep.get("is_fdr", False):
                                fdr_ep_history.append(ep)
                            else:
                                full_ep_history.append(ep)
                            if not ep.get("truncated", False):
                                is_fdr_ep = bool(ep.get("is_fdr", False))
                                if (
                                    (not is_fdr_ep)
                                    and (not was_draft_exp)
                                    and args.macro_coef > 0.0
                                    and len(ep_rew_steps[idx_e]) > 0
                                ):
                                    g_macro = 0.0
                                    for t_idx in range(len(ep_rew_steps[idx_e]) - 1, -1, -1):
                                        g_macro = float(ep_rew_steps[idx_e][t_idx]) + args.macro_gamma * g_macro
                                        if ep_obs_steps[idx_e][t_idx]["global_feats"][75] > 0.5:
                                            tier = int(
                                                np.clip(
                                                    round(float(ep_obs_steps[idx_e][t_idx]["global_feats"][14]) * 8.0),
                                                    0,
                                                    8,
                                                )
                                            )
                                            b_val = float(tier_macro_baseline[tier])
                                            c_val = int(tier_macro_counts[tier])
                                            if c_val == 0:
                                                tier_macro_baseline[tier] = g_macro
                                            else:
                                                tier_macro_baseline[tier] = (
                                                    (1.0 - tier_macro_alpha) * b_val
                                                    + tier_macro_alpha * g_macro
                                                )
                                            tier_macro_counts[tier] += 1
                                            if c_val >= 8:
                                                macro_samples.append(
                                                    (
                                                        ep_obs_steps[idx_e][t_idx],
                                                        ep_act_steps[idx_e][t_idx],
                                                        ep_logp_steps[idx_e][t_idx],
                                                        g_macro - b_val,
                                                    )
                                                )
                                if (not was_draft_exp) and sil_buf is not None:
                                    dc = int(ep.get("dungeons_completed", 0))
                                    max_d = int(ep.get("max_dungeon", 0))
                                    start_t = int(ep.get("start_tier", 0))
                                    dungeons_gained = max(0, dc - start_t)
                                    keep_sil = (
                                        (dc >= args.sil_min_dungeons)
                                        if not is_fdr_ep
                                        else (
                                            args.sil_include_fdr_clears
                                            and (bool(ep.get("victory", False)) or dungeons_gained >= 1)
                                        )
                                    )
                                    if keep_sil:
                                        sil_buf.add_episode(
                                            ep_obs_steps[idx_e],
                                            ep_act_steps[idx_e],
                                            ep_rew_steps[idx_e],
                                            gamma=args.gamma,
                                            dungeons_completed=dc,
                                            max_dungeon=max_d,
                                            dungeons_gained=(dc if not is_fdr_ep else dungeons_gained),
                                            victory=bool(ep.get("victory", False)),
                                        )
                        if track_eps:
                            ep_obs_steps[idx_e].clear()
                            ep_act_steps[idx_e].clear()
                            ep_logp_steps[idx_e].clear()
                            ep_val_steps[idx_e].clear()
                            ep_rew_steps[idx_e].clear()
                        draft_explore_ep[idx_e] = (
                            float(next_obs["global_feats"][idx_e, 14]) < 0.05
                        ) and (rng.random() < args.draft_explore_prob)

            # Bootstrap value and compute GAE advantages.
            with torch.no_grad():
                next_obs_t = obs_to_tensors(next_obs, rollout_device)
                _, _, _, next_value_t = rollout_model.get_action_and_value(next_obs_t)
                next_value = next_value_t.view(-1).cpu().numpy()

            advantages = np.zeros((args.rollout_steps, num_envs), dtype=np.float32)
            val_advantages = np.zeros((args.rollout_steps, num_envs), dtype=np.float32)
            lastgaelam = np.zeros(num_envs, dtype=np.float32)
            lastvalgaelam = np.zeros(num_envs, dtype=np.float32)
            for t in reversed(range(args.rollout_steps)):
                if t == args.rollout_steps - 1:
                    nextnonterminal = 1.0 - next_done.astype(np.float32)
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones_buf[t + 1].astype(np.float32)
                    nextvalues = values_buf[t + 1]
                delta = (
                    rewards_buf[t]
                    + args.gamma * nextvalues * nextnonterminal
                    - values_buf[t]
                )
                lastgaelam = (
                    delta
                    + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                )
                lastvalgaelam = (
                    delta
                    + args.gamma * args.val_gae_lambda * nextnonterminal * lastvalgaelam
                )
                advantages[t] = lastgaelam
                val_advantages[t] = lastvalgaelam
            returns = val_advantages + values_buf
            ret_var = float(np.var(returns))
            batch_ev = (
                1.0 - float(np.var(returns - values_buf)) / ret_var
                if ret_var > 1e-8
                else 0.0
            )
            batch_vbias = float(np.mean(values_buf - returns))

            # Flatten rollout batch.
            flat_obs = {
                k: v.reshape(batch_size, *v.shape[2:]) for k, v in obs_buf.items()
            }
            flat_actions = actions_buf.reshape(batch_size)
            flat_logprobs = logprobs_buf.reshape(batch_size)
            flat_advantages = advantages.reshape(batch_size)
            flat_returns = returns.reshape(batch_size)
            flat_values = values_buf.reshape(batch_size)

            # PPO update epochs.
            model.train()
            pg_losses: list[float] = []
            v_losses: list[float] = []
            entropies: list[float] = []
            approx_kls: list[float] = []
            clipfracs: list[float] = []
            kl_ref_vals: list[float] = []
            micro_ents: list[torch.Tensor] = []
            meso_ents: list[torch.Tensor] = []
            macro_ents: list[torch.Tensor] = []

            critic_only = bool(args.init_from) and (update <= args.critic_warmup_updates)
            for _epoch in range(args.update_epochs):
                perm = rng.permutation(batch_size)
                for start in range(0, batch_size, args.minibatch_size):
                    mb_idx = perm[start : start + args.minibatch_size]
                    mb_obs = {
                        k: torch.from_numpy(np.ascontiguousarray(v[mb_idx])).to(
                            train_device
                        )
                        for k, v in flat_obs.items()
                    }
                    mb_actions = torch.from_numpy(flat_actions[mb_idx]).to(train_device)
                    mb_logprobs = torch.from_numpy(flat_logprobs[mb_idx]).to(
                        train_device
                    )
                    mb_advantages = torch.from_numpy(flat_advantages[mb_idx]).to(
                        train_device
                    )
                    mb_returns = torch.from_numpy(flat_returns[mb_idx]).to(train_device)
                    mb_values = torch.from_numpy(flat_values[mb_idx]).to(train_device)

                    if mb_advantages.numel() > 1:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (
                            mb_advantages.std() + 1e-8
                        )

                    logits, new_value, v_logits = model.forward_with_vlogits(mb_obs)
                    new_logprob, entropy = masked_policy_stats(
                        logits, mb_obs["action_mask"], mb_actions
                    )

                    logratio = new_logprob - mb_logprobs
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clipfrac = (
                            ((ratio - 1.0).abs() > args.clip_coef).float().mean()
                        )

                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(
                        ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    if model.num_value_bins > 1:
                        with torch.no_grad():
                            target_probs = hl_gauss_targets(
                                mb_returns,
                                args.v_min,
                                args.v_max,
                                model.num_value_bins,
                                sigma_ratio=args.hl_sigma_ratio,
                            )
                        v_loss = -(target_probs * F.log_softmax(v_logits, dim=-1)).sum(dim=-1).mean()
                    else:
                        new_value = new_value.view(-1)
                        v_loss_unclipped = (new_value - mb_returns) ** 2
                        v_clipped = mb_values + torch.clamp(
                            new_value - mb_values, -args.clip_coef, args.clip_coef
                        )
                        v_loss_clipped = (v_clipped - mb_returns) ** 2
                        v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                    is_macro_mb = mb_obs["global_feats"][:, 75] > 0.5
                    is_meso_mb = (~is_macro_mb) & (
                        (
                            mb_obs["global_feats"][:, 0]
                            + mb_obs["global_feats"][:, 1]
                            + mb_obs["global_feats"][:, 2]
                        )
                        > 0.5
                    )
                    is_micro_mb = (~is_macro_mb) & (~is_meso_mb)
                    with torch.no_grad():
                        multi_mb = mb_obs["action_mask"].sum(dim=-1) > 1
                        if bool((is_micro_mb & multi_mb).any()):
                            micro_ents.append(entropy[is_micro_mb & multi_mb].detach())
                        if bool((is_meso_mb & multi_mb).any()):
                            meso_ents.append(entropy[is_meso_mb & multi_mb].detach())
                        if bool((is_macro_mb & multi_mb).any()):
                            macro_ents.append(entropy[is_macro_mb & multi_mb].detach())

                    ent_weights = torch.where(
                        is_macro_mb,
                        ent_coef_macro,
                        torch.where(is_meso_mb, ent_coef_meso, ent_coef_micro),
                    )
                    weighted_ent = (ent_weights * entropy).mean()
                    entropy_loss = entropy.mean()
                    kl_ref_val = 0.0
                    kl_ref_term: torch.Tensor | float = 0.0
                    if (not critic_only) and ref_model is not None and current_kl_ref_coef > 0.0:
                        ref_mask = mb_obs["action_mask"][:, :NUM_ACTIONS].bool()
                        with torch.no_grad():
                            ref_logits, _ = ref_model(mb_obs)
                            ref_logp = torch.log_softmax(
                                ref_logits.masked_fill(~ref_mask, -1e9), dim=-1
                            )
                            ref_p = ref_logp.exp()
                            safe_ref_p = torch.where(ref_mask, ref_p, torch.zeros_like(ref_p))
                            safe_ref_logp = torch.where(
                                ref_mask, ref_logp, torch.zeros_like(ref_logp)
                            )
                        cur_logp = torch.log_softmax(
                            logits.masked_fill(~ref_mask, -1e9), dim=-1
                        )
                        safe_cur_logp = torch.where(
                            ref_mask, cur_logp, torch.zeros_like(cur_logp)
                        )
                        kl_ref_per = (
                            safe_ref_p * (safe_ref_logp - safe_cur_logp)
                        ).sum(dim=-1).clamp(min=0.0)
                        kl_ref_w = torch.where(
                            is_macro_mb,
                            torch.full_like(kl_ref_per, args.kl_ref_macro_mult),
                            torch.ones_like(kl_ref_per),
                        )
                        kl_ref_loss = (kl_ref_w * kl_ref_per).mean()
                        kl_ref_val = float(kl_ref_per.mean().item())
                        kl_ref_term = current_kl_ref_coef * kl_ref_loss
                    if critic_only:
                        loss = args.vf_coef * v_loss
                    else:
                        loss = pg_loss - weighted_ent + args.vf_coef * v_loss + kl_ref_term

                    optimizer.zero_grad()
                    loss.backward()
                    if critic_only:
                        for name, p in model.named_parameters():
                            if (not _is_critic_param(name)) and p.grad is not None:
                                p.grad.zero_()
                    nn.utils.clip_grad_norm_(policy_params, 0.5)
                    nn.utils.clip_grad_norm_(critic_params, 1.0)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    entropies.append(float(entropy_loss.item()))
                    approx_kls.append(float(approx_kl.item()))
                    clipfracs.append(float(clipfrac.item()))
                    kl_ref_vals.append(kl_ref_val)

            mean_ent_micro = (
                float(torch.cat(micro_ents).mean().item())
                if micro_ents and sum(x.numel() for x in micro_ents) >= 16
                else float("nan")
            )
            mean_ent_meso = (
                float(torch.cat(meso_ents).mean().item())
                if meso_ents and sum(x.numel() for x in meso_ents) >= 16
                else float("nan")
            )
            mean_ent_macro = (
                float(torch.cat(macro_ents).mean().item())
                if macro_ents and sum(x.numel() for x in macro_ents) >= 16
                else float("nan")
            )
            if (not critic_only) and args.adaptive_ent:
                if not math.isnan(mean_ent_micro):
                    log_alpha_micro = min(
                        math.log(0.01),
                        max(
                            math.log(0.0001),
                            log_alpha_micro + args.ent_alpha_lr * (args.target_ent_micro - mean_ent_micro),
                        ),
                    )
                if not math.isnan(mean_ent_meso):
                    log_alpha_meso = min(
                        math.log(0.02),
                        max(
                            math.log(0.0002),
                            log_alpha_meso + args.ent_alpha_lr * (args.target_ent_meso - mean_ent_meso),
                        ),
                    )
                if not math.isnan(mean_ent_macro):
                    log_alpha_macro = min(
                        math.log(0.05),
                        max(
                            math.log(0.0005),
                            log_alpha_macro + args.ent_alpha_lr * (args.target_ent_macro - mean_ent_macro),
                        ),
                    )

            macro_n = len(macro_samples)
            if (not critic_only) and args.macro_coef > 0.0 and macro_n >= 16:
                m_obs_all = {
                    k: np.stack([ms[0][k] for ms in macro_samples], axis=0)
                    for k in macro_samples[0][0].keys()
                }
                m_act_all = np.asarray([ms[1] for ms in macro_samples], dtype=np.int64)
                m_logp_all = np.asarray([ms[2] for ms in macro_samples], dtype=np.float32)
                m_adv_all = np.asarray([ms[3] for ms in macro_samples], dtype=np.float32)

                mb_macro = min(args.minibatch_size, macro_n)
                for _ in range(1):
                    m_perm = rng.permutation(macro_n)
                    for m_start in range(0, macro_n, mb_macro):
                        m_idx = m_perm[m_start : m_start + mb_macro]
                        if len(m_idx) < 2:
                            continue
                        mo = {
                            k: torch.from_numpy(np.ascontiguousarray(v[m_idx])).to(train_device)
                            for k, v in m_obs_all.items()
                        }
                        ma = torch.from_numpy(m_act_all[m_idx]).to(train_device)
                        mlp = torch.from_numpy(m_logp_all[m_idx]).to(train_device)
                        madv = torch.from_numpy(m_adv_all[m_idx]).to(train_device)
                        madv = (madv - madv.mean()) / (madv.std() + 1e-8)

                        m_logits, _ = model(mo)
                        m_new_lp, m_ent = masked_policy_stats(m_logits, mo["action_mask"], ma)
                        m_ratio = (m_new_lp - mlp).exp()
                        m_pg1 = -madv * m_ratio
                        m_pg2 = -madv * torch.clamp(m_ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                        m_pg = torch.max(m_pg1, m_pg2).mean()

                        m_kl_term = 0.0
                        if ref_model is not None and current_kl_ref_coef > 0.0:
                            m_mask = mo["action_mask"][:, : model.num_actions].bool()
                            with torch.no_grad():
                                r_logits_m, _ = ref_model(mo)
                                r_lp_m = torch.log_softmax(r_logits_m.masked_fill(~m_mask, -1e9), dim=-1)
                                r_p_m = torch.where(m_mask, r_lp_m.exp(), torch.zeros_like(r_lp_m))
                                r_lp_m = torch.where(m_mask, r_lp_m, torch.zeros_like(r_lp_m))
                            c_lp_m = torch.log_softmax(m_logits.masked_fill(~m_mask, -1e9), dim=-1)
                            c_lp_m = torch.where(m_mask, c_lp_m, torch.zeros_like(c_lp_m))
                            m_kl_term = current_kl_ref_coef * (r_p_m * (r_lp_m - c_lp_m)).sum(dim=-1).clamp(min=0.0).mean()

                        m_loss = args.macro_coef * (m_pg - ent_coef_macro * m_ent.mean()) + m_kl_term

                        optimizer.zero_grad()
                        m_loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        optimizer.step()

            sil_losses: list[float] = []
            if (
                (not critic_only)
                and sil_buf is not None
                and args.sil_coef > 0.0
                and args.sil_updates > 0
                and len(sil_buf) >= args.minibatch_size
            ):
                for _ in range(args.sil_updates):
                    s_obs_np, s_act_np, s_ret_np = sil_buf.sample(args.minibatch_size, rng)
                    s_obs = obs_to_tensors(s_obs_np, train_device)
                    s_act = torch.from_numpy(s_act_np).to(train_device)
                    s_ret = torch.from_numpy(s_ret_np).to(train_device)

                    s_logits, s_val = model(s_obs)
                    s_logprob, s_ent = masked_policy_stats(s_logits, s_obs["action_mask"], s_act)
                    s_val = s_val.view(-1)
                    adv_sil = torch.clamp(s_ret - s_val.detach(), min=0.0, max=2.0)
                    sil_pg = -(s_logprob * adv_sil).mean()
                    if model.num_value_bins > 1:
                        sil_vf_term = 0.0
                    else:
                        sil_vf_term = 0.01 * 0.5 * (torch.clamp(s_ret - s_val, min=0.0, max=2.0) ** 2).mean()
                    sil_loss = args.sil_coef * (sil_pg + sil_vf_term - ent_coef_micro * s_ent.mean())

                    optimizer.zero_grad()
                    sil_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    sil_losses.append(float(sil_loss.item()))

            exit_losses: list[float] = []
            if (
                (not critic_only)
                and (update >= args.exit_start_update)
                and exit_buf is not None
                and args.exit_coef > 0.0
                and args.exit_episodes > 0
                and args.exit_every > 0
                and (update % args.exit_every == 0)
            ):
                pool_data = vec_env.export_fdr_pool()
                boss_pools_map = {
                    bid: list(blist)
                    for bid, blist in (pool_data.get("boss_pools") or {}).items()
                    if blist
                }
                boss_fails_map = pool_data.get("boss_failure_counts") or {}
                late_tier_snaps: list[dict[str, Any]] = []
                early_tier_snaps: list[dict[str, Any]] = []
                pools_by_t = pool_data.get("pools") or {}
                for t in range(8, 0, -1):
                    t_list = pools_by_t.get(t, [])
                    if t >= 4:
                        late_tier_snaps.extend(t_list)
                    else:
                        early_tier_snaps.extend(t_list)
                rng.shuffle(late_tier_snaps)
                rng.shuffle(early_tier_snaps)
                cand_snaps: list[dict[str, Any] | None] = []
                n_boss_target = max(1, int(0.65 * args.exit_episodes)) if boss_pools_map else 0
                if boss_pools_map and n_boss_target > 0:
                    bids = sorted(boss_pools_map.keys())
                    weights = np.array([float(boss_fails_map.get(b, 0.0)) + 5.0 for b in bids], dtype=np.float64)
                    probs = weights / weights.sum()
                    for _ in range(n_boss_target):
                        chosen_b = str(rng.choice(bids, p=probs))
                        blist = boss_pools_map[chosen_b]
                        cand_snaps.append(blist[int(rng.integers(0, len(blist)))])
                rem_needed = max(0, args.exit_episodes - len(cand_snaps))
                cand_snaps.extend(late_tier_snaps[:rem_needed])
                if len(cand_snaps) < args.exit_episodes:
                    cand_snaps.extend(early_tier_snaps[: args.exit_episodes - len(cand_snaps)])

                ex_records, ex_stats = collect_exit_batch(
                    model_state_dict=model.state_dict(),
                    model_kwargs=exit_model_kwargs,
                    snapshots_serialized=cand_snaps,
                    num_workers=args.exit_workers,
                    num_episodes=args.exit_episodes,
                    num_sims=args.exit_sims,
                    max_depth=32,
                    gamma=args.gamma,
                    max_episode_steps=args.exit_max_steps,
                    temp=args.exit_temp,
                    unified_board=args.unified_board,
                    boss_dmg_shaping_coef=args.boss_dmg_shaping_coef,
                    clears_only=args.exit_clears_only,
                    seed=args.seed + update * 977,
                    hero_class=args.hero,
                    hero_level=args.hero_level,
                    prestige_level=args.prestige,
                )
                for rec in ex_records:
                    exit_buf.add_transitions(
                        rec["obs_list"],
                        rec["policy_targets"],
                        rec["value_targets"],
                        rec["weights"],
                        priority_key=rec["priority_key"],
                    )
                print(
                    f"[ExIt @ {global_step}] eps={ex_stats['episodes']} trans={ex_stats['transitions']} "
                    f"gained={ex_stats['mean_dungeons_gained']:.2f} wins={ex_stats['victories']} "
                    f"buf={len(exit_buf)} time={ex_stats['elapsed_sec']}s",
                    flush=True,
                )

            if (
                (not critic_only)
                and (update >= args.exit_start_update)
                and exit_buf is not None
                and args.exit_coef > 0.0
                and args.exit_updates > 0
                and len(exit_buf) >= args.minibatch_size
            ):
                for _ in range(args.exit_updates):
                    e_obs_np, e_pi_np, e_val_np, e_w_np = exit_buf.sample(args.minibatch_size, rng)
                    e_obs = obs_to_tensors(e_obs_np, train_device)
                    e_pi = torch.from_numpy(e_pi_np).to(train_device)
                    e_val = torch.from_numpy(e_val_np).to(train_device)
                    e_w = torch.from_numpy(e_w_np).to(train_device)

                    e_logits, e_val_pred, e_vlogits = model.forward_with_vlogits(e_obs)
                    e_mask = e_obs["action_mask"][:, :NUM_ACTIONS].bool()
                    e_masked_logits = e_logits.masked_fill(~e_mask, -1e9)
                    e_logp = torch.log_softmax(e_masked_logits, dim=-1)
                    e_safe_logp = torch.where(e_mask, e_logp, torch.zeros_like(e_logp))
                    pi_loss_e = -(e_w * (e_pi * e_safe_logp).sum(dim=-1)).mean()

                    if model.num_value_bins > 1:
                        with torch.no_grad():
                            e_target_probs = hl_gauss_targets(
                                e_val,
                                args.v_min,
                                args.v_max,
                                model.num_value_bins,
                                sigma_ratio=args.hl_sigma_ratio,
                            )
                        v_per = -(e_target_probs * F.log_softmax(e_vlogits, dim=-1)).sum(dim=-1)
                    else:
                        v_per = 0.5 * (e_val_pred.view(-1) - e_val) ** 2
                    v_loss_e = (e_w * v_per).mean()
                    exit_loss = args.exit_coef * (pi_loss_e + 0.5 * v_loss_e)

                    optimizer.zero_grad()
                    exit_loss.backward()
                    nn.utils.clip_grad_norm_(policy_params, 0.5)
                    nn.utils.clip_grad_norm_(critic_params, 1.0)
                    optimizer.step()
                    exit_losses.append(float(exit_loss.item()))

            sync_rollout_weights(model, rollout_model, rollout_device)

            update_elapsed = max(1e-6, time.perf_counter() - update_start_time)
            sps = batch_size / update_elapsed

            if update % args.log_every == 0 or update == num_updates:
                full_stats = _summarize_episodes(full_ep_history)
                fdr_stats = _summarize_episodes(fdr_ep_history)
                pool_info = vec_env.get_fdr_stats()
                sil_size = len(sil_buf) if sil_buf is not None else 0
                mean_sil_loss = float(np.mean(sil_losses)) if sil_losses else 0.0
                exit_size = len(exit_buf) if exit_buf is not None else 0
                mean_exit_loss = float(np.mean(exit_losses)) if exit_losses else 0.0

                train_record = {
                    "type": "train",
                    "step": global_step,
                    "update": update,
                    "elapsed_sec": round(time.perf_counter() - train_start_time, 1),
                    "sps": round(sps, 1),
                    "lr": current_lr,
                    "pg_loss": float(np.mean(pg_losses)),
                    "v_loss": float(np.mean(v_losses)),
                    "entropy": float(np.mean(entropies)),
                    "ent_micro": None if math.isnan(mean_ent_micro) else round(mean_ent_micro, 3),
                    "ent_meso": None if math.isnan(mean_ent_meso) else round(mean_ent_meso, 3),
                    "ent_macro": None if math.isnan(mean_ent_macro) else round(mean_ent_macro, 3),
                    "approx_kl": float(np.mean(approx_kls)),
                    "kl_ref": float(np.mean(kl_ref_vals)) if kl_ref_vals else 0.0,
                    "batch_ev": round(batch_ev, 4),
                    "batch_vbias": round(batch_vbias, 4),
                    "clipfrac": float(np.mean(clipfracs)),
                    "sil_size": sil_size,
                    "sil_loss": mean_sil_loss,
                    "exit_size": exit_size,
                    "exit_loss": mean_exit_loss,
                    "macro_n": macro_n,
                    "full_runs": full_stats,
                    "fdr_runs": fdr_stats,
                    "fdr_pool": pool_info,
                }
                append_jsonl(metrics_path, train_record)

                full_msg = (
                    f"full_win={full_stats['win_rate']:.3f} "
                    f"full_dung={full_stats['dungeons']:.2f} "
                    f"full_kills={full_stats['kills']:.1f}"
                    if full_stats
                    else "full=n/a"
                )
                em_s = f"{mean_ent_micro:.2f}" if not math.isnan(mean_ent_micro) else "n/a"
                ez_s = f"{mean_ent_meso:.2f}" if not math.isnan(mean_ent_meso) else "n/a"
                ex_s = f"{mean_ent_macro:.2f}" if not math.isnan(mean_ent_macro) else "n/a"
                boss_pool_sz = pool_info.get("boss_pool_sizes") or {}
                boss_msg = f" boss={boss_pool_sz}" if boss_pool_sz else ""
                exit_msg = f" exit={exit_size}({mean_exit_loss:.3f})" if args.exit_coef > 0.0 else ""
                print(
                    f"[Step {global_step:>8}/{args.total_steps} | Upd {update:>4}/{num_updates}] "
                    f"sps={sps:6.0f} lr={current_lr:.2e} "
                    f"pg={train_record['pg_loss']:+.4f} vf={train_record['v_loss']:.4f} "
                    f"ev={batch_ev:+.2f}({batch_vbias:+.2f}) "
                    f"ent={em_s}/{ez_s}/{ex_s} kl={train_record['approx_kl']:.4f} "
                    f"klr={train_record['kl_ref']:.3f} "
                    f"sil={sil_size}({mean_sil_loss:.3f}){exit_msg} mac={macro_n} | "
                    f"{full_msg}{boss_msg}",
                    flush=True,
                )

            # Periodic held-out evaluation & checkpointing.
            if global_step >= next_eval_step or update == num_updates:
                eval_results = evaluate_policy(
                    model=rollout_model,
                    device=rollout_device,
                    eval_seeds=args.eval_seeds,
                    hero_class=args.hero,
                    hero_level=args.hero_level,
                    prestige_level=args.prestige,
                    max_steps=args.max_steps,
                    gem_clear_reward_coef=args.gem_reward_coef,
                    kill_reward=args.kill_reward,
                    progressive_tier_reward=args.progressive_tier_reward,
                    unified_hub=True,
                    hp_shaping_coef=args.hp_shaping_coef,
                    unified_board=args.unified_board,
                    boss_dmg_shaping_coef=args.boss_dmg_shaping_coef,
                )
                greedy = eval_results["greedy"]
                stoch = eval_results["stochastic"]

                composite = float(greedy["mean_dungeons_cleared"]) + 3.0 * float(
                    greedy["win_rate"]
                )
                score = (
                    composite,
                    float(greedy["mean_dungeons_cleared"]),
                    float(greedy["mean_monsters_killed"]),
                )
                is_best = score > best_score
                if is_best:
                    best_score = score

                save_checkpoint(
                    save_dir / "latest.pt",
                    model,
                    optimizer,
                    global_step,
                    update,
                    best_score,
                    args,
                    vocab,
                )
                save_fdr_pool(save_dir / "fdr_pool.pkl", vec_env.export_fdr_pool())
                if is_best:
                    save_checkpoint(
                        save_dir / "best.pt",
                        model,
                        optimizer,
                        global_step,
                        update,
                        best_score,
                        args,
                        vocab,
                    )

                eval_record = {
                    "type": "eval",
                    "step": global_step,
                    "update": update,
                    "is_best": is_best,
                    "greedy": greedy,
                    "stochastic": stoch,
                }
                append_jsonl(metrics_path, eval_record)

                print(
                    f"[EVAL @ {global_step}] "
                    f"GREEDY win={greedy['win_rate']:.3f} dung={greedy['mean_dungeons_cleared']:.2f} "
                    f"maxD={greedy['max_dungeon_reached']} kills={greedy['mean_monsters_killed']:.1f} "
                    f"steps={greedy['mean_steps']:.1f} gems/clr={greedy['mean_gems_per_clear']:.1f} "
                    f"trunc={greedy['truncated']} meta={greedy['meta_actions']} "
                    f"hist={greedy['dungeon_reach_histogram']} | "
                    f"STOCH win={stoch['win_rate']:.3f} dung={stoch['mean_dungeons_cleared']:.2f} "
                    f"maxD={stoch['max_dungeon_reached']} kills={stoch['mean_monsters_killed']:.1f} "
                    f"{'*** NEW BEST ***' if is_best else ''}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_every

            if global_step >= args.total_steps:
                break
    finally:
        vec_env.close()


if __name__ == "__main__":
    train(parse_args())
