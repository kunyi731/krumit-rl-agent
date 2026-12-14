"""Multi-core vectorized environment runner with Failure-Driven Restarts (FDR).

Maintains per-worker local FailureDrivenRestartPool buffers so snapshots
never cross process boundaries over IPC, eliminating pickling overhead.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import traceback
from collections import deque
from typing import Any

import numpy as np

from rl.env import KrumitRLEnv
from sim.engine import KrumitSimulator


class FailureDrivenRestartPool:
    """Per-tier and D5-D8 boss-encounter ring buffers weighted by empirical failures."""

    def __init__(
        self,
        capacity_per_tier: int = 64,
        min_tier: int = 1,
        max_tier: int = 8,
        decay: float = 0.995,
        capacity_per_boss: int = 32,
        boss_fdr_ratio: float = 0.30,
    ) -> None:
        self.capacity_per_tier = capacity_per_tier
        self.min_tier = min_tier
        self.max_tier = max_tier
        self.decay = decay
        self.capacity_per_boss = capacity_per_boss
        self.boss_fdr_ratio = float(boss_fdr_ratio)
        self.pools: dict[int, deque[Any]] = {
            t: deque(maxlen=capacity_per_tier) for t in range(min_tier, max_tier + 1)
        }
        self.failure_counts: dict[int, float] = {
            t: 0.0 for t in range(min_tier, max_tier + 1)
        }
        self.boss_pools: dict[str, deque[Any]] = {}
        self.boss_failure_counts: dict[str, float] = {}

    def add_snapshot(self, tier: int, snapshot: Any) -> None:
        """Store a simulator snapshot for dungeon `tier` if within valid bounds."""
        if self.min_tier <= tier <= self.max_tier:
            self.pools[tier].append(snapshot)

    def add_boss_snapshot(self, boss_id: str, snapshot: Any) -> None:
        """Store a simulator snapshot capturing a live D5-D8 boss encounter on board."""
        if not boss_id:
            return
        if boss_id not in self.boss_pools:
            self.boss_pools[boss_id] = deque(maxlen=self.capacity_per_boss)
            self.boss_failure_counts.setdefault(boss_id, 0.0)
        self.boss_pools[boss_id].append(snapshot)

    def record_full_run_outcome(self, died_tier: int | None) -> None:
        """Decay failure counts and increment the tier where a full run died."""
        for t in self.failure_counts:
            self.failure_counts[t] *= self.decay
        if died_tier is not None and self.min_tier <= died_tier <= self.max_tier:
            self.failure_counts[died_tier] += 1.0

    def record_boss_outcome(self, boss_id: str | None, survived: bool) -> None:
        """Decay boss failure counts and increment on defeat against `boss_id`."""
        for bid in self.boss_failure_counts:
            self.boss_failure_counts[bid] *= self.decay
        if (not survived) and boss_id:
            self.boss_failure_counts[boss_id] = self.boss_failure_counts.get(boss_id, 0.0) + 1.0

    def has_boss_snapshots(self) -> bool:
        return any(len(buf) > 0 for buf in self.boss_pools.values())

    def is_empty(self) -> bool:
        """Return True if no snapshots are buffered in any tier or boss pool."""
        return all(len(buf) == 0 for buf in self.pools.values()) and (not self.has_boss_snapshots())

    def sample_snapshot_with_kind(self, rng: np.random.Generator) -> tuple[Any | None, bool]:
        """Sample either from boss-encounter FDR or tier FDR; returns `(snapshot, is_boss_fdr)`."""
        has_tier = any(len(buf) > 0 for buf in self.pools.values())
        has_boss = self.has_boss_snapshots()
        if not has_tier and not has_boss:
            return None, False

        pick_boss = has_boss and (
            (not has_tier) or (self.boss_fdr_ratio > 0.0 and float(rng.random()) < self.boss_fdr_ratio)
        )
        if pick_boss:
            non_empty_boss = [bid for bid, buf in self.boss_pools.items() if len(buf) > 0]
            uniform_b = np.ones(len(non_empty_boss), dtype=np.float64) / len(non_empty_boss)
            fail_wb = np.sqrt(
                np.array(
                    [self.boss_failure_counts.get(bid, 0.0) + 1.0 for bid in non_empty_boss],
                    dtype=np.float64,
                )
            )
            fail_pb = fail_wb / fail_wb.sum()
            probs_b = 0.5 * uniform_b + 0.5 * fail_pb
            boss_id = str(rng.choice(non_empty_boss, p=probs_b))
            buf_b = self.boss_pools[boss_id]
            snap_b = buf_b[int(rng.integers(0, len(buf_b)))]
            cloned_b = snap_b.clone() if hasattr(snap_b, "clone") else copy.deepcopy(snap_b)
            return cloned_b, True

        total_fc = sum(self.failure_counts.values())
        if total_fc <= 1e-6:
            active_frontier = 2
        else:
            cum = 0.0
            active_frontier = 2
            thresh = 0.90 * total_fc
            for t in range(self.min_tier, self.max_tier + 1):
                cum += self.failure_counts[t]
                if cum >= thresh:
                    active_frontier = max(2, t)
                    break
        tier_cap = min(self.max_tier, active_frontier + 1)
        non_empty = [
            t for t, buf in self.pools.items() if t <= tier_cap and len(buf) > 0
        ]
        if not non_empty:
            non_empty = [t for t, buf in self.pools.items() if len(buf) > 0]
        if not non_empty:
            return None, False
        uniform = np.ones(len(non_empty), dtype=np.float64) / len(non_empty)
        fail_w = np.sqrt(
            np.array([self.failure_counts[t] + 1.0 for t in non_empty], dtype=np.float64)
        )
        fail_p = fail_w / fail_w.sum()
        probs = 0.5 * uniform + 0.5 * fail_p
        tier = int(rng.choice(non_empty, p=probs))
        buf = self.pools[tier]
        idx = int(rng.integers(0, len(buf)))
        snap = buf[idx]
        # Return an independent copy so stepping the env cannot mutate the buffered snapshot.
        cloned = snap.clone() if hasattr(snap, "clone") else copy.deepcopy(snap)
        return cloned, False

    def sample_snapshot(self, rng: np.random.Generator) -> Any | None:
        """Sample a snapshot within 90th-percentile failure frontier + 1 with balanced uniform + sqrt(failure) weights."""
        return self.sample_snapshot_with_kind(rng)[0]

    def stats(self) -> dict[str, dict[Any, float | int]]:
        """Return lightweight counts and failure weights for diagnostics."""
        return {
            "pool_sizes": {t: len(buf) for t, buf in self.pools.items()},
            "failure_counts": {t: round(v, 3) for t, v in self.failure_counts.items()},
            "boss_pool_sizes": {bid: len(buf) for bid, buf in self.boss_pools.items()},
            "boss_failure_counts": {bid: round(v, 3) for bid, v in self.boss_failure_counts.items()},
        }

    def export_state(self) -> dict[str, Any]:
        """Export pickleable pool snapshots (without Catalog) and failure counts."""
        return {
            "pools": {
                t: [s.export_snapshot() for s in buf] for t, buf in self.pools.items()
            },
            "failure_counts": dict(self.failure_counts),
            "boss_pools": {
                bid: [s.export_snapshot() for s in buf] for bid, buf in self.boss_pools.items()
            },
            "boss_failure_counts": dict(self.boss_failure_counts),
        }

    def import_state(self, data: dict[str, Any], catalog: Any) -> None:
        """Load snapshots and failure counts from an exported dict."""
        pools_in = data.get("pools") or {}
        for t in range(self.min_tier, self.max_tier + 1):
            self.pools[t].clear()
            for snap in pools_in.get(t, []):
                if len(self.pools[t]) >= self.capacity_per_tier:
                    break
                self.pools[t].append(KrumitSimulator.from_snapshot(snap, catalog))
        fc_in = data.get("failure_counts") or {}
        for t in range(self.min_tier, self.max_tier + 1):
            self.failure_counts[t] = float(fc_in.get(t, 0.0))
        self.boss_pools.clear()
        self.boss_failure_counts.clear()
        boss_pools_in = data.get("boss_pools") or {}
        boss_fc_in = data.get("boss_failure_counts") or {}
        for bid, snaps in boss_pools_in.items():
            dq: deque[Any] = deque(maxlen=self.capacity_per_boss)
            for snap in snaps[: self.capacity_per_boss]:
                dq.append(KrumitSimulator.from_snapshot(snap, catalog))
            self.boss_pools[str(bid)] = dq
        for bid, fc in boss_fc_in.items():
            self.boss_failure_counts[str(bid)] = float(fc)


def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Stack per-env observation dicts along batch axis 0."""
    keys = obs_list[0].keys()
    return {k: np.stack([obs[k] for obs in obs_list], axis=0) for k in keys}


def _concat_obs(obs_batches: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate worker observation batches along batch axis 0."""
    keys = obs_batches[0].keys()
    return {k: np.concatenate([batch[k] for batch in obs_batches], axis=0) for k in keys}


class _LocalEnvGroup:
    """Manages a group of KrumitRLEnv instances with a local FDR pool and auto-reset."""

    def __init__(
        self,
        num_envs: int,
        hero_class: str = "warrior",
        hero_level: int = 5,
        prestige_level: int = 9,
        max_steps: int = 2000,
        fdr_prob: float = 0.4,
        base_seed: int = 0,
        gem_clear_reward_coef: float = 0.005,
        kill_reward: float = 0.08,
        progressive_tier_reward: bool = True,
        unified_hub: bool = True,
        hp_shaping_coef: float = 0.25,
        unified_board: bool = True,
        boss_dmg_shaping_coef: float = 0.40,
        boss_fdr_ratio: float = 0.30,
    ) -> None:
        self.num_envs = num_envs
        self.fdr_prob = float(fdr_prob)
        self.rng = np.random.default_rng(base_seed)
        self.envs = [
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
            for _ in range(num_envs)
        ]
        self.fdr_pool = FailureDrivenRestartPool(boss_fdr_ratio=boss_fdr_ratio)
        self.is_fdr = [False] * num_envs
        self.is_boss_fdr = [False] * num_envs
        self.ep_start_tier = np.zeros(num_envs, dtype=np.int32)
        self.ep_returns = np.zeros(num_envs, dtype=np.float32)
        self.ep_lengths = np.zeros(num_envs, dtype=np.int32)
        self.ep_max_dungeon = np.zeros(num_envs, dtype=np.int32)

    def set_fdr_prob(self, prob: float) -> None:
        self.fdr_prob = float(prob)

    def reset(self) -> dict[str, np.ndarray]:
        obs_list: list[dict[str, np.ndarray]] = []
        for i, env in enumerate(self.envs):
            seed = int(self.rng.integers(0, 2**31 - 1))
            obs = env.reset(seed=seed)
            obs_list.append(obs)
            self.is_fdr[i] = False
            self.is_boss_fdr[i] = False
            self.ep_start_tier[i] = 0
            self.ep_returns[i] = 0.0
            self.ep_lengths[i] = 0
            self.ep_max_dungeon[i] = 0
        return _stack_obs(obs_list)

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]:
        obs_list: list[dict[str, np.ndarray]] = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        final_infos: list[dict[str, Any] | None] = [None] * self.num_envs
        final_mask = np.zeros(self.num_envs, dtype=bool)

        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(int(actions[i]))
            rewards[i] = float(reward)
            terminateds[i] = bool(terminated)
            truncateds[i] = bool(truncated)

            self.ep_returns[i] += float(reward)
            self.ep_lengths[i] += 1
            dungeon_idx = int(info.get("dungeon_idx", 0))
            if dungeon_idx > self.ep_max_dungeon[i]:
                self.ep_max_dungeon[i] = dungeon_idx

            done = bool(terminated or truncated)

            # Save post-clear MintBoxReward FDR snapshot, allowing upward chaining across tiers.
            if (
                not done
                and info.get("cleared_dungeon", False)
                and 1 <= dungeon_idx <= 8
                and dungeon_idx > int(self.ep_start_tier[i])
            ):
                self.fdr_pool.add_snapshot(dungeon_idx, env.clone_sim())

            # Capture D5-D8 Boss-Encounter FDR snapshots and boss clear outcomes on non-boss-FDR trajectories.
            if not done and not self.is_boss_fdr[i]:
                if info.get("boss_encounter_id"):
                    self.fdr_pool.add_boss_snapshot(info["boss_encounter_id"], env.clone_sim())
                if info.get("boss_cleared_id"):
                    self.fdr_pool.record_boss_outcome(info["boss_cleared_id"], survived=True)

            if done:
                victory = bool(info.get("victory", False))
                defeat = bool(info.get("defeat", False))
                if not self.is_fdr[i]:
                    died_tier = dungeon_idx if (defeat or not victory) else None
                    self.fdr_pool.record_full_run_outcome(died_tier)
                if not self.is_boss_fdr[i] and info.get("boss_died_id"):
                    self.fdr_pool.record_boss_outcome(info["boss_died_id"], survived=False)

                final_infos[i] = {
                    "episode_return": float(self.ep_returns[i]),
                    "episode_length": int(self.ep_lengths[i]),
                    "dungeons_completed": int(info.get("dungeons_completed", 0)),
                    "max_dungeon": int(self.ep_max_dungeon[i]),
                    "monsters_killed": int(info.get("monsters_killed", 0)),
                    "victory": victory,
                    "defeat": defeat,
                    "truncated": bool(truncated),
                    "dungeon_idx": dungeon_idx,
                    "is_fdr": bool(self.is_fdr[i]),
                    "is_boss_fdr": bool(self.is_boss_fdr[i]),
                    "start_tier": int(self.ep_start_tier[i]),
                }
                final_mask[i] = True

                # Auto-reset either from FDR pool or cleanly from Dungeon 0.
                use_fdr = (
                    self.fdr_prob > 0.0
                    and not self.fdr_pool.is_empty()
                    and float(self.rng.random()) < self.fdr_prob
                )
                next_seed = int(self.rng.integers(0, 2**31 - 1))
                if use_fdr:
                    snap, is_boss = self.fdr_pool.sample_snapshot_with_kind(self.rng)
                    obs = env.reset(seed=next_seed, snapshot=snap)
                    self.is_fdr[i] = True
                    self.is_boss_fdr[i] = bool(is_boss)
                    self.ep_start_tier[i] = (
                        int(env.sim.meta.current_dungeon_index)
                        if env.sim.meta is not None
                        else 0
                    )
                else:
                    obs = env.reset(seed=next_seed)
                    self.is_fdr[i] = False
                    self.is_boss_fdr[i] = False
                    self.ep_start_tier[i] = 0

                self.ep_returns[i] = 0.0
                self.ep_lengths[i] = 0
                self.ep_max_dungeon[i] = self.ep_start_tier[i]

            obs_list.append(obs)

        infos = {
            "final_info": final_infos,
            "_final_info": final_mask,
        }
        return _stack_obs(obs_list), rewards, terminateds, truncateds, infos

    def get_fdr_stats(self) -> dict[str, dict[Any, float | int]]:
        return self.fdr_pool.stats()

    def export_fdr_pool(self) -> dict[str, Any]:
        return self.fdr_pool.export_state()

    def import_fdr_pool(self, data: dict[str, Any]) -> None:
        self.fdr_pool.import_state(data, self.envs[0].catalog)

    def close(self) -> None:
        for env in self.envs:
            if hasattr(env, "close"):
                env.close()


def _worker_loop(
    conn: Any,
    num_envs: int,
    hero_class: str,
    hero_level: int,
    prestige_level: int,
    max_steps: int,
    fdr_prob: float,
    worker_seed: int,
    gem_clear_reward_coef: float = 0.005,
    kill_reward: float = 0.08,
    progressive_tier_reward: bool = True,
    unified_hub: bool = True,
    hp_shaping_coef: float = 0.25,
    unified_board: bool = True,
    boss_dmg_shaping_coef: float = 0.40,
    boss_fdr_ratio: float = 0.30,
) -> None:
    """Subprocess worker loop owning a _LocalEnvGroup and its local FDR pool."""
    group: _LocalEnvGroup | None = None
    try:
        import os
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass
        group = _LocalEnvGroup(
            num_envs=num_envs,
            hero_class=hero_class,
            hero_level=hero_level,
            prestige_level=prestige_level,
            max_steps=max_steps,
            fdr_prob=fdr_prob,
            base_seed=worker_seed,
            gem_clear_reward_coef=gem_clear_reward_coef,
            kill_reward=kill_reward,
            progressive_tier_reward=progressive_tier_reward,
            unified_hub=unified_hub,
            hp_shaping_coef=hp_shaping_coef,
            unified_board=unified_board,
            boss_dmg_shaping_coef=boss_dmg_shaping_coef,
            boss_fdr_ratio=boss_fdr_ratio,
        )
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(("ok", group.reset()))
            elif cmd == "step":
                conn.send(("ok", group.step(payload)))
            elif cmd == "set_fdr_prob":
                group.set_fdr_prob(float(payload))
                conn.send(("ok", True))
            elif cmd == "get_fdr_stats":
                conn.send(("ok", group.get_fdr_stats()))
            elif cmd == "export_fdr_pool":
                conn.send(("ok", group.export_fdr_pool()))
            elif cmd == "import_fdr_pool":
                group.import_fdr_pool(payload)
                conn.send(("ok", True))
            elif cmd == "close":
                group.close()
                conn.send(("ok", True))
                break
            else:
                raise ValueError(f"Unknown worker command: {cmd!r}")
    except EOFError:
        pass
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        if group is not None:
            group.close()
        conn.close()


class SyncKrumitVecEnv:
    """Single-process synchronous vectorized KrumitRLEnv for debugging / --num-workers 0."""

    def __init__(
        self,
        num_envs: int = 4,
        hero_class: str = "warrior",
        hero_level: int = 5,
        prestige_level: int = 9,
        max_steps: int = 2000,
        fdr_prob: float = 0.4,
        base_seed: int = 0,
        gem_clear_reward_coef: float = 0.005,
        kill_reward: float = 0.08,
        progressive_tier_reward: bool = True,
        unified_hub: bool = True,
        hp_shaping_coef: float = 0.25,
        unified_board: bool = True,
        boss_dmg_shaping_coef: float = 0.40,
        boss_fdr_ratio: float = 0.30,
    ) -> None:
        self.num_envs = num_envs
        self._group = _LocalEnvGroup(
            num_envs=num_envs,
            hero_class=hero_class,
            hero_level=hero_level,
            prestige_level=prestige_level,
            max_steps=max_steps,
            fdr_prob=fdr_prob,
            base_seed=base_seed,
            gem_clear_reward_coef=gem_clear_reward_coef,
            kill_reward=kill_reward,
            progressive_tier_reward=progressive_tier_reward,
            unified_hub=unified_hub,
            hp_shaping_coef=hp_shaping_coef,
            unified_board=unified_board,
            boss_dmg_shaping_coef=boss_dmg_shaping_coef,
            boss_fdr_ratio=boss_fdr_ratio,
        )

    def reset(self) -> dict[str, np.ndarray]:
        return self._group.reset()

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]:
        return self._group.step(actions)

    def set_fdr_prob(self, prob: float) -> None:
        self._group.set_fdr_prob(prob)

    def get_fdr_stats(self) -> dict[str, dict[Any, float | int]]:
        return self._group.get_fdr_stats()

    def export_fdr_pool(self) -> dict[str, Any]:
        return self._group.export_fdr_pool()

    def import_fdr_pool(self, data: dict[str, Any]) -> None:
        self._group.import_fdr_pool(data)

    def close(self) -> None:
        self._group.close()


class SubprocKrumitVecEnv:
    """Multiprocessing vectorized KrumitRLEnv using spawn context and local worker FDR pools."""

    def __init__(
        self,
        num_workers: int = 6,
        envs_per_worker: int = 4,
        hero_class: str = "warrior",
        hero_level: int = 5,
        prestige_level: int = 9,
        max_steps: int = 2000,
        fdr_prob: float = 0.4,
        base_seed: int = 0,
        num_envs: int | None = None,
        gem_clear_reward_coef: float = 0.005,
        kill_reward: float = 0.08,
        progressive_tier_reward: bool = True,
        unified_hub: bool = True,
        hp_shaping_coef: float = 0.25,
        unified_board: bool = True,
        boss_dmg_shaping_coef: float = 0.40,
        boss_fdr_ratio: float = 0.30,
    ) -> None:
        if num_envs is not None:
            if num_envs <= 0:
                raise ValueError(f"num_envs must be positive, got {num_envs}")
            num_workers = min(num_workers, num_envs)
            base_count, remainder = divmod(num_envs, num_workers)
            worker_env_counts = [
                base_count + (1 if w < remainder else 0) for w in range(num_workers)
            ]
        else:
            if num_workers <= 0 or envs_per_worker <= 0:
                raise ValueError(
                    f"num_workers and envs_per_worker must be positive, got {num_workers}, {envs_per_worker}"
                )
            worker_env_counts = [envs_per_worker] * num_workers

        self.num_workers = len(worker_env_counts)
        self.worker_env_counts = worker_env_counts
        self.num_envs = sum(worker_env_counts)
        self._closed = False
        self._waiting = False

        # Compute slice offsets for splitting actions across workers.
        self._slices: list[slice] = []
        offset = 0
        for count in worker_env_counts:
            self._slices.append(slice(offset, offset + count))
            offset += count

        ctx = mp.get_context("spawn")
        self._parent_conns = []
        self._procs = []
        for w, count in enumerate(worker_env_counts):
            parent_conn, child_conn = ctx.Pipe()
            worker_seed = base_seed + w * 100_003
            proc = ctx.Process(
                target=_worker_loop,
                args=(
                    child_conn,
                    count,
                    hero_class,
                    hero_level,
                    prestige_level,
                    max_steps,
                    fdr_prob,
                    worker_seed,
                    gem_clear_reward_coef,
                    kill_reward,
                    progressive_tier_reward,
                    unified_hub,
                    hp_shaping_coef,
                    unified_board,
                    boss_dmg_shaping_coef,
                    boss_fdr_ratio,
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            self._parent_conns.append(parent_conn)
            self._procs.append(proc)

    def _recv_all(self) -> list[Any]:
        results = []
        for conn in self._parent_conns:
            status, payload = conn.recv()
            if status == "error":
                self.close()
                raise RuntimeError(f"Worker process failed:\n{payload}")
            results.append(payload)
        return results

    def reset(self) -> dict[str, np.ndarray]:
        for conn in self._parent_conns:
            conn.send(("reset", None))
        obs_batches = self._recv_all()
        return _concat_obs(obs_batches)

    def step_async(self, actions: np.ndarray | list[int]) -> None:
        actions_arr = np.asarray(actions, dtype=np.int64)
        if actions_arr.shape[0] != self.num_envs:
            raise ValueError(
                f"Expected {self.num_envs} actions, got {actions_arr.shape[0]}"
            )
        for conn, sl in zip(self._parent_conns, self._slices):
            conn.send(("step", actions_arr[sl]))
        self._waiting = True

    def step_wait(
        self,
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]:
        results = self._recv_all()
        self._waiting = False

        obs_batches, rew_list, term_list, trunc_list, info_list = zip(*results)
        obs = _concat_obs(list(obs_batches))
        rewards = np.concatenate(rew_list, axis=0)
        terminateds = np.concatenate(term_list, axis=0)
        truncateds = np.concatenate(trunc_list, axis=0)

        merged_final_info: list[dict[str, Any] | None] = []
        merged_final_mask: list[np.ndarray] = []
        for info in info_list:
            merged_final_info.extend(info["final_info"])
            merged_final_mask.append(info["_final_info"])

        infos = {
            "final_info": merged_final_info,
            "_final_info": np.concatenate(merged_final_mask, axis=0),
        }
        return obs, rewards, terminateds, truncateds, infos

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        np.ndarray,
        dict[str, Any],
    ]:
        self.step_async(actions)
        return self.step_wait()

    def set_fdr_prob(self, prob: float) -> None:
        for conn in self._parent_conns:
            conn.send(("set_fdr_prob", float(prob)))
        self._recv_all()

    def get_fdr_stats(self) -> dict[str, dict[Any, float | int]]:
        """Aggregate pool sizes and failure weights across all workers."""
        for conn in self._parent_conns:
            conn.send(("get_fdr_stats", None))
        worker_stats = self._recv_all()
        pool_sizes: dict[int, float] = {t: 0 for t in range(1, 9)}
        failure_counts: dict[int, float] = {t: 0.0 for t in range(1, 9)}
        boss_pool_sizes: dict[str, int] = {}
        boss_failure_counts: dict[str, float] = {}
        for ws in worker_stats:
            for t, sz in ws["pool_sizes"].items():
                pool_sizes[t] += int(sz)
            for t, fc in ws["failure_counts"].items():
                failure_counts[t] += float(fc)
            for bid, sz in (ws.get("boss_pool_sizes") or {}).items():
                boss_pool_sizes[bid] = boss_pool_sizes.get(bid, 0) + int(sz)
            for bid, fc in (ws.get("boss_failure_counts") or {}).items():
                boss_failure_counts[bid] = boss_failure_counts.get(bid, 0.0) + float(fc)
        return {
            "pool_sizes": pool_sizes,
            "failure_counts": {t: round(v, 2) for t, v in failure_counts.items()},
            "boss_pool_sizes": boss_pool_sizes,
            "boss_failure_counts": {bid: round(v, 2) for bid, v in boss_failure_counts.items()},
        }

    def export_fdr_pool(self, max_per_tier: int = 128, max_per_boss: int = 64) -> dict[str, Any]:
        """Merge exported FDR snapshots across workers and sum failure_counts."""
        for conn in self._parent_conns:
            conn.send(("export_fdr_pool", None))
        worker_pools = self._recv_all()
        merged_pools: dict[int, list[dict[str, Any]]] = {t: [] for t in range(1, 9)}
        merged_fc: dict[int, float] = {t: 0.0 for t in range(1, 9)}
        # Interleave round-robin across workers so diverse snapshots are kept up to max_per_tier.
        for t in range(1, 9):
            lists = [wp["pools"].get(t, []) for wp in worker_pools]
            idx = 0
            while len(merged_pools[t]) < max_per_tier:
                added = False
                for lst in lists:
                    if idx < len(lst):
                        merged_pools[t].append(lst[idx])
                        added = True
                        if len(merged_pools[t]) >= max_per_tier:
                            break
                if not added:
                    break
                idx += 1
            merged_fc[t] = sum(float(wp["failure_counts"].get(t, 0.0)) for wp in worker_pools)

        all_boss_ids: set[str] = set()
        for wp in worker_pools:
            all_boss_ids.update((wp.get("boss_pools") or {}).keys())
            all_boss_ids.update((wp.get("boss_failure_counts") or {}).keys())
        merged_boss_pools: dict[str, list[dict[str, Any]]] = {}
        merged_boss_fc: dict[str, float] = {}
        for bid in sorted(all_boss_ids):
            blists = [(wp.get("boss_pools") or {}).get(bid, []) for wp in worker_pools]
            dst_b: list[dict[str, Any]] = []
            idx_b = 0
            while len(dst_b) < max_per_boss:
                added = False
                for lst in blists:
                    if idx_b < len(lst):
                        dst_b.append(lst[idx_b])
                        added = True
                        if len(dst_b) >= max_per_boss:
                            break
                if not added:
                    break
                idx_b += 1
            merged_boss_pools[bid] = dst_b
            merged_boss_fc[bid] = sum(
                float((wp.get("boss_failure_counts") or {}).get(bid, 0.0)) for wp in worker_pools
            )
        return {
            "pools": merged_pools,
            "failure_counts": merged_fc,
            "boss_pools": merged_boss_pools,
            "boss_failure_counts": merged_boss_fc,
        }

    def import_fdr_pool(self, data: dict[str, Any]) -> None:
        """Broadcast persisted FDR pool snapshots to every worker."""
        for conn in self._parent_conns:
            conn.send(("import_fdr_pool", data))
        self._recv_all()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._waiting:
            for conn in self._parent_conns:
                try:
                    if conn.poll(0.1):
                        conn.recv()
                except Exception:
                    pass
            self._waiting = False

        for conn in self._parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for conn in self._parent_conns:
            try:
                if conn.poll(1.0):
                    conn.recv()
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)

    def __del__(self) -> None:
        self.close()
