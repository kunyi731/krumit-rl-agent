"""Cross-architecture policy & value distillation from legacy v7/v8 (96-action) to v9 (105-action)."""

from __future__ import annotations

import argparse
import copy
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rl.env import KrumitRLEnv, NUM_ACTIONS
from rl.ismcts import load_model
from rl.model import KrumitEntityNet, hl_gauss_targets
from rl.train_ppo import (
    compute_scheduled_lr,
    evaluate_policy,
    obs_to_tensors,
    resolve_device,
    save_checkpoint,
)
from rl.vec_env import FailureDrivenRestartPool
from rl.vocab import Vocab
from sim.engine import KrumitSimulator
from sim.models import Catalog


def project_v8_policy_to_v9(
    teacher_model: torch.nn.Module,
    env_v9: KrumitRLEnv,
    obs_v9: dict[str, np.ndarray],
    teacher_device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, float]:
    """Project a legacy 96-action policy onto the compressed 105-action v9 observation mask."""
    raw_state = env_v9.sim.get_state()
    orig_ub = env_v9.unified_board
    try:
        env_v9.unified_board = False
        obs_t = env_v9.encode_obs(state=raw_state)
    finally:
        env_v9.unified_board = orig_ub

    n_t = int(getattr(teacher_model, "num_actions", 96))
    mask_t = obs_t["action_mask"][:n_t]
    t_tensors = {
        k: torch.from_numpy(np.asarray(v)).unsqueeze(0).to(teacher_device)
        for k, v in obs_t.items()
    }
    with torch.no_grad():
        t_logits, t_val = teacher_model(t_tensors)
        t_masked = t_logits[0].masked_fill(
            ~torch.from_numpy(mask_t).to(teacher_device), -1e9
        )
        t_probs = torch.softmax(t_masked, dim=-1).cpu().numpy()

    mask_v9 = obs_v9["action_mask"]
    p_v9 = np.zeros(NUM_ACTIONS, dtype=np.float64)
    phase = env_v9.sim.phase
    d = env_v9.sim.dungeon

    if phase == "ActiveDungeonBoard" and d is not None:
        sub_env: KrumitRLEnv | None = None
        for s in range(9):
            bt = d.board.tiles[s]
            if bt is None:
                continue
            pt_s = float(t_probs[s]) if s < n_t else 0.0
            if bt.is_monster:
                p_v9[s] = pt_s
            else:
                can_acq = bool(mask_v9[s])
                can_disc = bool(mask_v9[96 + s])
                if pt_s > 1e-5 and (can_acq or can_disc):
                    if can_acq and can_disc:
                        if sub_env is None:
                            sub_env = copy.copy(env_v9)
                            sub_env.unified_board = False
                            sub_env._dead_select_slots = set()
                            sub_env._cancelled_battle_slots = set()
                            sub_env._cancelled_replace_slots = set()
                            sub_env._recent_toggle_states = set()
                        sub_env.sim = env_v9.sim.clone()
                        sub_env.sim.step({"type": "select_board", "slot": s})
                        if sub_env.sim.phase == "BoardTileAcquireOrDiscard":
                            obs_sub = sub_env.encode_obs()
                            m_sub = obs_sub["action_mask"][:n_t]
                            sub_t = {
                                k: torch.from_numpy(np.asarray(v)).unsqueeze(0).to(teacher_device)
                                for k, v in obs_sub.items()
                            }
                            with torch.no_grad():
                                sub_l, _ = teacher_model(sub_t)
                                sub_p = torch.softmax(
                                    sub_l[0].masked_fill(
                                        ~torch.from_numpy(m_sub).to(teacher_device), -1e9
                                    ),
                                    dim=-1,
                                ).cpu().numpy()
                            pa = float(sub_p[9]) if m_sub[9] else 0.0
                            pd = float(sub_p[10]) if m_sub[10] else 0.0
                            tot = pa + pd
                            if tot > 1e-8:
                                p_v9[s] = pt_s * (pa / tot)
                                p_v9[96 + s] = pt_s * (pd / tot)
                            else:
                                p_v9[s] = 0.5 * pt_s
                                p_v9[96 + s] = 0.5 * pt_s
                        else:
                            p_v9[s] = pt_s
                    elif can_acq:
                        p_v9[s] = pt_s
                    else:
                        p_v9[96 + s] = pt_s

        for j in range(4):
            pt_j = float(t_probs[17 + j]) if (17 + j) < n_t else 0.0
            if mask_v9[21 + j]:
                p_v9[21 + j] = pt_j
            elif mask_v9[17 + j]:
                p_v9[17 + j] = pt_j
    elif phase == "ActiveBattle" and d is not None:
        p_v9[:n_t] = t_probs[:n_t]
        for j in range(4):
            if mask_v9[21 + j] and not mask_v9[17 + j]:
                p_v9[21 + j] += float(t_probs[17 + j]) if (17 + j) < n_t else 0.0
                p_v9[17 + j] = 0.0
    else:
        p_v9[:n_t] = t_probs[:n_t]

    p_v9 = np.where(mask_v9, p_v9, 0.0)
    total = float(p_v9.sum())
    if total > 1e-8:
        p_v9 /= total
    else:
        legal_idx = np.flatnonzero(mask_v9)
        if len(legal_idx) > 0:
            p_v9[legal_idx] = 1.0 / float(len(legal_idx))

    return p_v9.astype(np.float32), float(t_val.item())


def _distill_worker_fn(task: dict[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)

    teacher, _ = load_model(task["teacher_path"], device="cpu")
    catalog = Catalog.load()
    vocab = Vocab()
    env = KrumitRLEnv(
        hero_level=5,
        prestige_level=9,
        max_steps=2000,
        catalog=catalog,
        vocab=vocab,
        unified_hub=True,
        unified_board=True,
        boss_dmg_shaping_coef=float(task["boss_dmg_shaping_coef"]),
    )

    fdr_pool: FailureDrivenRestartPool | None = None
    if task["fdr_pool_data"] is not None:
        fdr_pool = FailureDrivenRestartPool()
        fdr_pool.import_state(task["fdr_pool_data"], catalog)

    rng = np.random.default_rng(int(task["seed"]))
    gamma = float(task["gamma"])
    fdr_prob = float(task["fdr_prob"])

    obs_all: list[dict[str, np.ndarray]] = []
    pi_all: list[np.ndarray] = []
    ret_all: list[float] = []
    clears: list[int] = []
    victories = 0

    for ep_idx in range(int(task["num_episodes"])):
        ep_seed = int(task["seed"]) + ep_idx * 4999
        use_fdr = fdr_pool is not None and (not fdr_pool.is_empty()) and (float(rng.random()) < fdr_prob)
        if use_fdr and fdr_pool is not None:
            snap = fdr_pool.sample_snapshot(rng)
            obs = env.reset(seed=ep_seed, snapshot=snap)
        else:
            obs = env.reset(seed=ep_seed)

        # Alternate greedy and low-temperature sampling for trajectory coverage
        sample_temp = 0.0 if (ep_idx % 2 == 0) else 0.5
        ep_obs: list[dict[str, np.ndarray]] = []
        ep_pi: list[np.ndarray] = []
        ep_rew: list[float] = []

        done = False
        info: dict[str, Any] = {}
        while not done:
            p_v9, _ = project_v8_policy_to_v9(teacher, env, obs, torch.device("cpu"))
            ep_obs.append(obs)
            ep_pi.append(p_v9)
            if sample_temp <= 0.0:
                legal = obs["action_mask"]
                act = int(np.argmax(np.where(legal, p_v9, -1.0)))
            else:
                scaled = np.power(np.maximum(p_v9, 0.0), 1.0 / sample_temp)
                scaled = np.where(obs["action_mask"], scaled, 0.0)
                s = float(scaled.sum())
                if s > 1e-8:
                    scaled /= s
                    act = int(rng.choice(NUM_ACTIONS, p=scaled))
                else:
                    act = int(rng.choice(np.flatnonzero(obs["action_mask"])))

            obs, r, term, trunc, info = env.step(act)
            ep_rew.append(float(r))
            done = bool(term or trunc)

        if not use_fdr:
            clears.append(int(info.get("dungeons_completed", 0)))
            if info.get("victory", False):
                victories += 1

        g = 0.0
        mc = np.zeros(len(ep_rew), dtype=np.float32)
        for t in range(len(ep_rew) - 1, -1, -1):
            g = float(ep_rew[t]) + gamma * g
            mc[t] = g
        obs_all.extend(ep_obs)
        pi_all.extend(ep_pi)
        ret_all.extend(mc.tolist())

    if not obs_all:
        return {"obs": {}, "pi": np.zeros((0, NUM_ACTIONS), dtype=np.float32), "ret": np.zeros(0, dtype=np.float32), "clears": clears, "victories": victories}

    stacked_obs = {k: np.stack([o[k] for o in obs_all], axis=0) for k in obs_all[0].keys()}
    return {
        "obs": stacked_obs,
        "pi": np.asarray(pi_all, dtype=np.float32),
        "ret": np.asarray(ret_all, dtype=np.float32),
        "clears": clears,
        "victories": victories,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Distill legacy v7/v8 policy/returns into v9 student.")
    ap.add_argument("--teacher", type=str, required=True)
    ap.add_argument("--fdr-pool", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--num-episodes", type=int, default=400)
    ap.add_argument("--fdr-prob", type=float, default=0.45)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--boss-dmg-shaping-coef", type=float, default=0.40)
    ap.add_argument("--num-value-bins", type=int, default=95)
    ap.add_argument("--v-min", type=float, default=-2.0)
    ap.add_argument("--v-max", type=float, default=45.0)
    ap.add_argument("--eval-seeds", type=int, default=50)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)

    fdr_data: dict[str, Any] | None = None
    if args.fdr_pool:
        with Path(args.fdr_pool).open("rb") as f:
            fdr_data = pickle.load(f)

    t0 = time.perf_counter()
    n_w = min(max(1, int(args.num_workers)), max(1, int(args.num_episodes)))
    base_eps, rem = divmod(args.num_episodes, n_w)
    counts = [base_eps + (1 if w < rem else 0) for w in range(n_w)]
    tasks = [
        {
            "teacher_path": args.teacher,
            "fdr_pool_data": fdr_data,
            "num_episodes": cnt,
            "fdr_prob": args.fdr_prob,
            "gamma": args.gamma,
            "boss_dmg_shaping_coef": args.boss_dmg_shaping_coef,
            "seed": args.seed + w * 100_003,
        }
        for w, cnt in enumerate(counts)
        if cnt > 0
    ]

    if len(tasks) <= 1:
        worker_outs = [_distill_worker_fn(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(tasks)) as pool:
            worker_outs = pool.map(_distill_worker_fn, tasks)

    valid_outs = [w for w in worker_outs if len(w["ret"]) > 0]
    keys = valid_outs[0]["obs"].keys()
    all_obs = {k: np.concatenate([w["obs"][k] for w in valid_outs], axis=0) for k in keys}
    all_pi = np.concatenate([w["pi"] for w in valid_outs], axis=0)
    all_ret = np.concatenate([w["ret"] for w in valid_outs], axis=0)
    all_clears = [c for w in valid_outs for c in w["clears"]]
    tot_vic = sum(int(w["victories"]) for w in valid_outs)
    n_samples = len(all_ret)
    collect_sec = time.perf_counter() - t0
    print(
        f"[Collect] eps={args.num_episodes} transitions={n_samples} "
        f"teacher_full_dung={np.mean(all_clears) if all_clears else 0.0:.2f} "
        f"wins={tot_vic}/{len(all_clears)} in {collect_sec:.1f}s",
        flush=True,
    )

    vocab = Vocab()
    student = KrumitEntityNet(
        tile_vocab_size=vocab.TILE_VOCAB_SIZE,
        perk_vocab_size=vocab.PERK_VOCAB_SIZE,
        dungeon_vocab_size=vocab.DUNGEON_VOCAB_SIZE,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        num_actions=NUM_ACTIONS,
        global_feat_dim=96,
        board_feat_dim=58,
        belt_feat_dim=24,
        use_next_tile=True,
        next_tile_feat_dim=18,
        num_value_bins=args.num_value_bins,
        v_min=args.v_min,
        v_max=args.v_max,
        use_value_attn_pool=True,
    ).to(device)

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed + 77)
    student.train()
    mb = min(args.batch_size, n_samples)

    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(n_samples)
        progress = float(epoch - 1) / max(1, args.epochs)
        cur_lr = compute_scheduled_lr(args.lr, progress, "cosine")
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        pi_losses = []
        v_losses = []
        for start in range(0, n_samples, mb):
            idx = perm[start : start + mb]
            obs_b = obs_to_tensors({k: v[idx] for k, v in all_obs.items()}, device)
            pi_b = torch.from_numpy(all_pi[idx]).to(device)
            ret_b = torch.from_numpy(all_ret[idx]).to(device)

            logits, _, v_logits = student.forward_with_vlogits(obs_b)
            mask_b = obs_b["action_mask"][:, :NUM_ACTIONS].bool()
            logp = torch.log_softmax(logits.masked_fill(~mask_b, -1e9), dim=-1)
            safe_logp = torch.where(mask_b, logp, torch.zeros_like(logp))
            pi_loss = -(pi_b * safe_logp).sum(dim=-1).mean()

            with torch.no_grad():
                target_v = hl_gauss_targets(ret_b, args.v_min, args.v_max, student.num_value_bins)
            v_loss = -(target_v * F.log_softmax(v_logits, dim=-1)).sum(dim=-1).mean()
            loss = pi_loss + 0.5 * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn_grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            _ = nn_grad
            optimizer.step()

            pi_losses.append(float(pi_loss.item()))
            v_losses.append(float(v_loss.item()))

        print(
            f"[Epoch {epoch:>2}/{args.epochs}] lr={cur_lr:.2e} "
            f"pi_loss={np.mean(pi_losses):.4f} v_loss={np.mean(v_losses):.4f}",
            flush=True,
        )

    best_score = (-1.0, -1.0, -1.0)
    if args.eval_seeds > 0:
        eval_res = evaluate_policy(
            model=student,
            device=device,
            eval_seeds=args.eval_seeds,
            unified_hub=True,
            unified_board=True,
            boss_dmg_shaping_coef=args.boss_dmg_shaping_coef,
        )
        g = eval_res["greedy"]
        best_score = (
            float(g["win_rate"]),
            float(g["mean_dungeons_cleared"]),
            float(g["mean_monsters_killed"]),
        )
        print(
            f"[Student EVAL] win={g['win_rate']:.3f} dung={g['mean_dungeons_cleared']:.2f} "
            f"kills={g['mean_monsters_killed']:.1f} steps={g['mean_steps']:.1f} "
            f"hist={g['dungeon_reach_histogram']}",
            flush=True,
        )

    save_args = argparse.Namespace(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        num_actions=NUM_ACTIONS,
        global_feat_dim=96,
        board_feat_dim=58,
        belt_feat_dim=24,
        next_tile_feat_dim=18,
        num_value_bins=args.num_value_bins,
        v_min=args.v_min,
        v_max=args.v_max,
        use_value_attn_pool=True,
        unified_board=True,
        boss_dmg_shaping_coef=args.boss_dmg_shaping_coef,
        gamma=args.gamma,
    )
    save_checkpoint(Path(args.out), student, optimizer, 0, 0, best_score, save_args, vocab)
    print(f"[Saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
