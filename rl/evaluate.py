"""Held-out evaluation: greedy PPO vs PPO+ISMCTS on Bruno L5 / Prestige 9.

Usage:
  .venv/bin/python -m rl.evaluate --ckpt checkpoints/bruno_l5_p9/best.pt \
      --greedy-seeds 100 --search-seeds 30 --sims 64 --workers 4
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

SEED0 = 50000


def _run_one(args):
    ckpt, seed, sims, max_steps, hero, hero_level, prestige = args
    import torch
    torch.set_num_threads(1)
    from rl.env import KrumitRLEnv
    from rl.ismcts import ISMCTSPlayer, load_model

    model, ckpt_meta = load_model(ckpt)
    eff_hero = hero or (ckpt_meta.get("args") or {}).get("hero", "warrior")
    player = ISMCTSPlayer(model, num_sims=sims, seed=seed)
    env = KrumitRLEnv(hero_class=eff_hero, hero_level=hero_level, prestige_level=prestige, max_steps=max_steps)
    obs = env.reset(seed=seed)
    info = env._build_info()
    steps = 0
    while True:
        a = player.act(env, obs) if sims > 0 else player.greedy(obs)
        obs, r, term, trunc, info = env.step(a)
        steps += 1
        if term or trunc:
            break
    return {
        "seed": seed,
        "victory": bool(info["victory"]),
        "dungeons_completed": int(info["dungeons_completed"]),
        "max_dungeon": int(info["dungeon_idx"]),
        "kills": int(info["monsters_killed"]),
        "steps": steps,
        "truncated": bool(trunc),
    }


def _summarize(rows):
    n = len(rows)
    hist = {f"D{i}": 0 for i in range(9)}
    hist["WIN"] = 0
    for r in rows:
        if r["victory"]:
            hist["WIN"] += 1
        else:
            hist[f"D{min(8, r['max_dungeon'])}"] += 1
    return {
        "n": n,
        "win_rate": sum(r["victory"] for r in rows) / max(1, n),
        "mean_dungeons_cleared": float(np.mean([r["dungeons_completed"] for r in rows])) if n else 0.0,
        "mean_kills": float(np.mean([r["kills"] for r in rows])) if n else 0.0,
        "mean_steps": float(np.mean([r["steps"] for r in rows])) if n else 0.0,
        "truncated": sum(r["truncated"] for r in rows),
        "hist": hist,
    }


def run_pool(ckpt, seeds, sims, workers, max_steps, hero=None, hero_level=5, prestige=9):
    jobs = [(ckpt, s, sims, max_steps, hero, hero_level, prestige) for s in seeds]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        return list(pool.imap(_run_one, jobs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/bruno_l5_p9/best.pt")
    ap.add_argument("--hero", default=None, choices=["warrior", "mage"], help="Override hero class (auto-detected from ckpt if omitted)")
    ap.add_argument("--hero-level", type=int, default=5)
    ap.add_argument("--prestige", type=int, default=9)
    ap.add_argument("--greedy-seeds", type=int, default=100)
    ap.add_argument("--search-seeds", type=int, default=30)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out or Path(a.ckpt).parent / "eval_results.json")
    res = {"ckpt": a.ckpt, "sims": a.sims, "hero": a.hero, "prestige": a.prestige}
    t0 = time.time()
    g = run_pool(a.ckpt, range(SEED0, SEED0 + a.greedy_seeds), 0, a.workers, a.max_steps, a.hero, a.hero_level, a.prestige)
    res["greedy"] = _summarize(g)
    res["greedy_rows"] = g
    print("GREEDY", json.dumps(res["greedy"]), f"({time.time()-t0:.0f}s)")
    if a.search_seeds > 0:
        t1 = time.time()
        s = run_pool(a.ckpt, range(SEED0, SEED0 + a.search_seeds), a.sims, a.workers, a.max_steps, a.hero, a.hero_level, a.prestige)
        res["search"] = _summarize(s)
        res["search_rows"] = s
        gsub = _summarize([r for r in g if r["seed"] < SEED0 + a.search_seeds])
        res["greedy_same_seeds"] = gsub
        print("SEARCH", json.dumps(res["search"]), f"({time.time()-t1:.0f}s)")
        print("GREEDY(same seeds)", json.dumps(gsub))
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
