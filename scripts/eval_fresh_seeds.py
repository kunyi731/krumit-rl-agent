"""Parallel unseen-seed evaluation for trained Bruno RL checkpoints.

Usage:
  python -m scripts.eval_fresh_seeds --ckpt models/bruno_l5_p9_v10.pt --prestige 9 --seeds 200
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import torch


def _eval_chunk(args):
    ckpt_path, seeds, deterministic, prestige, hero, hero_level = args
    torch.set_num_threads(1)
    from rl.ismcts import load_model
    from rl.train_ppo import _run_eval_mode

    model, ckpt_meta = load_model(ckpt_path)
    eff_hero = hero or (ckpt_meta.get("args") or {}).get("hero", "warrior")
    device = torch.device("cpu")
    model.to(device)
    model.eval()
    return _run_eval_mode(
        model=model,
        device=device,
        seeds=seeds,
        deterministic=deterministic,
        hero_class=eff_hero,
        hero_level=hero_level,
        prestige_level=prestige,
        max_steps=2000,
        batch_size=len(seeds),
    )


def _merge(parts):
    n = sum(sum(p["dungeon_reach_histogram"].values()) for p in parts)
    hist = {f"D{i}": 0 for i in range(9)}
    hist["WIN"] = 0
    for p in parts:
        for k, v in p["dungeon_reach_histogram"].items():
            hist[k] += v
    weights = [sum(p["dungeon_reach_histogram"].values()) for p in parts]
    wsum = max(1, sum(weights))
    return {
        "n": n,
        "wins": hist["WIN"],
        "win_rate": sum(p["win_rate"] * w for p, w in zip(parts, weights)) / wsum,
        "mean_dungeons_cleared": sum(p["mean_dungeons_cleared"] * w for p, w in zip(parts, weights)) / wsum,
        "mean_kills": sum(p["mean_monsters_killed"] * w for p, w in zip(parts, weights)) / wsum,
        "truncated": sum(p["truncated"] for p in parts),
        "hist": hist,
    }


def eval_parallel(
    ckpt: str,
    seed_start: int,
    n_seeds: int,
    deterministic: bool,
    prestige: int,
    workers: int,
    hero: str | None = None,
    hero_level: int = 5,
):
    seeds = list(range(seed_start, seed_start + n_seeds))
    chunks = [seeds[i::workers] for i in range(workers) if seeds[i::workers]]
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(len(chunks)) as pool:
        parts = pool.map(
            _eval_chunk,
            [(ckpt, c, deterministic, prestige, hero, hero_level) for c in chunks],
        )
    res = _merge(parts)
    res["elapsed_s"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Parallel unseen-seed evaluation for Krumit RL checkpoints.")
    ap.add_argument("--ckpt", default="models/bruno_l5_p9_v10.pt")
    ap.add_argument("--hero", default=None, choices=["warrior", "mage"], help="Hero class (auto-detected from ckpt if omitted)")
    ap.add_argument("--hero-level", type=int, default=5)
    ap.add_argument("--prestige", type=int, default=9)
    ap.add_argument("--seed-start", type=int, default=70000)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stoch", action="store_true", help="Also run stochastic evaluation")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args()

    g = eval_parallel(args.ckpt, args.seed_start, args.seeds, True, args.prestige, args.workers, args.hero, args.hero_level)
    print(
        f"P{args.prestige} GREEDY ({args.seeds} seeds {args.seed_start}..{args.seed_start + args.seeds - 1}): "
        f"win={g['win_rate']*100:.1f}% ({g['wins']}/{g['n']}) "
        f"dung={g['mean_dungeons_cleared']:.3f} kills={g['mean_kills']:.1f} "
        f"hist={g['hist']} ({g['elapsed_s']}s)"
    )
    out_obj = {"ckpt": args.ckpt, "hero": args.hero, "prestige": args.prestige, "greedy": g}
    if args.stoch:
        s = eval_parallel(args.ckpt, args.seed_start, args.seeds, False, args.prestige, args.workers, args.hero, args.hero_level)
        print(
            f"P{args.prestige} STOCH  ({args.seeds} seeds): "
            f"win={s['win_rate']*100:.1f}% ({s['wins']}/{s['n']}) "
            f"dung={s['mean_dungeons_cleared']:.3f} kills={s['mean_kills']:.1f} ({s['elapsed_s']}s)"
        )
        out_obj["stochastic"] = s

    if args.out:
        Path(args.out).write_text(json.dumps(out_obj, indent=2))
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
