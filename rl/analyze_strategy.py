"""Descriptive strategy extraction from a trained Bruno L5 / Prestige 9 policy.

Runs the greedy policy across N held-out sim seeds (60000..60000+N-1) with ZERO
human priors and writes descriptive statistics + markdown artifact.

Usage:
  .venv/bin/python -m rl.analyze_strategy --ckpt checkpoints/bruno_l5_p9_v2/best.pt --seeds 200
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl.env import KrumitRLEnv
from rl.ismcts import ISMCTSPlayer, load_model

DEFAULT_ARTIFACT = Path(
    "/Users/elenayang/.gemini/antigravity/brain/61c2546c-ae7d-49be-b73c-3dde8d09e187/bruno_p9_strategy.md"
)


def _format_rate_table(
    offered: Counter,
    picked: Counter,
    top_n: int = 12,
    min_offers: int = 5,
) -> list[tuple[str, int, int, float]]:
    rows = []
    for k, off in offered.items():
        if off >= min_offers:
            pk = picked[k]
            rows.append((k, pk, off, pk / off))
    rows.sort(key=lambda x: (-x[3], -x[2], x[0]))
    return rows[:top_n]


def analyze(ckpt_path: str, num_seeds: int = 200, seed_start: int = 60000, max_steps: int = 2000) -> dict[str, Any]:
    torch.set_num_threads(2)
    model, ckpt = load_model(ckpt_path, device="cpu")
    player = ISMCTSPlayer(model, num_sims=0, device="cpu")
    env = KrumitRLEnv(hero_level=5, prestige_level=9, max_steps=max_steps)

    treasure_off, treasure_pick = Counter(), Counter()
    perk_off, perk_pick = Counter(), Counter()
    treasure_by_tier: dict[str, tuple[Counter, Counter]] = defaultdict(lambda: (Counter(), Counter()))
    perk_by_tier: dict[str, tuple[Counter, Counter]] = defaultdict(lambda: (Counter(), Counter()))
    treasure_by_did: dict[str, tuple[Counter, Counter]] = defaultdict(lambda: (Counter(), Counter()))
    perk_by_did: dict[str, tuple[Counter, Counter]] = defaultdict(lambda: (Counter(), Counter()))
    shop_off, shop_pick = Counter(), Counter()
    deck_trash_cards = Counter()
    curse_cleared_2hp = Counter()
    perk_card_synergies: dict[str, Counter] = defaultdict(Counter)
    run_perks: list[set[str]] = []
    run_cards: list[set[str]] = []
    meta_counts = Counter()
    board_acq, board_disc = Counter(), Counter()
    deck_sizes_by_d: dict[int, list[int]] = defaultdict(list)
    curses_by_d: dict[int, list[int]] = defaultdict(list)
    belt_item_counts = Counter()
    belt_type_counts = Counter()
    losses_by_d_mon = Counter()
    hist = Counter()

    battles = 0
    flees = 0
    attacks = 0
    victories = 0
    dungeons_cleared_list = []
    kills_list = []
    steps_list = []

    for i in range(num_seeds):
        seed = seed_start + i
        obs = env.reset(seed=seed)
        last_dungeon_seen = 0
        last_monster_fought = None
        seen_d_for_deck = set()
        seen_shop_step = False
        ep_perks: set[str] = set()
        ep_cards: set[str] = set()

        for _ in range(max_steps):
            sim = env.sim
            m = sim.meta
            d = sim.dungeon
            phase = sim.phase
            if m is not None:
                last_dungeon_seen = int(m.current_dungeon_index)
                if d is not None and m.current_dungeon_index not in seen_d_for_deck:
                    seen_d_for_deck.add(m.current_dungeon_index)
                    deck_sizes_by_d[m.current_dungeon_index].append(len(m.hero_deck))
                    curses_by_d[m.current_dungeon_index].append(
                        sum(1 for t in m.hero_deck if t.is_curse)
                    )
                    for t in d.belt.tiles:
                        if t is not None:
                            belt_item_counts[t.id] += 1
                            belt_type_counts[f"{t.tile_type}/{t.item_type}"] += 1

            a = player.greedy(obs)
            act = env.decode_action(a)
            atype = act.get("type")

            # Log offers vs picks
            next_tier_bucket = None
            next_did = None
            if m is not None:
                idx_d = int(m.current_dungeon_index)
                next_tier_bucket = f"D{idx_d}" if idx_d <= 2 else "D3+"
                if 0 <= idx_d < len(m.journey):
                    next_did = m.journey[idx_d].id

            if phase == "MintBoxReward" and m is not None:
                n_sel = min(2, len(m.treasure_items))
                for idx in range(n_sel):
                    tid = m.treasure_items[idx].id
                    treasure_off[tid] += 1
                    if next_tier_bucket is not None:
                        treasure_by_tier[next_tier_bucket][0][tid] += 1
                    if next_did is not None:
                        treasure_by_did[next_did][0][tid] += 1
                if atype == "pick_treasure":
                    idx = act["index"]
                    if idx < len(m.treasure_items):
                        tid = m.treasure_items[idx].id
                        treasure_pick[tid] += 1
                        ep_cards.add(tid)
                        for pk in m.hero.perks:
                            perk_card_synergies[pk.id][tid] += 1
                        if next_tier_bucket is not None:
                            treasure_by_tier[next_tier_bucket][1][tid] += 1
                        if next_did is not None:
                            treasure_by_did[next_did][1][tid] += 1
                elif atype == "skip_treasure":
                    meta_counts["mintbox_skip"] += 1

            elif phase == "PerkSelection" and m is not None:
                n_sel = min(3, len(m.perk_choices))
                for idx in range(n_sel):
                    pid = m.perk_choices[idx].id
                    perk_off[pid] += 1
                    if next_tier_bucket is not None:
                        perk_by_tier[next_tier_bucket][0][pid] += 1
                    if next_did is not None:
                        perk_by_did[next_did][0][pid] += 1
                if atype == "pick_perk":
                    idx = act["index"]
                    if idx < len(m.perk_choices):
                        pid = m.perk_choices[idx].id
                        perk_pick[pid] += 1
                        ep_perks.add(pid)
                        if next_tier_bucket is not None:
                            perk_by_tier[next_tier_bucket][1][pid] += 1
                        if next_did is not None:
                            perk_by_did[next_did][1][pid] += 1
                elif atype == "skip_perk":
                    meta_counts["perk_skip"] += 1

            elif phase == "BetweenDungeonHub" and m is not None:
                if not seen_shop_step:
                    for it in m.shop_items:
                        if it is not None:
                            shop_off[it.id] += 1
                    seen_shop_step = True
                if atype == "open_shop":
                    meta_counts["open_shop"] += 1
                elif atype == "open_deck":
                    meta_counts["open_deck"] += 1
                elif atype == "shop_buy":
                    meta_counts["shop_buy"] += 1
                    idx = act["index"]
                    it = m.shop_items[idx]
                    if it is not None:
                        shop_pick[it.id] += 1
                        ep_cards.add(it.id)
                        for pk in m.hero.perks:
                            perk_card_synergies[pk.id][it.id] += 1
                elif atype == "shop_reroll":
                    meta_counts["shop_reroll"] += 1
                    seen_shop_step = False
                elif atype == "deck_trash":
                    idx = act["index"]
                    if 0 <= idx < len(m.hero_deck):
                        c = m.hero_deck[idx]
                        if c.is_curse:
                            meta_counts["curses_removed"] += 1
                        else:
                            meta_counts["normal_cards_trashed"] += 1
                            deck_trash_cards[c.id] += 1
                elif atype == "continue_journey":
                    meta_counts["continue_journey"] += 1
                    seen_shop_step = False

            elif phase == "DeckView" and m is not None:
                if atype == "deck_trash":
                    idx = act["index"]
                    if 0 <= idx < len(m.hero_deck):
                        c = m.hero_deck[idx]
                        if c.is_curse:
                            meta_counts["curses_removed"] += 1
                        else:
                            meta_counts["normal_cards_trashed"] += 1
                            deck_trash_cards[c.id] += 1

            elif phase == "Shop" and m is not None:
                if not seen_shop_step:
                    for it in m.shop_items:
                        if it is not None:
                            shop_off[it.id] += 1
                    seen_shop_step = True
                if atype == "shop_buy":
                    meta_counts["shop_buy"] += 1
                    idx = act["index"]
                    it = m.shop_items[idx]
                    if it is not None:
                        shop_pick[it.id] += 1
                        ep_cards.add(it.id)
                elif atype == "shop_reroll":
                    meta_counts["shop_reroll"] += 1
                    seen_shop_step = False
                elif atype == "close_shop":
                    seen_shop_step = False
            else:
                seen_shop_step = False

            if phase == "BoardTileAcquireOrDiscard" and d is not None and d.board.selected_slot is not None:
                tile = d.board.tiles[d.board.selected_slot]
                if tile is not None:
                    if tile.is_curse or not tile.is_discardable:
                        if atype == "acquire_tile" and tile.is_curse:
                            curse_cleared_2hp[tile.id] += 1
                    elif atype == "acquire_tile":
                        board_acq[tile.id] += 1
                    elif atype == "discard_tile":
                        board_disc[tile.id] += 1

            if phase == "ActiveBattle" and d is not None and d.battle is not None:
                bm = d.board.tiles[d.battle.monster_slot]
                if bm is not None:
                    last_monster_fought = bm.id
                if atype == "attack":
                    attacks += 1
                    if not d.battle.has_hero_attacked_at_least_once:
                        battles += 1
                elif atype == "flee_battle":
                    flees += 1

            if d is not None:
                for idx_b, bt in enumerate(d.belt.tiles):
                    if bt is not None and atype in ("attack",) and d.belt.is_slot_selected(idx_b):
                        belt_item_counts[f"used:{bt.id}"] += 1

            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                dungeons_cleared_list.append(info["dungeons_completed"])
                kills_list.append(info["monsters_killed"])
                steps_list.append(env.steps)
                run_perks.append(ep_perks)
                run_cards.append(ep_cards)
                if info["victory"]:
                    victories += 1
                    hist["WIN"] += 1
                else:
                    hist[f"D{min(8, info['dungeon_idx'])}"] += 1
                    losses_by_d_mon[f"D{info['dungeon_idx']}:{last_monster_fought or 'unknown'}"] += 1
                break

    def _compute_lift(item_sets: list[set[str]], outcomes: list[int], min_n: int = 8) -> list[tuple[str, int, float, float, float]]:
        all_keys = {k for s in item_sets for k in s}
        lifts = []
        for k in all_keys:
            w = [o for s, o in zip(item_sets, outcomes) if k in s]
            wo = [o for s, o in zip(item_sets, outcomes) if k not in s]
            if len(w) >= min_n and len(wo) >= min_n:
                mw, mwo = float(np.mean(w)), float(np.mean(wo))
                lifts.append((k, len(w), mw, mwo, mw - mwo))
        lifts.sort(key=lambda x: (-x[4], -x[1], x[0]))
        return lifts

    synergy_top = [
        (pk, cards_c.most_common(6))
        for pk, cards_c in sorted(perk_card_synergies.items(), key=lambda kv: -sum(kv[1].values()))[:12]
    ]

    all_board_tiles = set(board_acq.keys()) | set(board_disc.keys())
    acq_vs_disc = []
    for tid in all_board_tiles:
        a_n, d_n = board_acq[tid], board_disc[tid]
        tot = a_n + d_n
        if tot >= 10:
            acq_vs_disc.append((tid, a_n, d_n, a_n / tot))
    acq_vs_disc.sort(key=lambda x: (-x[3], -x[1]))

    return {
        "ckpt": ckpt_path,
        "ckpt_step": int(ckpt.get("global_step", 0)),
        "num_seeds": num_seeds,
        "win_rate": victories / num_seeds,
        "mean_dungeons_cleared": float(np.mean(dungeons_cleared_list)),
        "mean_kills": float(np.mean(kills_list)),
        "mean_steps": float(np.mean(steps_list)),
        "hist": {k: hist.get(k, 0) for k in [f"D{i}" for i in range(9)] + ["WIN"]},
        "battles": battles,
        "attacks": attacks,
        "flees": flees,
        "flee_rate": flees / max(1, battles),
        "treasure_rates": _format_rate_table(treasure_off, treasure_pick, top_n=15, min_offers=5),
        "perk_rates": _format_rate_table(perk_off, perk_pick, top_n=15, min_offers=5),
        "treasure_rates_by_tier": {
            t: _format_rate_table(off_c, pk_c, top_n=10, min_offers=3)
            for t, (off_c, pk_c) in sorted(treasure_by_tier.items())
        },
        "perk_rates_by_tier": {
            t: _format_rate_table(off_c, pk_c, top_n=10, min_offers=3)
            for t, (off_c, pk_c) in sorted(perk_by_tier.items())
        },
        "treasure_rates_by_dungeon": {
            did: _format_rate_table(off_c, pk_c, top_n=8, min_offers=3)
            for did, (off_c, pk_c) in sorted(treasure_by_did.items())
        },
        "perk_rates_by_dungeon": {
            did: _format_rate_table(off_c, pk_c, top_n=8, min_offers=3)
            for did, (off_c, pk_c) in sorted(perk_by_did.items())
        },
        "shop_rates": _format_rate_table(shop_off, shop_pick, top_n=15, min_offers=5),
        "meta_counts": dict(meta_counts),
        "deck_trash_cards": deck_trash_cards.most_common(15),
        "curse_cleared_2hp": dict(curse_cleared_2hp),
        "perk_card_synergies": synergy_top,
        "perk_clear_lift": _compute_lift(run_perks, dungeons_cleared_list, min_n=8),
        "card_clear_lift": _compute_lift(run_cards, dungeons_cleared_list, min_n=8),
        "acquire_vs_discard": acq_vs_disc,
        "deck_size_by_dungeon": {
            d_idx: {
                "n": len(vals),
                "mean_deck": float(np.mean(vals)),
                "mean_curses": float(np.mean(curses_by_d[d_idx])),
            }
            for d_idx, vals in sorted(deck_sizes_by_d.items())
        },
        "belt_used_top": belt_item_counts.most_common(15),
        "losses_top": losses_by_d_mon.most_common(15),
    }


def write_markdown(stats: dict[str, Any], eval_json: Path | None, live_summary: str | None, out_path: Path) -> None:
    lines = [
        "# Bruno (Hero Level 5, Prestige 9) — Learned RL Strategy Report",
        "",
        f"- **Checkpoint:** `{stats['ckpt']}` (`{stats['ckpt_step']:,}` steps)",
        f"- **Sampled Runs:** `{stats['num_seeds']}` unseen seeds (`60000..{60000 + stats['num_seeds'] - 1}`)",
        f"- **Win Rate:** `{stats['win_rate']*100:.1f}%` | **Mean Dungeons Cleared:** `{stats['mean_dungeons_cleared']:.2f}` | **Mean Kills:** `{stats['mean_kills']:.1f}`",
        f"- **Reach Histogram:** `{stats['hist']}`",
        "",
    ]
    if eval_json is not None and eval_json.exists():
        ev = json.loads(eval_json.read_text())
        lines.extend(["## 1. Held-Out Benchmark (Seeds 50000–50099)", ""])
        lines.append("| Agent | Seeds | Win Rate | Mean Dungeons | Mean Kills | Reach Histogram |")
        lines.append("|---|---:|---:|---:|---:|---|")
        g = ev["greedy"]
        lines.append(f"| Greedy PPO | {g['n']} | {g['win_rate']*100:.1f}% | {g['mean_dungeons_cleared']:.2f} | {g['mean_monsters_killed' if 'mean_monsters_killed' in g else 'mean_kills']:.1f} | `{g['hist']}` |")
        if "search" in ev:
            gs = ev["greedy_same_seeds"]
            sc = ev["search"]
            lines.append(f"| Greedy PPO (same seeds) | {gs['n']} | {gs['win_rate']*100:.1f}% | {gs['mean_dungeons_cleared']:.2f} | {gs['mean_kills']:.1f} | `{gs['hist']}` |")
            lines.append(f"| PPO + ISMCTS ({ev.get('sims', 64)} sims) | {sc['n']} | {sc['win_rate']*100:.1f}% | {sc['mean_dungeons_cleared']:.2f} | {sc['mean_kills']:.1f} | `{sc['hist']}` |")
        lines.append("")

    if live_summary:
        lines.extend(["## 2. Live Game Parity Check", "", live_summary, ""])

    lines.extend([
        "## 3. Combat & Board Decisions",
        f"- **Total Battles:** `{stats['battles']}` | **Total Attacks:** `{stats['attacks']}` | **Flees:** `{stats['flees']}` (**{stats['flee_rate']*100:.2f}%** flee rate)",
        "",
        "### Board Tile Acquire vs. Discard Rates (Top Acquired & Top Discarded)",
        "| Tile | Acquired | Discarded | Acquire Rate |",
        "|---|---:|---:|---:|",
    ])
    for tid, a_n, d_n, rate in stats["acquire_vs_discard"][:20]:
        lines.append(f"| `{tid}` | {a_n} | {d_n} | {rate*100:.1f}% |")

    if stats.get("curse_cleared_2hp"):
        lines.extend([
            "",
            f"- **Board Curses Cleared (Paid 2 HP via `acquire_tile`, `isDiscardable=False`):** `{stats['curse_cleared_2hp']}`",
        ])

    lines.extend([
        "",
        "## 4. Draft, Perk & Shop Preferences (Pick Rate vs. Offer Rate)",
        "### Top Perks Picked",
        "| Perk | Picked | Offered | Pick Rate |",
        "|---|---:|---:|---:|",
    ])
    for tid, pk, off, rate in stats["perk_rates"]:
        lines.append(f"| `{tid}` | {pk} | {off} | {rate*100:.1f}% |")

    lines.extend([
        "",
        "### Top Mint Box Cards Picked",
        "| Card | Picked | Offered | Pick Rate |",
        "|---|---:|---:|---:|",
    ])
    for tid, pk, off, rate in stats["treasure_rates"]:
        lines.append(f"| `{tid}` | {pk} | {off} | {rate*100:.1f}% |")

    lines.extend([
        "",
        "### Top Shop Purchases",
        "| Card | Bought | Offered | Buy Rate |",
        "|---|---:|---:|---:|",
    ])
    for tid, pk, off, rate in stats["shop_rates"]:
        lines.append(f"| `{tid}` | {pk} | {off} | {rate*100:.1f}% |")

    mc = stats.get("meta_counts") or {}
    lines.extend([
        "",
        "### Between-Dungeon Hub, Shop & Deck Actions",
        f"- **Continue Journey:** `{mc.get('continue_journey', 0)}` | **Open Shop:** `{mc.get('open_shop', 0)}` | **Shop Buys:** `{mc.get('shop_buy', 0)}` | **Shop Rerolls:** `{mc.get('shop_reroll', 0)}`",
        f"- **Open Deck:** `{mc.get('open_deck', 0)}` | **Curses Removed:** `{mc.get('curses_removed', 0)}` | **Normal Cards Trashed:** `{mc.get('normal_cards_trashed', 0)}` | **MintBox Skips:** `{mc.get('mintbox_skip', 0)}` | **Perk Skips:** `{mc.get('perk_skip', 0)}`",
    ])
    if stats.get("deck_trash_cards"):
        lines.extend(["", "### Most Trashed Normal Cards", "| Card | Trashed |", "|---|---:|"])
        for cid, cnt in stats["deck_trash_cards"]:
            lines.append(f"| `{cid}` | {cnt} |")

    for title, key in (
        ("Mint Box Preferences by Upcoming Tier", "treasure_rates_by_tier"),
        ("Perk Preferences by Upcoming Tier", "perk_rates_by_tier"),
        ("Mint Box Preferences by Upcoming Dungeon", "treasure_rates_by_dungeon"),
        ("Perk Preferences by Upcoming Dungeon", "perk_rates_by_dungeon"),
    ):
        buckets = stats.get(key) or {}
        if buckets:
            lines.extend(["", f"### {title}"])
            for bucket_name, rows in buckets.items():
                if not rows:
                    continue
                summary = ", ".join(f"`{tid}` ({pk}/{off} = {rate*100:.0f}%)" for tid, pk, off, rate in rows[:6])
                lines.append(f"- **{bucket_name}:** {summary}")

    if stats.get("perk_card_synergies"):
        lines.extend(["", "### Observed Perk × Card Co-Picks (MintBox + Shop)"])
        for pk, top_cards in stats["perk_card_synergies"]:
            c_str = ", ".join(f"`{cid}` ({cnt})" for cid, cnt in top_cards)
            lines.append(f"- **`{pk}`:** {c_str}")

    for title, key in (
        ("Perk Clear-Rate Lift (Mean Dungeons With vs. Without, n>=8)", "perk_clear_lift"),
        ("Card Clear-Rate Lift (Mean Dungeons With vs. Without, n>=8)", "card_clear_lift"),
    ):
        rows = stats.get(key) or []
        if rows:
            lines.extend(["", f"### {title}", "| Name | Runs | Mean With | Mean Without | Lift |", "|---|---:|---:|---:|---:|"])
            for k, n_r, mw, mwo, lift in rows[:15]:
                lines.append(f"| `{k}` | {n_r} | {mw:.2f} | {mwo:.2f} | {lift:+.2f} |")

    lines.extend([
        "",
        "## 5. Deck Scaling, Belt Usage & Loss Causes",
        "### Deck Size & Curses by Dungeon Tier",
        "| Dungeon Tier | Runs Reached | Mean Deck Size | Mean Curses |",
        "|---|---:|---:|---:|",
    ])
    for d_idx, info in stats["deck_size_by_dungeon"].items():
        lines.append(f"| D{d_idx} | {info['n']} | {info['mean_deck']:.2f} | {info['mean_curses']:.2f} |")

    lines.extend(["", "### Most Used Belt Cards (Selected During Attack)", "| Card | Attack Uses |", "|---|---:|"])
    for k, cnt in stats["belt_used_top"]:
        if k.startswith("used:"):
            lines.append(f"| `{k[5:]}` | {cnt} |")

    lines.extend(["", "### Top Run-Ending Encounters", "| Dungeon : Monster | Losses |", "|---|---:|"])
    for k, cnt in stats["losses_top"]:
        lines.append(f"| `{k}` | {cnt} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/bruno_l5_p9_v2/best.pt")
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--eval-json", default="checkpoints/bruno_l5_p9_v2/eval_results.json")
    ap.add_argument("--live-summary", default="")
    ap.add_argument("--out-md", default=str(DEFAULT_ARTIFACT))
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    stats = analyze(args.ckpt, num_seeds=args.seeds)
    out_json = Path(args.out_json or (Path(args.ckpt).parent / "strategy_stats.json"))
    out_json.write_text(json.dumps(stats, indent=1))
    eval_path = Path(args.eval_json) if args.eval_json else None
    write_markdown(stats, eval_path, args.live_summary or None, Path(args.out_md))
    print(f"Saved strategy stats -> {out_json} and report -> {args.out_md}")


if __name__ == "__main__":
    main()
