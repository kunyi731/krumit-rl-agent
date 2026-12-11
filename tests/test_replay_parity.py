"""Replay parity test suite and throughput benchmark for KrumitSimulator."""

from __future__ import annotations

import glob
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sim.engine import KrumitSimulator
from sim.models import Catalog
from sim.rng import DotNetRandom


def infer_hero_level_for_replay(records: List[Dict[str, Any]], catalog: Catalog) -> int:
    """Infer Bruno unlock level (0..5) used during live recording from first MintBoxReward."""
    seed = records[0]["pre_state"]["meta"]["seed"]
    for rec in records:
        if rec["pre_state"]["phase"] == "PostDungeonRewardHub" and rec["post_state"]["phase"] == "MintBoxReward":
            dc = rec["post_state"]["meta"]["dungeonsCompleted"]
            exp_ids = [it["tile"]["id"] for it in rec["post_state"]["screenData"]["items"]]
            for lvl in range(6):
                rng = DotNetRandom(seed + dc)
                got = catalog.card_pools.random_cards_for_hero("warrior", 3, hero_level=lvl, rng=rng)
                if got == exp_ids:
                    return lvl
    return 0


def _extract_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    meta = state["meta"]
    d = state.get("dungeon")
    summary: Dict[str, Any] = {
        "phase": state["phase"],
        "gems": meta["gems"],
        "dungeonsCompleted": meta["dungeonsCompleted"],
        "currentDungeonId": meta["currentDungeonId"],
        "deckCount": meta["deckCount"],
    }
    if d is not None:
        h = d["hero"]
        summary["gold"] = d["gold"]
        summary["hero"] = {
            "hp": h["hp"],
            "maxHp": h["maxHp"],
            "attack": h["attack"],
            "block": h["block"],
        }
        summary["board"] = [
            (
                slot["tile"]["id"],
                slot["tile"]["monster"]["hp"] if slot["tile"].get("monster") else None,
                slot["tile"]["monster"]["armor"] if slot["tile"].get("monster") else None,
            )
            if slot is not None
            else None
            for slot in d["board"]
        ]
        summary["belt"] = [
            (
                slot["tile"]["id"],
                slot["tile"]["durability"],
                slot["isSelected"],
            )
            if slot is not None
            else None
            for slot in d["belt"]["slots"]
        ]
        if d.get("battle") is not None and d["battle"].get("monster") is not None:
            bm = d["battle"]["monster"]
            summary["battle"] = {
                "hp": bm["hp"],
                "block": bm["block"],
                "armor": bm["armor"],
            }
        else:
            summary["battle"] = None
    else:
        summary["gold"] = None
        summary["hero"] = None
        summary["board"] = None
        summary["belt"] = None
        summary["battle"] = None
    return summary


def _compare_states(sim_state: Dict[str, Any], rec_state: Dict[str, Any]) -> List[str]:
    a = _extract_summary(sim_state)
    b = _extract_summary(rec_state)
    diffs: List[str] = []
    for key in ("phase", "gems", "dungeonsCompleted", "currentDungeonId", "deckCount", "gold", "hero", "board", "belt", "battle"):
        if a[key] != b[key]:
            diffs.append(f"{key}: sim={a[key]!r} != rec={b[key]!r}")
    return diffs


def _is_bridge_debounce_noop(rec: Dict[str, Any]) -> bool:
    """Detect Unity DebounceHelper/tween no-op frames where action didn't fire in bridge."""
    pre = rec["pre_state"]
    post = rec["post_state"]
    atype = rec["action"]["type"]
    if pre["phase"] == post["phase"] == "JourneyMap" and atype == "enter_dungeon":
        return True
    if pre["phase"] == post["phase"] and atype in ("acquire_tile", "discard_tile", "confirm_belt"):
        if pre.get("dungeon") and post.get("dungeon"):
            if (
                pre["dungeon"]["board"] == post["dungeon"]["board"]
                and pre["dungeon"]["belt"] == post["dungeon"]["belt"]
                and pre["dungeon"]["hero"] == post["dungeon"]["hero"]
                and pre["dungeon"]["gold"] == post["dungeon"]["gold"]
                and pre["dungeon"]["battle"] == post["dungeon"]["battle"]
            ):
                return True
    return False


def run_replay_file(path: Path, catalog: Catalog) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    hero_level = infer_hero_level_for_replay(records, catalog)
    seed = records[0]["pre_state"]["meta"]["seed"]
    sim = KrumitSimulator(catalog=catalog, hero_level=hero_level)
    init_state = sim.reset(seed=seed, hero="warrior")

    # Handle KrumitBridge run-reset gold leak (seed 1004 had delayed coin task from seed 1003)
    rec0_pre = records[0]["pre_state"]
    init_diffs = _compare_states(init_state, rec0_pre)
    bridge_leaked_gold = 0
    if (
        len(init_diffs) == 1
        and init_diffs[0].startswith("gold:")
        and rec0_pre["meta"]["stats"]["monstersDefeated"] > 0
        and sim.dungeon is not None
    ):
        bridge_leaked_gold = rec0_pre["dungeon"]["gold"]
        sim.dungeon.gold = bridge_leaked_gold
        init_diffs = []

    total_steps = 0
    matched_steps = 0
    first_mismatch: Optional[Dict[str, Any]] = None

    for idx, rec in enumerate(records):
        total_steps += 1
        action = rec["action"]
        pre = rec["pre_state"]
        post = rec["post_state"]

        # Skip Unity bridge debounced no-op clicks (already applied or not yet fired in bridge)
        if _is_bridge_debounce_noop(rec):
            if action["type"] == "enter_dungeon":
                if sim.phase == "JourneyMap":
                    sim.step(action)
                matched_steps += 1
                continue
            matched_steps += 1
            continue

        # Handle post_state animation lag (e.g. MintBoxReward closing or JourneyMap entering)
        expected_post = post
        if idx + 1 < len(records):
            next_pre = records[idx + 1]["pre_state"]
            if post["phase"] != next_pre["phase"]:
                if action["type"] in ("pick_treasure", "enter_dungeon"):
                    expected_post = next_pre

        sim_post, _, _, _ = sim.step(action)
        diffs = _compare_states(sim_post, expected_post)
        if not diffs:
            matched_steps += 1
        else:
            if first_mismatch is None:
                first_mismatch = {
                    "step_idx": rec["step_idx"],
                    "action": action,
                    "pre_phase": pre["phase"],
                    "diffs": diffs,
                }
            # Stop checking further steps once diverged? Or keep going?
            # Stopping at first divergence gives exact parity prefix; let's record prefix & stop.
            break

    return {
        "file": path.name,
        "seed": seed,
        "hero_level": hero_level,
        "init_ok": len(init_diffs) == 0,
        "init_diffs": init_diffs,
        "total_steps": len(records),
        "matched_steps": matched_steps,
        "first_mismatch": first_mismatch,
    }


def benchmark_throughput(catalog: Catalog, num_runs: int = 50) -> Tuple[float, int, float]:
    sim = KrumitSimulator(catalog=catalog, hero_level=0)
    rng = random.Random(42)
    total_steps = 0
    t0 = time.perf_counter()
    for i in range(num_runs):
        sim.reset(seed=2000 + i, hero="warrior")
        for _ in range(1000):
            actions = sim.legal_actions()
            if not actions:
                break
            act = rng.choice(actions)
            _, _, done, _ = sim.step(act)
            total_steps += 1
            if done:
                break
    elapsed = time.perf_counter() - t0
    return total_steps / elapsed, total_steps, elapsed


def test_replay_parity() -> None:
    catalog = Catalog.load()
    replay_paths = sorted(glob.glob(str(ROOT / "logs" / "replays" / "bruno_seed_*.jsonl")))
    assert len(replay_paths) > 0, "No replay files found"

    all_perfect = True
    total_matched = 0
    total_steps = 0

    for rp in replay_paths:
        res = run_replay_file(Path(rp), catalog)
        total_matched += res["matched_steps"]
        total_steps += res["total_steps"]
        status = "PASS" if (res["init_ok"] and res["first_mismatch"] is None) else "MISMATCH"
        print(
            f"[{status}] {res['file']} (seed={res['seed']}, lvl={res['hero_level']}): "
            f"init_ok={res['init_ok']} | {res['matched_steps']}/{res['total_steps']} steps matched"
        )
        if res["init_diffs"]:
            print(f"  INIT DIFF: {res['init_diffs']}")
        if res["first_mismatch"] is not None:
            all_perfect = False
            fm = res["first_mismatch"]
            print(f"  FIRST MISMATCH at step {fm['step_idx']} ({fm['pre_phase']} -> {fm['action']}):")
            for d in fm["diffs"]:
                print(f"    - {d}")

    rate, b_steps, b_sec = benchmark_throughput(catalog, num_runs=50)
    print(f"\nOverall parity: {total_matched}/{total_steps} steps ({100.0 * total_matched / total_steps:.2f}%)")
    print(f"Throughput (50 random runs): {b_steps} steps in {b_sec:.3f}s = {rate:,.1f} steps/sec")
    assert all_perfect, f"Replay parity mismatches detected ({total_matched}/{total_steps})"


if __name__ == "__main__":
    test_replay_parity()
