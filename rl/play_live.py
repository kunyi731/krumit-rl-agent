"""Live Tier 3 check: run trained greedy PPO on real headless krumit.app (L5, P9),
mirroring every step in KrumitSimulator and diffing states.

ALWAYS backs up the game's save directory before launching and restores it in finally.

Usage:
  .venv/bin/python -m rl.play_live --ckpt checkpoints/bruno_l5_p9_v2/best.pt
"""
from __future__ import annotations

import argparse
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from client.krumit_client import KrumitClient, launch_headless_game
from rl.env import _find_clearable_conflicts_on_board, decode_action_id, encode_state_dict
from rl.ismcts import load_model
from sim import Catalog, KrumitSimulator
from rl.vocab import get_default_vocab
from tests.test_replay_parity import _compare_states

SAVE_DIR = Path.home() / "Library" / "Application Support" / "com.Slothwerks.KrumitsTale"
BACKUP_ROOT = Path("/Users/elenayang/workspace/game_agent/backups")
DEFAULT_SEEDS = [50000, 50001, 1566581934]

FORCED_ACTION_PHASES = {
    "DungeonCompleteBanner": {"type": "confirm_dungeon_complete"},
    "ConfirmDialog": {"type": "confirm_dialog"},
    "JourneyMap": {"type": "enter_dungeon"},
    "IntroAnimation": {"type": "dismiss_modal"},
    "TutorialPrompt": {"type": "dismiss_modal"},
    "NotesPopup": {"type": "dismiss_modal"},
    "BossIntro": {"type": "dismiss_modal"},
    "PrestigeUnlocked": {"type": "dismiss_modal"},
    "VictoryCutsceneDialog": {"type": "dismiss_modal"},
    "InspectTile": {"type": "dismiss_modal"},
}


def backup_save_dir() -> Path:
    if not SAVE_DIR.exists():
        raise FileNotFoundError(f"Save directory not found: {SAVE_DIR}")
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = BACKUP_ROOT / f"save_{ts}"
    shutil.copytree(SAVE_DIR, dst)
    print(f"[Backup] Copied {SAVE_DIR} -> {dst}", flush=True)
    return dst


def restore_save_dir(backup_path: Path) -> None:
    if not backup_path.exists():
        raise FileNotFoundError(f"Backup missing: {backup_path}")
    if SAVE_DIR.exists():
        shutil.rmtree(SAVE_DIR)
    shutil.copytree(backup_path, SAVE_DIR)
    print(f"[Restore] Restored {backup_path} -> {SAVE_DIR}", flush=True)


def _auto_advance_both(client: KrumitClient, sim: KrumitSimulator, max_hops: int = 32) -> dict[str, Any]:
    """Advance forced / zero-choice UI phases identically in live game and sim."""
    state = client.wait_until_ready()
    for _ in range(max_hops):
        p = state.get("phase")
        if p in ("RunOverVictory", "RunOverDefeat", "RunSummary"):
            return state
        if p in FORCED_ACTION_PHASES:
            act = FORCED_ACTION_PHASES[p]
        elif p == "PostDungeonRewardHub":
            types = {a["type"] for a in (state.get("legalActions") or [])}
            if "open_treasure" in types:
                act = {"type": "open_treasure"}
            elif "open_perk" in types:
                act = {"type": "open_perk"}
            else:
                return state
        elif p == "ShopBuyConfirm":
            types = {a["type"] for a in (state.get("legalActions") or [])}
            if "confirm_shop_buy" in types:
                act = {"type": "confirm_shop_buy"}
            elif "cancel_shop_buy" in types:
                act = {"type": "cancel_shop_buy"}
            else:
                return state
        else:
            return state

        resp = client.act(act)
        if not resp.get("ok"):
            time.sleep(0.05)
            state = client.wait_until_ready()
            continue
        if p in {a["type"] for a in [sim.legal_actions()[0]]} or sim.phase == p:
            sim.step(act)
        elif sim.phase != p and any(a["type"] == act["type"] for a in sim.legal_actions()):
            sim.step(act)
        state = client.wait_until_ready(initial_phase=p)
    return state


def _advance_sim_forced(sim: KrumitSimulator) -> None:
    for _ in range(32):
        p = sim.phase
        if p in ("RunOverVictory", "RunOverDefeat"):
            return
        if p in FORCED_ACTION_PHASES:
            sim.step(FORCED_ACTION_PHASES[p])
        elif p == "PostDungeonRewardHub":
            types = {a["type"] for a in sim.legal_actions()}
            if "open_treasure" in types:
                sim.step({"type": "open_treasure"})
            elif "open_perk" in types:
                sim.step({"type": "open_perk"})
            else:
                return
        elif p == "ShopBuyConfirm":
            types = {a["type"] for a in sim.legal_actions()}
            if "confirm_shop_buy" in types:
                sim.step({"type": "confirm_shop_buy"})
            elif "cancel_shop_buy" in types:
                sim.step({"type": "cancel_shop_buy"})
            else:
                return
        else:
            return


def _pick_greedy_action(
    model: torch.nn.Module,
    state: dict[str, Any],
    catalog: Catalog,
    vocab: Any,
    hub_shop_items: list[dict[str, Any] | None] | None = None,
    unified_hub: bool = False,
    unified_board: bool = False,
) -> tuple[int, dict[str, Any]]:
    obs = encode_state_dict(
        state,
        catalog=catalog,
        vocab=vocab,
        hub_shop_items=hub_shop_items,
        unified_hub=unified_hub,
        unified_board=unified_board,
    )
    n_act = int(getattr(model, "num_actions", len(obs["action_mask"])))
    mask = obs["action_mask"][:n_act]
    if not mask.any():
        legal = state.get("legalActions") or []
        if not legal:
            raise RuntimeError(f"No legal actions in phase={state.get('phase')}")
        return -1, legal[0]

    tensors = {
        k: torch.from_numpy(np.asarray(v)).unsqueeze(0)
        for k, v in obs.items()
    }
    with torch.no_grad():
        logits, _ = model(tensors)
        logits_np = logits[0].cpu().numpy()[:n_act]
    logits_np = np.where(mask, logits_np, -1e18)
    action_idx = int(np.argmax(logits_np))

    cancel_slot = 0
    if state.get("phase") == "BoardTargeting":
        for a in state.get("legalActions") or []:
            if a.get("type") == "cancel_target":
                cancel_slot = int(a.get("slot", 0))
                break
    return action_idx, decode_action_id(action_idx, phase=state.get("phase"), cancel_target_slot=cancel_slot)


def _step_live_and_sim(
    client: KrumitClient,
    sim: KrumitSimulator,
    state: dict[str, Any],
    act: dict[str, Any],
    seed: int,
    steps: int,
) -> tuple[dict[str, Any], bool]:
    resp = client.act(act)
    if not resp.get("ok"):
        err = str(resp.get("error", ""))
        if "busy" in err.lower() or "invalid action" in err.lower():
            time.sleep(0.05)
            return _auto_advance_both(client, sim), False
        raise RuntimeError(f"Live /act failed at seed={seed} step={steps}: {resp}")

    sim.step(act)
    _advance_sim_forced(sim)
    post_state = _auto_advance_both(client, sim)
    if _compare_states(state, post_state) == []:
        time.sleep(0.15)
        post_state = _auto_advance_both(client, sim)
    return post_state, True


def run_live_seed(
    client: KrumitClient,
    model: torch.nn.Module,
    catalog: Catalog,
    vocab: Any,
    seed: int,
    max_steps: int,
) -> dict[str, Any]:
    client.new_run(hero="warrior", seed=seed, skip_map=True, prestige=9, hero_level=5)
    sim = KrumitSimulator(catalog=catalog, hero_level=5, prestige_level=9)
    sim.reset(seed=seed, hero="warrior", hero_level=5, prestige_level=9)
    _advance_sim_forced(sim)

    state = _auto_advance_both(client, sim)
    # Sync sim forced transitions if live had extra/fewer modals
    _advance_sim_forced(sim)

    unified_board = int(getattr(model, "num_actions", 96)) == 105
    steps = 0
    matched_steps = 0
    first_mismatch: str | None = None

    while steps < max_steps:
        p = state.get("phase")
        if p in ("RunOverVictory", "RunOverDefeat", "RunSummary"):
            diffs = _compare_states(sim.get_state(), state) if p != "RunSummary" else []
            if diffs and first_mismatch is None:
                first_mismatch = f"terminal step {steps}: {diffs}"
            elif not diffs:
                matched_steps += 1
            break

        diffs = _compare_states(sim.get_state(), state)
        if diffs and first_mismatch is None:
            first_mismatch = f"step {steps} pre-action: {diffs}"
        elif not diffs:
            matched_steps += 1

        hub_shop_items = None
        if p == "BetweenDungeonHub":
            client.act({"type": "open_shop"})
            sim.step({"type": "open_shop"})
            shop_state = client.wait_until_ready(initial_phase=p)
            hub_shop_items = (shop_state.get("screenData") or {}).get("items")
            client.act({"type": "close_shop"})
            sim.step({"type": "close_shop"})
            state = client.wait_until_ready(initial_phase="Shop")

        _, act = _pick_greedy_action(
            model,
            state,
            catalog,
            vocab,
            hub_shop_items=hub_shop_items,
            unified_hub=(p == "BetweenDungeonHub"),
            unified_board=unified_board,
        )
        atype = act.get("type")
        if p == "BetweenDungeonHub" and atype in ("shop_buy", "shop_reroll", "deck_trash"):
            pre_type = "open_shop" if atype in ("shop_buy", "shop_reroll") else "open_deck"
            close_type = "close_shop" if atype in ("shop_buy", "shop_reroll") else "close_deck"
            client.act({"type": pre_type})
            sim.step({"type": pre_type})
            state = _auto_advance_both(client, sim)

            resp = client.act(act)
            if not resp.get("ok"):
                raise RuntimeError(f"Live unified hub /act failed at seed={seed} step={steps}: {resp}")
            sim.step(act)
            _advance_sim_forced(sim)
            state = _auto_advance_both(client, sim)

            if state.get("phase") in ("Shop", "DeckView"):
                client.act({"type": close_type})
                sim.step({"type": close_type})
                _advance_sim_forced(sim)
                state = _auto_advance_both(client, sim)
            steps += 1
            continue

        if unified_board and p == "ActiveDungeonBoard":
            slot = int(act.get("slot", -1))
            if atype == "discard_board":
                state, ok = _step_live_and_sim(client, sim, state, {"type": "select_board", "slot": slot}, seed, steps)
                if not ok:
                    continue
                if state.get("phase") == "BoardTileAcquireOrDiscard":
                    state, _ = _step_live_and_sim(client, sim, state, {"type": "discard_tile"}, seed, steps)
                steps += 1
                continue
            if atype == "select_board":
                pre_t = sim.dungeon.board.tiles[slot] if (sim.dungeon is not None and 0 <= slot < 9) else None
                state, ok = _step_live_and_sim(client, sim, state, act, seed, steps)
                if not ok:
                    continue
                if pre_t is not None and not pre_t.is_monster and state.get("phase") == "BoardTileAcquireOrDiscard":
                    state, _ = _step_live_and_sim(client, sim, state, {"type": "acquire_tile"}, seed, steps)
                steps += 1
                continue
            if atype in ("confirm_belt", "toggle_belt"):
                conflicts = _find_clearable_conflicts_on_board(sim, slot) or []
                for cs in conflicts:
                    state, ok = _step_live_and_sim(client, sim, state, {"type": "toggle_belt", "slot": cs}, seed, steps)
                    if not ok:
                        break
                if atype == "confirm_belt":
                    if sim.dungeon is not None and not sim.dungeon.belt.is_slot_selected(slot):
                        state, ok = _step_live_and_sim(client, sim, state, {"type": "toggle_belt", "slot": slot}, seed, steps)
                        if not ok:
                            continue
                    if state.get("phase") == "BoardBeltConfirm":
                        state, _ = _step_live_and_sim(client, sim, state, act, seed, steps)
                    steps += 1
                    continue
        elif unified_board and p == "ActiveBattle" and atype == "confirm_belt":
            slot = int(act.get("slot", -1))
            if sim.dungeon is not None and not sim.dungeon.belt.is_slot_selected(slot):
                state, ok = _step_live_and_sim(client, sim, state, {"type": "toggle_belt", "slot": slot}, seed, steps)
                if not ok:
                    continue
            if state.get("phase") == "ActiveBattle":
                state, ok = _step_live_and_sim(client, sim, state, act, seed, steps)
                if not ok:
                    continue
            steps += 1
            continue

        post_state, ok = _step_live_and_sim(client, sim, state, act, seed, steps)
        if not ok:
            state = post_state
            continue
        steps += 1
        state = post_state

    meta = state.get("meta") or {}
    return {
        "seed": seed,
        "steps": steps,
        "matched_steps": matched_steps,
        "final_phase": state.get("phase"),
        "dungeons_completed": meta.get("dungeonsCompleted"),
        "victory": bool(meta.get("isVictory")),
        "first_mismatch": first_mismatch,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/bruno_l5_p9_v2/best.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--time-scale", type=float, default=8.0)
    args = ap.parse_args()

    torch.set_num_threads(2)
    catalog = Catalog.load()
    vocab = get_default_vocab()
    model, _ = load_model(args.ckpt, device="cpu")

    backup_path = backup_save_dir()
    results = []
    try:
        with launch_headless_game("/Users/elenayang/workspace/game_agent/logs/krumit_play_live.log"):
            client = KrumitClient()
            client.wait_for_server(timeout=30.0)
            client.set_speed(time_scale=args.time_scale, animation_speed=10.0, skip_tutorials=True)
            for seed in args.seeds:
                r = run_live_seed(client, model, catalog, vocab, seed, args.max_steps)
                results.append(r)
                print(
                    f"[LIVE seed={seed}] steps={r['steps']} matched={r['matched_steps']} "
                    f"dungeons={r['dungeons_completed']} phase={r['final_phase']} "
                    f"mismatch={r['first_mismatch']}",
                    flush=True,
                )
    finally:
        restore_save_dir(backup_path)

    total_steps = sum(r["steps"] + 1 for r in results)
    total_matched = sum(r["matched_steps"] for r in results)
    print(f"LIVE PARITY TOTAL: {total_matched}/{total_steps} state checks matched across {len(results)} seeds")


if __name__ == "__main__":
    main()
