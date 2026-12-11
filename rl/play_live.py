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
from rl.env import KrumitRLEnv, _find_clearable_conflicts_on_board, decode_action_id, encode_state_dict
from rl.ismcts import load_model
from sim import Catalog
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


def _auto_advance_live(client: KrumitClient, max_hops: int = 32, initial_phase: str | None = None) -> dict[str, Any]:
    """Advance forced / zero-choice UI phases on the live Unity client only."""
    state = client.wait_until_ready(timeout=30.0, initial_phase=initial_phase)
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
            state = client.wait_until_ready(timeout=30.0)
            continue
        next_state = client.wait_until_ready(timeout=30.0, initial_phase=p)
        if next_state.get("phase") == p:
            # Handle 1.0s real-time DebounceHelper cooldown (e.g. TryBuyCurrentItem, DungeonCompletionView)
            time.sleep(0.25)
            next_state = client.wait_until_ready(timeout=30.0)
        state = next_state
    return state


def _pick_greedy_action_from_obs(
    model: torch.nn.Module,
    obs: dict[str, np.ndarray],
) -> int:
    n_act = int(getattr(model, "num_actions", len(obs["action_mask"])))
    mask = obs["action_mask"][:n_act]
    if not mask.any():
        raise RuntimeError("No legal actions in obs action_mask")
    tensors = {
        k: torch.from_numpy(np.asarray(v)).unsqueeze(0)
        for k, v in obs.items()
    }
    with torch.no_grad():
        logits, _ = model(tensors)
        logits_np = logits[0].cpu().numpy()[:n_act]
    logits_np = np.where(mask, logits_np, -1e18)
    return int(np.argmax(logits_np))


def _send_live_action(
    client: KrumitClient,
    state: dict[str, Any],
    act: dict[str, Any],
    seed: int,
    steps: int,
    *,
    expect_change: bool = True,
    wait_for_phase: str | None = None,
) -> dict[str, Any]:
    prev_phase = state.get("phase")
    for attempt in range(4):
        resp = client.act(act)
        if resp.get("ok"):
            break
        err = str(resp.get("error", ""))
        if ("busy" in err.lower() or "invalid action" in err.lower()) and attempt < 3:
            time.sleep(0.08)
            state = _auto_advance_live(client)
            continue
        raise RuntimeError(f"Live /act failed at seed={seed} step={steps} act={act}: {resp}")

    if act.get("type") in ("cancel_battle", "flee_battle"):
        time.sleep(0.08)
    if wait_for_phase is not None:
        deadline = time.monotonic() + 15.0
        post_state = _auto_advance_live(client)
        while post_state.get("phase") != wait_for_phase and time.monotonic() < deadline:
            time.sleep(0.25)
            client.act(act)
            post_state = _auto_advance_live(client)
        return post_state
    post_state = _auto_advance_live(client)
    debounced = act.get("type") in {
        "acquire_tile",
        "discard_tile",
        "open_shop",
        "open_deck",
        "close_shop",
        "close_deck",
        "continue_journey",
        "confirm_belt",
        "shop_buy",
        "shop_reroll",
        "confirm_shop_buy",
        "confirm_dungeon_complete",
        "pick_treasure",
        "skip_treasure",
        "pick_perk",
        "skip_perk",
        "deck_trash",
        "return_to_menu",
        "retry_run",
    }
    if expect_change and _compare_states(state, post_state) == []:
        if debounced:
            for _ in range(5):
                time.sleep(0.25)
                post_state = _auto_advance_live(client)
                if _compare_states(state, post_state) != []:
                    break
                # Re-send in case Unity's 1.0s wall-clock DebounceHelper swallowed the click
                client.act(act)
                post_state = _auto_advance_live(client)
                if _compare_states(state, post_state) != []:
                    break
        else:
            time.sleep(0.15)
            post_state = _auto_advance_live(client)
    if act.get("type") in {
        "pick_treasure",
        "skip_treasure",
        "pick_draft",
        "skip_draft",
        "pick_perk",
        "skip_perk",
        "continue_journey",
        "cancel_battle",
        "flee_battle",
    } and post_state.get("phase") == prev_phase:
        post_state = _wait_until_phase_leaves(client, prev_phase, timeout=10.0)
    return post_state


def _wait_until_phase_leaves(
    client: KrumitClient,
    old_phase: str | None,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Wait (without re-sending) until live phase leaves old_phase."""
    deadline = time.monotonic() + timeout
    st = _auto_advance_live(client, initial_phase=old_phase)
    while st.get("phase") == old_phase and time.monotonic() < deadline:
        time.sleep(0.05)
        st = _auto_advance_live(client, initial_phase=old_phase)
    return st


def _finish_run_over_screens(client: KrumitClient, max_hops: int = 16) -> dict[str, Any]:
    """Advance RunOverVictory/RunOverDefeat -> PrestigeUnlocked -> RunSummary -> Menu
    so the real game calls RunManager.RecordRun and flushes runs.json + save0.json."""
    state = client.wait_until_ready(timeout=30.0)
    for _ in range(max_hops):
        p = state.get("phase")
        if p in ("RunOverVictory", "RunOverDefeat"):
            resp = client.act({"type": "continue_run_over"})
            if not resp.get("ok"):
                time.sleep(0.1)
            state = client.wait_until_ready(timeout=30.0, initial_phase=p)
            continue
        if p == "RunSummary":
            resp = client.act({"type": "return_to_menu"})
            if not resp.get("ok"):
                time.sleep(0.1)
            time.sleep(0.3)
            return state
        if p in FORCED_ACTION_PHASES:
            client.act(FORCED_ACTION_PHASES[p])
            state = client.wait_until_ready(timeout=30.0, initial_phase=p)
            continue
        return state
    return state


def run_live_seed(
    client: KrumitClient,
    model: torch.nn.Module,
    catalog: Catalog,
    vocab: Any,
    seed: int,
    max_steps: int,
    prestige: int = 9,
    hero_level: int = 5,
    finish_screens: bool = False,
) -> dict[str, Any]:
    unified_board = int(getattr(model, "num_actions", 96)) == 105
    env = KrumitRLEnv(
        catalog=catalog,
        vocab=vocab,
        hero_level=hero_level,
        prestige_level=prestige,
        max_steps=max_steps,
        unified_hub=True,
        unified_board=unified_board,
    )
    obs = env.reset(seed=seed)

    client.new_run(hero="warrior", seed=seed, skip_map=True, prestige=prestige, hero_level=hero_level)
    state = _auto_advance_live(client)

    steps = 0
    matched_steps = 0
    first_mismatch: str | None = None
    sim_in_sync = True
    tile_seen_at: dict[str, float] = {}
    live_cancelled_battle_slots: set[int] = set()
    live_cached_shop_items: list[dict[str, Any] | None] | None = None
    live_cached_shop_dungeon: int = -1

    def _record_board_tiles(st: dict[str, Any]) -> None:
        now = time.monotonic()
        board = (st.get("dungeon") or {}).get("board") or []
        for entry in board:
            if isinstance(entry, dict):
                tile = entry.get("tile")
                guid = tile.get("guid") if isinstance(tile, dict) else entry.get("guid")
                if guid and guid not in tile_seen_at:
                    tile_seen_at[guid] = now

    def _wait_tile_ready(st: dict[str, Any], slot_idx: int) -> None:
        # SpawnTileOnBoardTask attaches SelectTileOnBoardBehavior & ShowActionButtonsBehavior
        # via DelayedAction(0.3f) which defaults to WaitForSecondsRealtime(0.3f).
        board = (st.get("dungeon") or {}).get("board") or []
        if 0 <= slot_idx < len(board) and isinstance(board[slot_idx], dict):
            tile = board[slot_idx].get("tile")
            guid = tile.get("guid") if isinstance(tile, dict) else board[slot_idx].get("guid")
            if guid:
                seen = tile_seen_at.get(guid, time.monotonic())
                rem = 0.42 - (time.monotonic() - seen)
                if rem > 0.0:
                    time.sleep(rem)

    def _live_board_is_monster(st: dict[str, Any], slot_idx: int) -> bool | None:
        board = (st.get("dungeon") or {}).get("board") or []
        if 0 <= slot_idx < len(board) and isinstance(board[slot_idx], dict):
            tile = board[slot_idx].get("tile") or {}
            return tile.get("tileType") == "Monster"
        return None

    def _live_belt_is_selected(st: dict[str, Any], slot_idx: int) -> bool:
        slots = ((st.get("dungeon") or {}).get("belt") or {}).get("slots") or []
        if 0 <= slot_idx < len(slots) and isinstance(slots[slot_idx], dict):
            return bool(slots[slot_idx].get("isSelected", False))
        return False

    def _live_selected_other_belt_slots(st: dict[str, Any], slot_idx: int) -> list[int]:
        slots = ((st.get("dungeon") or {}).get("belt") or {}).get("slots") or []
        out = []
        for i, entry in enumerate(slots[:4]):
            if i != slot_idx and isinstance(entry, dict) and entry.get("isSelected", False):
                out.append(i)
        return out

    _record_board_tiles(state)

    while steps < max_steps:
        _record_board_tiles(state)
        p = state.get("phase")
        if p in ("RunOverVictory", "RunOverDefeat", "RunSummary"):
            if sim_in_sync:
                diffs = _compare_states(env.sim.get_state(), state) if p != "RunSummary" else []
                if diffs and first_mismatch is None:
                    first_mismatch = f"terminal step {steps}: {diffs}"
                    print(f"  [Parity] seed={seed} {first_mismatch}", flush=True)
                elif not diffs:
                    matched_steps += 1
            break

        if sim_in_sync:
            diffs = _compare_states(env.sim.get_state(), state)
            if diffs:
                first_mismatch = f"step {steps} pre-action: {diffs}"
                print(f"  [Parity -> LiveFallback] seed={seed} {first_mismatch}", flush=True)
                sim_in_sync = False
            else:
                matched_steps += 1

        if sim_in_sync:
            action_idx = _pick_greedy_action_from_obs(model, obs)
            act = env.decode_action(action_idx)
        else:
            hub_shop_items = None
            if p == "BetweenDungeonHub":
                cur_d_idx = int((state.get("meta") or {}).get("currentDungeonIndex", -1))
                if live_cached_shop_items is None or live_cached_shop_dungeon != cur_d_idx:
                    shop_st = _send_live_action(client, state, {"type": "open_shop"}, seed, steps, wait_for_phase="Shop")
                    live_cached_shop_items = (shop_st.get("screenData") or {}).get("items")
                    live_cached_shop_dungeon = cur_d_idx
                    state = _send_live_action(
                        client, shop_st, {"type": "close_shop"}, seed, steps, wait_for_phase="BetweenDungeonHub"
                    )
                hub_shop_items = live_cached_shop_items
            else:
                live_cached_shop_items = None

            live_obs = encode_state_dict(
                state,
                catalog=catalog,
                vocab=vocab,
                hub_shop_items=hub_shop_items,
                unified_hub=(p == "BetweenDungeonHub"),
                unified_board=unified_board,
            )
            if p == "ActiveDungeonBoard" and live_cancelled_battle_slots:
                m = live_obs["action_mask"].copy()
                for s in live_cancelled_battle_slots:
                    if 0 <= s < 9:
                        m[s] = False
                if m.any():
                    live_obs["action_mask"] = m
            action_idx = _pick_greedy_action_from_obs(model, live_obs)
            cancel_slot = 0
            if p == "BoardTargeting":
                for a in state.get("legalActions") or []:
                    if a.get("type") == "cancel_target":
                        cancel_slot = int(a.get("slot", 0))
                        break
            act = decode_action_id(action_idx, phase=p, cancel_target_slot=cancel_slot)

        atype = act.get("type")
        pre_battle_slot = int(((state.get("dungeon") or {}).get("battle") or {}).get("monsterSlot", -1))

        if p == "BetweenDungeonHub" and atype in ("shop_buy", "shop_reroll", "deck_trash"):
            is_shop = atype in ("shop_buy", "shop_reroll")
            pre_type = "open_shop" if is_shop else "open_deck"
            sub_phase = "Shop" if is_shop else "DeckView"
            close_type = "close_shop" if is_shop else "close_deck"
            state = _send_live_action(client, state, {"type": pre_type}, seed, steps, wait_for_phase=sub_phase)
            state = _send_live_action(client, state, act, seed, steps)
            if is_shop:
                live_cached_shop_items = (state.get("screenData") or {}).get("items")
            if state.get("phase") in ("Shop", "DeckView"):
                state = _send_live_action(
                    client, state, {"type": close_type}, seed, steps, wait_for_phase="BetweenDungeonHub"
                )
        elif unified_board and p == "ActiveDungeonBoard":
            slot = int(act.get("slot", -1))
            if atype == "discard_board":
                _wait_tile_ready(state, slot)
                state = _send_live_action(client, state, {"type": "select_board", "slot": slot}, seed, steps)
                if state.get("phase") == "ActiveDungeonBoard":
                    state = _wait_until_phase_leaves(client, "ActiveDungeonBoard", timeout=5.0)
                if state.get("phase") == "BoardTileAcquireOrDiscard":
                    state = _send_live_action(client, state, {"type": "discard_tile"}, seed, steps)
                    if state.get("phase") == "BoardTileAcquireOrDiscard":
                        state = _wait_until_phase_leaves(client, "BoardTileAcquireOrDiscard", timeout=5.0)
                live_cancelled_battle_slots.clear()
            elif atype == "select_board":
                _wait_tile_ready(state, slot)
                is_mon = _live_board_is_monster(state, slot)
                state = _send_live_action(client, state, act, seed, steps)
                if is_mon is not None and state.get("phase") == "ActiveDungeonBoard":
                    state = _wait_until_phase_leaves(client, "ActiveDungeonBoard", timeout=5.0)
                if is_mon is False and state.get("phase") == "BoardTileAcquireOrDiscard":
                    state = _send_live_action(client, state, {"type": "acquire_tile"}, seed, steps)
                    if state.get("phase") == "BoardTileAcquireOrDiscard":
                        state = _wait_until_phase_leaves(client, "BoardTileAcquireOrDiscard", timeout=5.0)
                if is_mon is False:
                    live_cancelled_battle_slots.clear()
            elif atype in ("confirm_belt", "toggle_belt"):
                conflicts = (
                    (_find_clearable_conflicts_on_board(env.sim, slot) or [])
                    if sim_in_sync
                    else _live_selected_other_belt_slots(state, slot)
                )
                for cs in conflicts:
                    state = _send_live_action(client, state, {"type": "toggle_belt", "slot": cs}, seed, steps)
                if atype == "confirm_belt":
                    if not _live_belt_is_selected(state, slot):
                        state = _send_live_action(client, state, {"type": "toggle_belt", "slot": slot}, seed, steps)
                        if state.get("phase") == "ActiveDungeonBoard":
                            state = _wait_until_phase_leaves(client, "ActiveDungeonBoard", timeout=5.0)
                    if state.get("phase") == "BoardBeltConfirm":
                        state = _send_live_action(client, state, act, seed, steps)
                else:
                    state = _send_live_action(client, state, act, seed, steps)
                live_cancelled_battle_slots.clear()
            else:
                state = _send_live_action(client, state, act, seed, steps)
        elif unified_board and p == "ActiveBattle" and atype == "confirm_belt":
            slot = int(act.get("slot", -1))
            if not _live_belt_is_selected(state, slot):
                state = _send_live_action(client, state, {"type": "toggle_belt", "slot": slot}, seed, steps)
            if state.get("phase") == "ActiveBattle":
                state = _send_live_action(client, state, act, seed, steps)
        else:
            state = _send_live_action(client, state, act, seed, steps)
            if p == "ActiveBattle" and atype == "cancel_battle" and pre_battle_slot >= 0:
                live_cancelled_battle_slots.add(pre_battle_slot)
            elif atype in ("attack", "flee_battle", "toggle_belt"):
                live_cancelled_battle_slots.clear()

        if sim_in_sync:
            try:
                obs, _, _, _, _ = env.step(action_idx, encode_obs=True)
            except Exception as exc:
                first_mismatch = f"step {steps} sim.step exception: {exc}"
                print(f"  [Parity -> LiveFallback] seed={seed} {first_mismatch}", flush=True)
                sim_in_sync = False
        steps += 1

    meta = state.get("meta") or {}
    result = {
        "seed": seed,
        "prestige": prestige,
        "steps": steps,
        "matched_steps": matched_steps,
        "final_phase": state.get("phase"),
        "dungeons_completed": meta.get("dungeonsCompleted"),
        "victory": bool(meta.get("isVictory")) or state.get("phase") == "RunOverVictory",
        "first_mismatch": first_mismatch,
    }
    if finish_screens and state.get("phase") in ("RunOverVictory", "RunOverDefeat", "RunSummary"):
        _finish_run_over_screens(client)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/bruno_l5_p9_v9_s2/best.pt")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--prestige", type=int, default=9)
    ap.add_argument("--hero-level", type=int, default=5)
    ap.add_argument("--climb-from", type=int, default=None, help="Start Prestige for live climb mode (e.g. 1)")
    ap.add_argument("--climb-to", type=int, default=None, help="Target Prestige to beat in climb mode (e.g. 5)")
    ap.add_argument("--climb-seed-base", type=int, default=91000, help="Base seed for fresh climb attempts")
    ap.add_argument("--max-attempts-per-level", type=int, default=15)
    ap.add_argument("--keep-save", action="store_true", help="Keep updated game save instead of restoring backup")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--time-scale", type=float, default=8.0)
    args = ap.parse_args()

    torch.set_num_threads(4)
    catalog = Catalog.load()
    vocab = get_default_vocab()
    model, _ = load_model(args.ckpt, device="cpu")

    backup_path = backup_save_dir()
    results = []
    try:
        with launch_headless_game("/Users/elenayang/workspace/game_agent/logs/krumit_play_live.log"):
            client = KrumitClient()
            client.wait_for_server(timeout=45.0)
            client.set_speed(time_scale=args.time_scale, animation_speed=10.0, skip_tutorials=True)

            if args.climb_from is not None and args.climb_to is not None:
                seed_cursor = int(args.climb_seed_base)
                for p_lvl in range(args.climb_from, args.climb_to + 1):
                    won = False
                    for attempt in range(1, args.max_attempts_per_level + 1):
                        seed = seed_cursor
                        seed_cursor += 1
                        r = run_live_seed(
                            client,
                            model,
                            catalog,
                            vocab,
                            seed=seed,
                            max_steps=args.max_steps,
                            prestige=p_lvl,
                            hero_level=args.hero_level,
                            finish_screens=True,
                        )
                        results.append(r)
                        tag = "VICTORY" if r["victory"] else "defeat"
                        print(
                            f"[CLIMB P{p_lvl} attempt={attempt} seed={seed}] {tag} | "
                            f"dungeons={r['dungeons_completed']} steps={r['steps']} "
                            f"matched={r['matched_steps']} phase={r['final_phase']} "
                            f"mismatch={r['first_mismatch']}",
                            flush=True,
                        )
                        if r["victory"]:
                            won = True
                            break
                    if not won:
                        print(f"[CLIMB] Stopped: did not beat P{p_lvl} within {args.max_attempts_per_level} attempts", flush=True)
                        break
            else:
                for seed in args.seeds:
                    r = run_live_seed(
                        client,
                        model,
                        catalog,
                        vocab,
                        seed=seed,
                        max_steps=args.max_steps,
                        prestige=args.prestige,
                        hero_level=args.hero_level,
                        finish_screens=args.keep_save,
                    )
                    results.append(r)
                    print(
                        f"[LIVE P{args.prestige} seed={seed}] victory={r['victory']} steps={r['steps']} "
                        f"matched={r['matched_steps']} dungeons={r['dungeons_completed']} "
                        f"phase={r['final_phase']} mismatch={r['first_mismatch']}",
                        flush=True,
                    )
    finally:
        if args.keep_save:
            print(f"[KeepSave] Keeping updated save in {SAVE_DIR} (backup preserved at {backup_path})", flush=True)
        else:
            restore_save_dir(backup_path)

    total_steps = sum(r["steps"] + 1 for r in results)
    total_matched = sum(r["matched_steps"] for r in results)
    wins = sum(1 for r in results if r["victory"])
    print(f"LIVE SUMMARY: wins={wins}/{len(results)} | parity={total_matched}/{total_steps} state checks matched")


if __name__ == "__main__":
    main()
