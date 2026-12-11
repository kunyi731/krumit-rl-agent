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
from rl.battle_calc import calc_board_monster_projections, calc_flee_vs_stay_preview
from rl.env import KrumitRLEnv, _find_clearable_conflicts_on_board, decode_action_id, encode_state_dict
from rl.ismcts import load_model
from sim import Catalog
from sim.models import BattleState, Buff, PerkInstance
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
            # RunManager.RecordRun & Prestige.NotifyAscensionCompletion have already persisted
            # runs.json and save0.json by the time RunSummary is shown.
            time.sleep(0.3)
            return state
        if p in FORCED_ACTION_PHASES:
            client.act(FORCED_ACTION_PHASES[p])
            state = client.wait_until_ready(timeout=30.0, initial_phase=p)
            continue
        return state
    return state


def _sync_sim_dungeon_from_live(env: KrumitRLEnv, state: dict[str, Any]) -> bool:
    """Best-effort sync of env.sim.dungeon from live KrumitBridge state so battle/flee
    previews remain accurate even after a rare sim/live parity diff."""
    sim = env.sim
    sim.phase = str(state.get("phase") or sim.phase)
    d_live = state.get("dungeon")
    if not isinstance(d_live, dict) or sim.dungeon is None:
        return False
    d = sim.dungeon
    d.gold = int(d_live.get("gold", d.gold))
    h_live = d_live.get("hero")
    if isinstance(h_live, dict):
        d.hero.hp.current = int(h_live.get("hp", d.hero.hp.current))
        d.hero.hp.max = int(h_live.get("baseMaxHp", h_live.get("maxHp", d.hero.hp.max)))
        if isinstance(h_live.get("buffs"), list):
            d.hero.buffs = [
                Buff(
                    buff_id=str(b.get("id", "")),
                    name=str(b.get("name", b.get("id", ""))),
                    level=int(b.get("level", 1)),
                    is_buff=bool(b.get("isBuff", True)),
                )
                for b in h_live["buffs"]
                if isinstance(b, dict) and b.get("id")
            ]
    m_live = state.get("meta")
    if isinstance(m_live, dict) and isinstance(m_live.get("perks"), list):
        existing_perks = {pk.id: pk for pk in d.hero.perks}
        new_perks = []
        for pk in m_live["perks"]:
            pid = pk.get("id") if isinstance(pk, dict) else None
            if not pid:
                continue
            if pid in existing_perks:
                new_perks.append(existing_perks[pid])
            else:
                new_perks.append(PerkInstance(perk_id=str(pid), name=str(pk.get("name", pid))))
        if new_perks:
            d.hero.perks = new_perks

    board_live = d_live.get("board") or []
    for i in range(min(9, len(board_live))):
        entry = board_live[i]
        if not isinstance(entry, dict) or not isinstance(entry.get("tile"), dict):
            d.board.tiles[i] = None
            continue
        tl = entry["tile"]
        tid = str(tl.get("id") or "")
        guid = str(tl.get("guid") or "")
        cur = d.board.tiles[i]
        if cur is None or cur.id != tid:
            try:
                cur = sim._make_tile(tid)
                if guid:
                    cur.guid = guid
            except Exception:
                cur = None
        if cur is not None:
            if cur.is_monster:
                if tl.get("hp") is not None:
                    cur.hp.current = int(tl["hp"])
                if tl.get("maxHp") is not None:
                    cur.hp.max = int(tl["maxHp"])
                if tl.get("block") is not None:
                    cur.block = int(tl["block"])
                if tl.get("armor") is not None:
                    cur.armor = int(tl["armor"])
                if tl.get("currentAttackIndex") is not None and cur.attacks:
                    cur.attack_index = int(tl["currentAttackIndex"]) % len(cur.attacks)
                if isinstance(tl.get("buffs"), list):
                    cur.buffs = [
                        Buff(
                            buff_id=str(b.get("id", "")),
                            name=str(b.get("name", b.get("id", ""))),
                            level=int(b.get("level", 1)),
                            is_buff=bool(b.get("isBuff", True)),
                        )
                        for b in tl["buffs"]
                        if isinstance(b, dict) and b.get("id")
                    ]
            d.board.tiles[i] = cur

    belt_live = (d_live.get("belt") or {}).get("slots") or []
    sel_slots: set[int] = set()
    for i in range(min(4, len(belt_live))):
        entry = belt_live[i]
        if not isinstance(entry, dict) or not isinstance(entry.get("tile"), dict):
            d.belt.tiles[i] = None
            continue
        tl = entry["tile"]
        tid = str(tl.get("id") or "")
        cur = d.belt.tiles[i]
        if cur is None or cur.id != tid:
            try:
                cur = sim._make_tile(tid)
            except Exception:
                cur = None
        if cur is not None:
            if tl.get("durability") is not None:
                cur.durability.current = int(tl["durability"])
            if tl.get("maxDurability") is not None:
                cur.durability.max = int(tl["maxDurability"])
            d.belt.tiles[i] = cur
            if entry.get("isSelected", False):
                sel_slots.add(i)
    d.belt.selected_slots = sel_slots

    b_live = d_live.get("battle")
    if isinstance(b_live, dict) and int(b_live.get("monsterSlot", -1)) >= 0:
        mslot = int(b_live["monsterSlot"])
        bs = BattleState(mslot)
        bs.has_hero_attacked_at_least_once = bool(b_live.get("hasHeroAttackedAtLeastOnce", False))
        bs.is_fleeing = bool(b_live.get("isFleeing", False))
        d.battle = bs
        mon_sum = b_live.get("monster")
        if isinstance(mon_sum, dict) and 0 <= mslot < 9 and d.board.tiles[mslot] is not None:
            m = d.board.tiles[mslot]
            if mon_sum.get("hp") is not None:
                m.hp.current = int(mon_sum["hp"])
            if mon_sum.get("maxHp") is not None:
                m.hp.max = int(mon_sum["maxHp"])
            if mon_sum.get("block") is not None:
                m.block = int(mon_sum["block"])
            if mon_sum.get("armor") is not None:
                m.armor = int(mon_sum["armor"])
    else:
        d.battle = None
    return True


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
    time.sleep(0.6)
    st0 = client.get_state()
    if st0.get("phase") == "MainMenu" and not st0.get("isBusy") and not (st0.get("legalActions") or []):
        # Popping SummaryScreen from a previous run triggers GoToMainMenu(); re-issue new_run cleanly.
        client.new_run(hero="warrior", seed=seed, skip_map=True, prestige=prestige, hero_level=hero_level)
    state = _auto_advance_live(client)

    steps = 0
    matched_steps = 0
    first_mismatch: str | None = None
    sim_in_sync = True
    tile_seen_at: dict[str, float] = {}
    live_cancelled_battle_slots: set[int] = set()
    live_recent_toggle_states: set[tuple[str, int, tuple[int, ...]]] = set()
    live_reversible_steps: int = 0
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

            battle_preview = None
            belt_toggle_previews = None
            battle_projections = None
            flee_preview = None
            if state.get("dungeon") is not None:
                try:
                    if _sync_sim_dungeon_from_live(env, state):
                        battle_preview = env._compute_battle_preview()
                        belt_toggle_previews = env._compute_belt_toggle_previews(battle_preview)
                        battle_projections = calc_board_monster_projections(env.sim, catalog)
                        if env.sim.dungeon is not None and env.sim.dungeon.battle is not None:
                            flee_preview = calc_flee_vs_stay_preview(
                                env.sim, catalog, battle_projections=battle_projections
                            )
                except Exception:
                    pass

            live_obs = encode_state_dict(
                state,
                catalog=catalog,
                vocab=vocab,
                battle_preview=battle_preview,
                belt_toggle_previews=belt_toggle_previews,
                battle_projections=battle_projections,
                flee_preview=flee_preview,
                hub_shop_items=hub_shop_items,
                unified_hub=(p == "BetweenDungeonHub"),
                unified_board=unified_board,
            )
            m = live_obs["action_mask"].copy()
            if p == "ActiveDungeonBoard" and live_cancelled_battle_slots:
                m2 = m.copy()
                for s in live_cancelled_battle_slots:
                    if 0 <= s < 9:
                        m2[s] = False
                if m2.any():
                    m = m2
            if p == "ActiveBattle":
                mslot_cur = int(((state.get("dungeon") or {}).get("battle") or {}).get("monsterSlot", -1))
                sel_now = {
                    i
                    for i, e in enumerate((((state.get("dungeon") or {}).get("belt") or {}).get("slots") or [])[:4])
                    if isinstance(e, dict) and e.get("isSelected", False)
                }
                if live_reversible_steps >= 2 and live_recent_toggle_states:
                    m2 = m.copy()
                    for j in range(4):
                        if m2[17 + j]:
                            nxt = tuple(sorted(sel_now ^ {j}))
                            if ("ActiveBattle", mslot_cur, nxt) in live_recent_toggle_states:
                                m2[17 + j] = False
                    if m2.any():
                        m = m2
                if live_reversible_steps >= 6:
                    m2 = m.copy()
                    m2[17:21] = False
                    m2[44] = False
                    if m2.any():
                        m = m2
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
            sel_before = tuple(
                sorted(
                    i
                    for i, e in enumerate((((state.get("dungeon") or {}).get("belt") or {}).get("slots") or [])[:4])
                    if isinstance(e, dict) and e.get("isSelected", False)
                )
            )
            state = _send_live_action(client, state, act, seed, steps)
            if p == "ActiveBattle" and atype == "cancel_battle" and pre_battle_slot >= 0:
                live_cancelled_battle_slots.add(pre_battle_slot)
                live_reversible_steps += 1
            elif p == "ActiveBattle" and atype == "toggle_belt":
                live_recent_toggle_states.add(("ActiveBattle", pre_battle_slot, sel_before))
                sel_after = tuple(
                    sorted(
                        i
                        for i, e in enumerate((((state.get("dungeon") or {}).get("belt") or {}).get("slots") or [])[:4])
                        if isinstance(e, dict) and e.get("isSelected", False)
                    )
                )
                live_recent_toggle_states.add(("ActiveBattle", pre_battle_slot, sel_after))
                live_reversible_steps += 1
                live_cancelled_battle_slots.clear()
            elif atype in ("attack", "flee_battle"):
                live_cancelled_battle_slots.clear()
                live_recent_toggle_states.clear()
                live_reversible_steps = 0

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
