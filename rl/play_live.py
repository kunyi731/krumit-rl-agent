"""Live Tier 3 check: run trained greedy PPO on real headless krumit.app (L5, P9),
mirroring every step in KrumitSimulator and diffing states.

ALWAYS backs up the game's save directory before launching and restores it in finally.

Usage:
  .venv/bin/python -m rl.play_live --ckpt checkpoints/bruno_l5_p9_v2/best.pt
"""
from __future__ import annotations

import argparse
from collections import Counter
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from client.krumit_client import KrumitClient, launch_headless_game
from rl.env import KrumitRLEnv, _find_clearable_conflicts_on_board, decode_action_id, encode_state_dict
from rl.ismcts import ISMCTSPlayer, SEARCH_PHASES, load_model
from sim import Catalog
from sim.effects import get_hero_base_attack
from sim.models import Attack, AttackDetail, BattleState, Buff, PerkInstance
from rl.vocab import get_default_vocab
from tests.test_replay_parity import _compare_states

REPO_ROOT = Path(__file__).resolve().parent.parent
SAVE_DIR = Path.home() / "Library" / "Application Support" / "com.Slothwerks.KrumitsTale"
BACKUP_ROOT = REPO_ROOT / "backups"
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
    phase: str | None = None,
) -> int:
    n_act = int(getattr(model, "num_actions", len(obs["action_mask"])))
    mask = obs["action_mask"][:n_act].copy()
    # In real Krumit's Tale, TreasureScene.Cancel / TraitSelectionScreen.Cancel only return
    # to PostDungeonRewardHub without consuming the mandatory MintBox/Perk reward.
    if phase == "MintBoxReward" and mask[46:49].any():
        mask[49] = False
    elif phase == "PerkSelection" and mask[50:54].any():
        mask[54] = False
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


def _sync_sim_from_live(
    env: KrumitRLEnv,
    state: dict[str, Any],
    seen_in_dungeon_ids: Counter[str],
    hub_shop_items: list[dict[str, Any] | None] | None = None,
) -> bool:
    """Sync env.sim (meta + dungeon + board + belt + battle + exact remaining dungeon_deck)
    from live KrumitBridge JSON so env.encode_obs(state) AND ISMCTSPlayer.search(env, obs)
    receive 100% complete features and true remaining-deck determinizations."""
    sim = env.sim
    sim.phase = str(state.get("phase") or sim.phase)

    m_live = state.get("meta")
    if isinstance(m_live, dict) and sim.meta is not None:
        sim.meta.gems = int(m_live.get("gems", sim.meta.gems))
        sim.meta.dungeons_completed = int(m_live.get("dungeonsCompleted", sim.meta.dungeons_completed))
        sim.meta.current_dungeon_index = int(m_live.get("currentDungeonIndex", sim.meta.current_dungeon_index))
        sim.meta.monsters_defeated = int(m_live.get("monstersDefeated", sim.meta.monsters_defeated))
        if m_live.get("shopRerollCost") is not None:
            reroll_cost = int(m_live["shopRerollCost"])
            sim.meta.shop_reroll_count = max(0, (reroll_cost - 5) // 5)
        if isinstance(m_live.get("heroDeck"), list):
            new_deck = []
            for c in m_live["heroDeck"]:
                cid = c.get("id") if isinstance(c, dict) else None
                if cid:
                    try:
                        new_deck.append(sim._make_tile(str(cid)))
                    except Exception:
                        pass
            if new_deck:
                sim.meta.hero_deck = new_deck
        if isinstance(m_live.get("perks"), list):
            existing_meta_perks = {pk.id: pk for pk in sim.meta.hero.perks}
            new_meta_perks = []
            for pk in m_live["perks"]:
                pid = pk.get("id") if isinstance(pk, dict) else None
                if not pid:
                    continue
                if pid in existing_meta_perks:
                    new_meta_perks.append(existing_meta_perks[pid])
                else:
                    new_meta_perks.append(PerkInstance(perk_id=str(pid), name=str(pk.get("name", pid))))
            if new_meta_perks:
                sim.meta.hero.perks = new_meta_perks
        if hub_shop_items is not None:
            synced_shop = []
            for it in hub_shop_items[:6]:
                if isinstance(it, dict) and isinstance(it.get("tile"), dict) and it["tile"].get("id"):
                    try:
                        synced_shop.append(sim._make_tile(str(it["tile"]["id"])))
                    except Exception:
                        synced_shop.append(None)
                else:
                    synced_shop.append(None)
            sim.meta.shop_items = synced_shop

    d_live = state.get("dungeon")
    if not isinstance(d_live, dict):
        sim.dungeon = None
        return sim.meta is not None
    if sim.dungeon is None:
        return False
    d = sim.dungeon
    d.gold = int(d_live.get("gold", d.gold))
    d.queued_tiles_to_add = []
    if sim.phase != "BoardTileAcquireOrDiscard":
        d.board.selected_slot = None
    h_live = d_live.get("hero")
    if isinstance(h_live, dict):
        d.hero.hp.max = int(h_live.get("maxHp", d.hero.hp.max))
        d.hero.hp.base_max = int(h_live.get("baseMaxHp", d.hero.hp.base_max))
        d.hero.hp.current = int(h_live.get("hp", d.hero.hp.current))
        if isinstance(h_live.get("buffs"), list):
            d.hero.buffs = {
                str(b["id"]): Buff(
                    buff_id=str(b["id"]),
                    name=str(b.get("name", b["id"])),
                    level=int(b.get("level", 1)),
                    is_buff=bool(b.get("isBuff", True)),
                )
                for b in h_live["buffs"]
                if isinstance(b, dict) and b.get("id")
            }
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

    def _apply_monster_live(cur: Any, m_info: dict[str, Any]) -> None:
        if m_info.get("hp") is not None:
            cur.hp.current = int(m_info["hp"])
        if m_info.get("maxHp") is not None:
            cur.hp.max = int(m_info["maxHp"])
        if m_info.get("block") is not None:
            cur.block = int(m_info["block"])
        if m_info.get("armor") is not None:
            cur.armor = int(m_info["armor"])
        if isinstance(m_info.get("buffs"), list):
            cur.buffs = {
                str(b["id"]): Buff(
                    buff_id=str(b["id"]),
                    name=str(b.get("name", b["id"])),
                    level=int(b.get("level", 1)),
                    is_buff=bool(b.get("isBuff", True)),
                )
                for b in m_info["buffs"]
                if isinstance(b, dict) and b.get("id")
            }
        atk_live = m_info.get("currentAttack")
        if isinstance(atk_live, dict) and getattr(cur, "attacks", None):
            l_name = str(atk_live.get("name") or "")
            if atk_live.get("isNoop", False):
                cur.current_attack = Attack(name=l_name, details=[AttackDetail("Noop", 0)])
            else:
                l_dmg = int(atk_live.get("damage", 0))
                l_arm = int(atk_live.get("armor", 0))
                l_heal = int(atk_live.get("healing", 0))
                l_quick = bool(atk_live.get("isQuick", False))
                matched_idx = None
                for idx, a_obj in enumerate(cur.attacks):
                    if (
                        str(a_obj.name or "") == l_name
                        and int(a_obj.damage) == l_dmg
                        and int(a_obj.armor) == l_arm
                        and int(a_obj.healing_raw) == l_heal
                        and bool(a_obj.is_quick) == l_quick
                    ):
                        matched_idx = idx
                        break
                if matched_idx is None:
                    for idx, a_obj in enumerate(cur.attacks):
                        if (
                            int(a_obj.damage) == l_dmg
                            and int(a_obj.armor) == l_arm
                            and int(a_obj.healing_raw) == l_heal
                            and bool(a_obj.is_quick) == l_quick
                        ):
                            matched_idx = idx
                            break
                if matched_idx is not None:
                    cur.attack_index = matched_idx
                    cur.current_attack = cur.attacks[matched_idx].clone()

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
                m_info = tl.get("monster") if isinstance(tl.get("monster"), dict) else tl
                _apply_monster_live(cur, m_info)
            d.board.tiles[i] = cur

    belt_live = (d_live.get("belt") or {}).get("slots") or []
    sel_slots: list[int] = []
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
                sel_slots.append(i)
    d.belt.selected_slots = sel_slots

    # Reconstruct exact remaining dungeon_deck composition from heroDeck + dungeon monsters - seen tiles
    live_deck_count = int(d_live.get("dungeonDeckCount", 0))
    if isinstance(m_live, dict):
        expected: Counter[str] = Counter()
        for c in m_live.get("heroDeck") or []:
            if isinstance(c, dict) and c.get("id"):
                expected[str(c["id"])] += 1
        cur_did = m_live.get("currentDungeonId")
        ddef = env.catalog.dungeons_by_id.get(cur_did) if cur_did else None
        d.special_effects = (
            [str(cur_did)]
            if cur_did
            in (
                "Waggu",
                "BramblesArena",
                "SanguineGrotto",
                "GhostKingsCrypt",
                "GlowtechRetreat",
                "ToxicVault",
                "SectorZero",
                "Itchitaw",
            )
            else []
        )
        if isinstance(ddef, dict):
            monsters_map = ddef.get("monsters") or {}
            for mid, cnt in monsters_map.items():
                expected[str(mid)] += int(cnt)
            if ddef.get("hasBoss") and ddef.get("bossId") and str(ddef["bossId"]) not in monsters_map:
                expected[str(ddef["bossId"])] += 1
            if ddef.get("bossId") == "Uberlich" or cur_did == "Nukropolis":
                expected["Megaton"] += 6
        for se in d.special_effects:
            if se == "Waggu":
                expected["Tranquilizer"] += 3
            elif se == "SanguineGrotto":
                expected["ToxicBlood"] += 4
            elif se == "Itchitaw":
                expected["PerfectStorm"] += 1
        perk_ids_now = {pk.id for pk in d.hero.perks}
        if "Champion" in perk_ids_now:
            expected["Flex"] += 3
        p_lvl = int(m_live.get("prestigeLevel", sim.prestige_level))
        remaining = expected - seen_in_dungeon_ids
        rebuilt: list[Any] = []
        for tid, cnt in remaining.items():
            for _ in range(max(0, cnt)):
                try:
                    t_obj = sim._make_tile(tid)
                    if t_obj.is_monster:
                        if p_lvl >= 4:
                            t_obj.hp.update_bonus_max(1)
                            t_obj.hp.set_to_max()
                        if p_lvl >= 8 and t_obj.is_boss:
                            t_obj.hp.update_bonus_max(int(t_obj.hp.max * 0.2))
                            t_obj.hp.set_to_max()
                    rebuilt.append(t_obj)
                except Exception:
                    pass
        if len(rebuilt) > live_deck_count:
            rebuilt = rebuilt[:live_deck_count]
        nt_live = d_live.get("nextTile")
        if isinstance(nt_live, dict) and nt_live.get("id") and live_deck_count > 0:
            nt_id = str(nt_live["id"])
            idx_m = next((i for i, t_obj in enumerate(rebuilt) if t_obj.id == nt_id), None)
            if idx_m is not None:
                nt_obj = rebuilt.pop(idx_m)
            else:
                try:
                    nt_obj = sim._make_tile(nt_id)
                except Exception:
                    nt_obj = None
                if nt_obj is not None and len(rebuilt) >= live_deck_count:
                    rebuilt.pop()
            if nt_obj is not None:
                if nt_obj.is_monster:
                    m_info = nt_live.get("monster") if isinstance(nt_live.get("monster"), dict) else nt_live
                    _apply_monster_live(nt_obj, m_info)
                rebuilt.insert(0, nt_obj)
        d.dungeon_deck = rebuilt

    b_live = d_live.get("battle")
    if isinstance(b_live, dict) and int(b_live.get("monsterSlot", -1)) >= 0:
        mslot = int(b_live["monsterSlot"])
        bs = BattleState(mslot)
        bs.has_hero_attacked_at_least_once = bool(b_live.get("hasHeroAttackedAtLeastOnce", False))
        bs.is_fleeing = bool(b_live.get("isFleeing", False))
        d.battle = bs
        mon_sum = b_live.get("monster")
        if isinstance(mon_sum, dict) and 0 <= mslot < 9 and d.board.tiles[mslot] is not None:
            _apply_monster_live(d.board.tiles[mslot], mon_sum)
    else:
        d.battle = None

    # Sync hero base attack AFTER board, belt, perks, buffs, and battle are all synced
    # (e.g., Scrapper counts empty belt slots; Sneaky adds +1 on first attack; Judicator scales on HP lost).
    if isinstance(h_live, dict) and h_live.get("attack") is not None:
        try:
            d.hero.attack.current = d.hero.attack.base_max
            calc_atk = int(get_hero_base_attack(sim))
            live_atk = int(h_live["attack"])
            if live_atk < calc_atk:
                for pk in d.hero.perks:
                    if pk.id == "Sneaky" and not pk.sneaky_used:
                        pk.sneaky_used = True
                        calc_atk = int(get_hero_base_attack(sim))
                        break
            if calc_atk != live_atk:
                d.hero.attack.current = max(0, d.hero.attack.current + (live_atk - calc_atk))
        except Exception:
            pass
    return True


def run_live_seed(
    client: KrumitClient,
    model: torch.nn.Module,
    catalog: Catalog,
    vocab: Any,
    seed: int,
    max_steps: int,
    hero: str = "warrior",
    prestige: int = 9,
    hero_level: int = 5,
    finish_screens: bool = False,
    mcts_sims: int = 32,
) -> dict[str, Any]:
    unified_board = int(getattr(model, "num_actions", 96)) == 105
    env = KrumitRLEnv(
        catalog=catalog,
        vocab=vocab,
        hero_class=hero,
        hero_level=hero_level,
        prestige_level=prestige,
        max_steps=max_steps,
        unified_hub=True,
        unified_board=unified_board,
    )
    obs = env.reset(seed=seed)
    dungeon_template = env.sim.dungeon.clone() if env.sim.dungeon is not None else None
    mcts_player = (
        ISMCTSPlayer(
            model=model,
            num_sims=int(mcts_sims),
            c_puct=1.5,
            gamma=0.997,
            max_depth=40,
            device="cpu",
            seed=seed,
        )
        if int(mcts_sims) > 0
        else None
    )

    client.new_run(hero=hero, seed=seed, skip_map=True, prestige=prestige, hero_level=hero_level)
    time.sleep(0.6)
    st0 = client.get_state()
    if st0.get("phase") == "MainMenu" and not st0.get("isBusy") and not (st0.get("legalActions") or []):
        # Popping SummaryScreen from a previous run triggers GoToMainMenu(); re-issue new_run cleanly.
        client.new_run(hero=hero, seed=seed, skip_map=True, prestige=prestige, hero_level=hero_level)
    state = _auto_advance_live(client)

    steps = 0
    matched_steps = 0
    first_mismatch: str | None = None
    sim_in_sync = True
    tile_seen_at: dict[str, float] = {}
    seen_in_dungeon_guids: set[str] = set()
    seen_in_dungeon_ids: Counter[str] = Counter()
    tracked_dungeon_idx: int = -1
    dungeon_entered_at: float = 0.0
    live_cancelled_battle_slots: set[int] = set()
    live_recent_toggle_states: set[tuple[str, int, tuple[int, ...]]] = set()
    live_reversible_steps: int = 0
    last_acquire_board_slot: int = -1
    live_cached_shop_items: list[dict[str, Any] | None] | None = None
    live_cached_shop_dungeon: int = -1

    def _record_board_tiles(st: dict[str, Any]) -> None:
        nonlocal tracked_dungeon_idx, dungeon_entered_at
        now = time.monotonic()
        d_idx = int((st.get("meta") or {}).get("currentDungeonIndex", -1))
        if d_idx != tracked_dungeon_idx and st.get("dungeon") is not None:
            tracked_dungeon_idx = d_idx
            dungeon_entered_at = now
            seen_in_dungeon_guids.clear()
            seen_in_dungeon_ids.clear()
            live_cancelled_battle_slots.clear()
            live_recent_toggle_states.clear()
            live_reversible_steps = 0
        board = (st.get("dungeon") or {}).get("board") or []
        for entry in board:
            if isinstance(entry, dict):
                tile = entry.get("tile")
                guid = tile.get("guid") if isinstance(tile, dict) else entry.get("guid")
                tid = tile.get("id") if isinstance(tile, dict) else None
                if guid and guid not in tile_seen_at:
                    tile_seen_at[guid] = now
                if guid and guid not in seen_in_dungeon_guids:
                    seen_in_dungeon_guids.add(guid)
                    if tid:
                        seen_in_dungeon_ids[str(tid)] += 1

    def _wait_tile_ready(st: dict[str, Any], slot_idx: int) -> None:
        # SpawnTileOnBoardTask attaches SelectTileOnBoardBehavior & ShowActionButtonsBehavior
        # via DelayedAction(0.3f) AFTER StartExecuteAnimation finishes (which can take >0.65s
        # on D8 initial spawns with Poison/Burn animations).
        board = (st.get("dungeon") or {}).get("board") or []
        if 0 <= slot_idx < len(board) and isinstance(board[slot_idx], dict):
            tile = board[slot_idx].get("tile")
            guid = tile.get("guid") if isinstance(tile, dict) else board[slot_idx].get("guid")
            if guid:
                now = time.monotonic()
                seen = tile_seen_at.get(guid, now)
                rem_tile = 1.35 - (now - seen)
                rem_dung = 1.35 - (now - dungeon_entered_at) if dungeon_entered_at > 0.0 else 0.0
                rem = max(rem_tile, rem_dung)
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

    last_logged_dc = -1
    _record_board_tiles(state)

    while steps < max_steps:
        _record_board_tiles(state)
        cur_dc = int((state.get("meta") or {}).get("dungeonsCompleted", 0))
        if cur_dc > last_logged_dc and last_logged_dc >= 0:
            print(f"  [P{prestige} seed={seed}] cleared D{cur_dc}/8 (steps={steps}, gems={(state.get('meta') or {}).get('gems')})", flush=True)
        last_logged_dc = max(last_logged_dc, cur_dc)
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
            if mcts_player is not None and p in SEARCH_PHASES:
                try:
                    action_idx, _, _ = mcts_player.search(env, obs=obs)
                except Exception:
                    action_idx = _pick_greedy_action_from_obs(model, obs, phase=p)
            else:
                action_idx = _pick_greedy_action_from_obs(model, obs, phase=p)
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

            synced_ok = False
            try:
                if state.get("dungeon") is not None and env.sim.dungeon is None and dungeon_template is not None:
                    env.sim.dungeon = dungeon_template.clone()
                synced_ok = _sync_sim_from_live(env, state, seen_in_dungeon_ids, hub_shop_items=hub_shop_items)
            except Exception:
                synced_ok = False

            if synced_ok:
                env._cancelled_battle_slots = set(live_cancelled_battle_slots)
                env._recent_toggle_states = set(live_recent_toggle_states)
                env.reversible_steps = int(live_reversible_steps)
                live_obs = env.encode_obs(state)
            else:
                live_obs = encode_state_dict(
                    state,
                    catalog=catalog,
                    vocab=vocab,
                    hub_shop_items=hub_shop_items,
                    unified_hub=(p == "BetweenDungeonHub"),
                    unified_board=unified_board,
                )

            m = live_obs["action_mask"].copy()
            if p == "ActiveDungeonBoard":
                if live_cancelled_battle_slots:
                    m2 = m.copy()
                    for s in live_cancelled_battle_slots:
                        if 0 <= s < 9:
                            m2[s] = False
                    if m2.any():
                        m = m2
                if live_reversible_steps >= 6:
                    m2 = m.copy()
                    m2[17:21] = False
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
            if synced_ok and mcts_player is not None and p in SEARCH_PHASES:
                try:
                    has_live_nt = isinstance((state.get("dungeon") or {}).get("nextTile"), dict)
                    action_idx, _, _ = mcts_player.search(env, obs=live_obs, keep_first=has_live_nt)
                except Exception:
                    action_idx = _pick_greedy_action_from_obs(model, live_obs, phase=p)
            else:
                action_idx = _pick_greedy_action_from_obs(model, live_obs, phase=p)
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
            target_trash_id: str | None = None
            if atype == "deck_trash":
                hdeck = (state.get("meta") or {}).get("heroDeck") or []
                tidx = int(act.get("index", -1))
                if 0 <= tidx < len(hdeck) and isinstance(hdeck[tidx], dict):
                    target_trash_id = str(hdeck[tidx].get("id") or "")
            state = _send_live_action(client, state, {"type": pre_type}, seed, steps, wait_for_phase=sub_phase)
            live_act = act
            if atype == "deck_trash":
                # DeckBox.TileViews is sorted by Unity UI and does NOT share meta.heroDeck indices!
                dv_cards = (state.get("screenData") or {}).get("cards") or []
                matched_idx: int | None = None
                if target_trash_id:
                    for c_ent in dv_cards:
                        if (
                            isinstance(c_ent, dict)
                            and c_ent.get("canTrash", False)
                            and isinstance(c_ent.get("tile"), dict)
                            and str(c_ent["tile"].get("id") or "") == target_trash_id
                        ):
                            matched_idx = int(c_ent["index"])
                            break
                if matched_idx is not None:
                    live_act = {"type": "deck_trash", "index": matched_idx}
                else:
                    live_act = None
            if live_act is not None:
                state = _send_live_action(client, state, live_act, seed, steps)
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
                    legal_types = {a.get("type") for a in (state.get("legalActions") or [])}
                    follow = (
                        {"type": "discard_tile"}
                        if "discard_tile" in legal_types
                        else ({"type": "cancel_select"} if "cancel_select" in legal_types else {"type": "acquire_tile"})
                    )
                    state = _send_live_action(client, state, follow, seed, steps)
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
                    legal_types = {a.get("type") for a in (state.get("legalActions") or [])}
                    if "acquire_tile" in legal_types:
                        follow = {"type": "acquire_tile"}
                        last_acquire_board_slot = slot
                    elif "cancel_select" in legal_types:
                        follow = {"type": "cancel_select"}
                        live_cancelled_battle_slots.add(slot)
                    else:
                        follow = {"type": "discard_tile"}
                    state = _send_live_action(client, state, follow, seed, steps)
                    if state.get("phase") == "BoardTileAcquireOrDiscard":
                        state = _wait_until_phase_leaves(client, "BoardTileAcquireOrDiscard", timeout=5.0)
                if is_mon is False and slot not in live_cancelled_battle_slots and state.get("phase") != "ReplaceBeltTile":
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
                    live_reversible_steps += 1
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
            elif p == "ReplaceBeltTile" and atype == "cancel_replace":
                if 0 <= last_acquire_board_slot < 9:
                    live_cancelled_battle_slots.add(last_acquire_board_slot)
                live_reversible_steps += 1
            elif p == "ReplaceBeltTile" and atype == "replace_belt":
                live_cancelled_battle_slots.clear()
                live_recent_toggle_states.clear()
                live_reversible_steps = 0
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
    ap.add_argument("--hero", default=None, choices=["warrior", "mage"], help="Hero class (auto-detected from ckpt if omitted)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--prestige", type=int, default=9)
    ap.add_argument("--hero-level", type=int, default=5)
    ap.add_argument("--unmute", action="store_true", help="Do not mute game audio (muted by default)")
    ap.add_argument("--climb-from", type=int, default=None, help="Start Prestige for live climb mode (e.g. 1)")
    ap.add_argument("--climb-to", type=int, default=None, help="Target Prestige to beat in climb mode (e.g. 5)")
    ap.add_argument("--climb-seed-base", type=int, default=91000, help="Base seed for fresh climb attempts")
    ap.add_argument("--max-attempts-per-level", type=int, default=15)
    ap.add_argument("--keep-save", action="store_true", help="Keep updated game save instead of restoring backup")
    ap.add_argument("--mcts-sims", type=int, default=32, help="IS-MCTS simulations per in-dungeon decision (0=greedy)")
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--time-scale", type=float, default=8.0)
    args = ap.parse_args()

    torch.set_num_threads(4)
    catalog = Catalog.load()
    vocab = get_default_vocab()
    model, ckpt_meta = load_model(args.ckpt, device="cpu")
    hero_class = args.hero or (ckpt_meta.get("args") or {}).get("hero", "warrior")

    backup_path = backup_save_dir()
    results = []
    try:
        with launch_headless_game(
            str(REPO_ROOT / "logs" / "krumit_play_live.log"),
            mute=(not args.unmute),
        ):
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
                        try:
                            r = run_live_seed(
                                client,
                                model,
                                catalog,
                                vocab,
                                seed=seed,
                                max_steps=args.max_steps,
                                hero=hero_class,
                                prestige=p_lvl,
                                hero_level=args.hero_level,
                                finish_screens=True,
                                mcts_sims=args.mcts_sims,
                            )
                        except Exception as exc:
                            print(f"[CLIMB P{p_lvl} attempt={attempt} seed={seed}] ERROR (retrying next seed): {exc}", flush=True)
                            continue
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
                        hero=hero_class,
                        prestige=args.prestige,
                        hero_level=args.hero_level,
                        finish_screens=args.keep_save,
                        mcts_sims=args.mcts_sims,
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
