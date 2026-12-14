"""Masked fixed-action Gymnasium-style RL environment wrapper for KrumitSimulator."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rl.battle_calc import (
    calc_board_monster_projections,
    calc_board_monster_projections_from_dict,
    calc_flee_vs_stay_preview,
)
from sim.effects import (
    bonus_health_on_acquire,
    buff_can_attack,
    can_activate_belt_tile,
    can_tile_be_selected_on_board,
    create_tile,
    get_tile_block_added,
    has_active_confirm_button,
    is_hero_quick,
    is_monster_attack_piercing,
    will_parry_trigger,
)
from sim.engine import KrumitSimulator
from sim.models import Catalog
from rl.vocab import Vocab, get_default_vocab

NUM_ACTIONS = 105

DECISION_PHASES: Tuple[str, ...] = (
    "ActiveDungeonBoard",
    "BoardTileAcquireOrDiscard",
    "ReplaceBeltTile",
    "BoardTargeting",
    "BoardBeltConfirm",
    "ActiveBattle",
    "MintBoxReward",
    "CardDraft",
    "PerkSelection",
    "BetweenDungeonHub",
    "Shop",
    "DeckView",
    "RunOverVictory",
    "RunOverDefeat",
)
_PHASE_TO_IDX: Dict[str, int] = {p: i for i, p in enumerate(DECISION_PHASES)}

TILE_TYPES: Tuple[str, ...] = ("Monster", "Item", "Ability", "Minion")
_TILE_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(TILE_TYPES)}

ITEM_TYPES: Tuple[str, ...] = ("Attack", "Armor", "Ranged", "Potion", "Trap", "Other")
_ITEM_TYPE_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(ITEM_TYPES)}

HERO_BUFF_KEYS: Tuple[str, ...] = (
    "Poison",
    "Burn",
    "Bleed",
    "Wounded",
    "Disarm",
    "Vulnerable",
    "Regenerate",
    "StealthBuff",
    "TempBlockBuff",
    "IronSkinBuff",
    "BlockBuff",
    "FrenzyBuff",
    "Rage",
    "Berserk",
)

_BINARY_BUFFS = {
    "Regenerate",
    "StealthBuff",
    "IronSkinBuff",
    "BlockBuff",
    "Wounded",
    "Disarm",
    "ScaredyCat",
}

_DISMISS_MODAL_PHASES = {
    "NotesPopup",
    "BossIntro",
    "PrestigeUnlocked",
    "TutorialPrompt",
    "VictoryCutsceneDialog",
    "IntroAnimation",
    "InspectTile",
}


def _encode_buff_value(buff_id: str, level: int) -> float:
    if buff_id == "TempBlockBuff":
        return float(level) / 10.0
    if buff_id in _BINARY_BUFFS:
        return 1.0
    return float(max(0, level) + 1) / 5.0


def _action_to_id(action: Dict[str, Any]) -> Optional[int]:
    atype = action.get("type")
    if atype == "select_board":
        slot = int(action["slot"])
        return slot if 0 <= slot < 9 else None
    if atype == "acquire_tile":
        return 9
    if atype == "discard_tile":
        return 10
    if atype == "cancel_tile":
        return 11
    if atype == "replace_belt":
        slot = int(action["slot"])
        return 12 + slot if 0 <= slot < 4 else None
    if atype == "cancel_replace":
        return 16
    if atype == "toggle_belt":
        slot = int(action["slot"])
        return 17 + slot if 0 <= slot < 4 else None
    if atype == "confirm_belt":
        slot = int(action["slot"])
        return 21 + slot if 0 <= slot < 4 else None
    if atype == "cancel_belt_confirm":
        slot = int(action["slot"])
        return 25 + slot if 0 <= slot < 4 else None
    if atype == "target_board":
        slot = int(action["slot"])
        return 29 + slot if 0 <= slot < 9 else None
    if atype == "target_belt":
        slot = int(action["slot"])
        return 38 + slot if 0 <= slot < 4 else None
    if atype == "cancel_target":
        return 42
    if atype == "attack":
        return 43
    if atype == "cancel_battle":
        return 44
    if atype == "flee_battle":
        return 45
    if atype in ("pick_treasure", "pick_draft"):
        idx = int(action["index"])
        return 46 + idx if 0 <= idx < 3 else None
    if atype in ("skip_treasure", "skip_draft"):
        return 49
    if atype == "pick_perk":
        idx = int(action["index"])
        return 50 + idx if 0 <= idx < 4 else None
    if atype == "skip_perk":
        return 54
    if atype == "shop_buy":
        idx = int(action["index"])
        return 55 + idx if 0 <= idx < 6 else None
    if atype == "shop_reroll":
        return 61
    if atype in ("open_shop", "close_shop"):
        return 62
    if atype in ("open_deck", "close_deck"):
        return 63
    if atype == "continue_journey":
        return 64
    if atype == "deck_trash":
        idx = int(action["index"])
        return 65 + idx if 0 <= idx < 31 else None
    if atype == "discard_board":
        slot = int(action["slot"])
        return 96 + slot if 0 <= slot < 9 else None
    return None


def decode_action_id(
    action_idx: int,
    phase: Optional[str] = None,
    cancel_target_slot: int = 0,
) -> Dict[str, Any]:
    """Decode fixed action ID [0..104] into a simulator/bridge action dict."""
    a = int(action_idx)
    if 0 <= a <= 8:
        return {"type": "select_board", "slot": a}
    if a == 9:
        return {"type": "acquire_tile"}
    if a == 10:
        return {"type": "discard_tile"}
    if a == 11:
        return {"type": "cancel_tile"}
    if 12 <= a <= 15:
        return {"type": "replace_belt", "slot": a - 12}
    if a == 16:
        return {"type": "cancel_replace"}
    if 17 <= a <= 20:
        return {"type": "toggle_belt", "slot": a - 17}
    if 21 <= a <= 24:
        return {"type": "confirm_belt", "slot": a - 21}
    if 25 <= a <= 28:
        return {"type": "cancel_belt_confirm", "slot": a - 25}
    if 29 <= a <= 37:
        return {"type": "target_board", "slot": a - 29}
    if 38 <= a <= 41:
        return {"type": "target_belt", "slot": a - 38}
    if a == 42:
        return {"type": "cancel_target", "slot": int(cancel_target_slot)}
    if a == 43:
        return {"type": "attack"}
    if a == 44:
        return {"type": "cancel_battle"}
    if a == 45:
        return {"type": "flee_battle"}
    if 46 <= a <= 48:
        atype = "pick_draft" if phase == "CardDraft" else "pick_treasure"
        return {"type": atype, "index": a - 46}
    if a == 49:
        return {"type": "skip_draft" if phase == "CardDraft" else "skip_treasure"}
    if 50 <= a <= 53:
        return {"type": "pick_perk", "index": a - 50}
    if a == 54:
        return {"type": "skip_perk"}
    if 55 <= a <= 60:
        return {"type": "shop_buy", "index": a - 55}
    if a == 61:
        return {"type": "shop_reroll"}
    if a == 62:
        return {"type": "close_shop" if phase == "Shop" else "open_shop"}
    if a == 63:
        return {"type": "close_deck" if phase == "DeckView" else "open_deck"}
    if a == 64:
        return {"type": "continue_journey"}
    if 65 <= a <= 95:
        return {"type": "deck_trash", "index": a - 65}
    if 96 <= a <= 104:
        return {"type": "discard_board", "slot": a - 96}
    raise ValueError(f"Invalid action index: {action_idx}")


_CARD_UI_FLAGS_CACHE: Dict[int, Dict[str, Tuple[bool, int, bool, int, int]]] = {}


def _get_card_ui_flags(catalog: Catalog) -> Dict[str, Tuple[bool, int, bool, int, int]]:
    """Cache (requires_confirmation, health_cost_confirmation, requires_target, hp_bonus_acquire, heal_amt)."""
    cid_key = id(catalog)
    cached = _CARD_UI_FLAGS_CACHE.get(cid_key)
    if cached is not None:
        return cached
    out: Dict[str, Tuple[bool, int, bool, int, int]] = {}
    for tid in catalog.cards_by_id:
        t = create_tile(tid, catalog, "")
        out[tid] = (
            bool(t.requires_confirmation),
            int(t.health_cost_confirmation),
            bool(t.requires_target),
            int(t.health_bonus_on_acquire),
            int(t.heal_amount),
        )
    _CARD_UI_FLAGS_CACHE[cid_key] = out
    return out


def _find_clearable_conflicts_on_board(sim: KrumitSimulator, slot: int) -> Optional[List[int]]:
    """Return minimal non-confirm/non-target selected slots to clear before activating `slot` on board.

    Returns `[]` if `slot` is already activatable, `[s1, ...]` if clearing those slots
    makes `slot` activatable, or `None` if `slot` cannot be activated on `ActiveDungeonBoard`.
    """
    d = sim.dungeon
    if d is None or not (0 <= slot < 4):
        return None
    tile = d.belt.tiles[slot]
    if tile is None:
        return None
    if can_activate_belt_tile(tile, sim):
        return []

    cand_clear = [
        s
        for s in d.belt.selected_slots
        if s != slot
        and (bt := d.belt.tiles[s]) is not None
        and not bt.requires_target
        and not bt.requires_confirmation
        and bt.health_cost_confirmation == 0
    ]
    if not cand_clear:
        return None

    orig_sel = list(d.belt.selected_slots)
    try:
        chosen_clear: List[int] = []
        for cs in reversed(cand_clear):
            chosen_clear.append(cs)
            d.belt.selected_slots = [s for s in orig_sel if s not in chosen_clear]
            if can_activate_belt_tile(tile, sim):
                return chosen_clear
        return None
    finally:
        d.belt.selected_slots = orig_sel


def _infer_selected_board_slot(state: Dict[str, Any], dungeon: Optional[Dict[str, Any]]) -> int:
    if dungeon is None:
        return -1
    battle = dungeon.get("battle")
    if battle is not None and battle.get("monsterSlot") is not None:
        slot = int(battle["monsterSlot"])
        if 0 <= slot < 9:
            return slot
    phase = state.get("phase")
    screen = state.get("screenData") or {}
    target_tile = None
    if phase == "BoardTileAcquireOrDiscard":
        target_tile = screen.get("tile")
    elif phase == "ReplaceBeltTile":
        target_tile = screen.get("acquiredTile")
    if target_tile is not None:
        t_guid = target_tile.get("guid")
        t_id = target_tile.get("id")
        board = dungeon.get("board") or []
        for i, entry in enumerate(board[:9]):
            if entry is None:
                continue
            bt = entry.get("tile") or {}
            if t_guid and bt.get("guid") == t_guid:
                return i
        for i, entry in enumerate(board[:9]):
            if entry is None:
                continue
            bt = entry.get("tile") or {}
            if t_id and bt.get("id") == t_id:
                return i
    return -1


def _fallback_battle_preview(
    dungeon: Dict[str, Any],
    perks: List[Dict[str, Any]],
) -> Tuple[float, float, float, float, float, float, float]:
    """Compute approximate battle preview from serialized state dict alone (used for KrumitBridge)."""
    battle = dungeon.get("battle")
    hero = dungeon.get("hero") or {}
    if battle is None:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    mon = battle.get("monster") or {}
    hero_hp = int(hero.get("hp", 0))
    hero_atk = int(hero.get("attack", 0))
    hero_blk = int(hero.get("block", 0))
    hero_piercing = bool(hero.get("hasPiercingAttack", False))
    hero_quick = bool(hero.get("isQuick", False))
    hero_thorns = int(hero.get("thorns", 0))
    hero_self_dmg = int(hero.get("selfDamageAfterAttacking", 0))

    belt_slots = (dungeon.get("belt") or {}).get("slots") or []
    for bs in belt_slots:
        if bs is not None and bs.get("isSelected"):
            bt = bs.get("tile") or {}
            hero_atk += int(bt.get("damageAmount", 0))

    mon_hp = int(mon.get("hp", 0))
    mon_blk = int(mon.get("block", 0))
    mon_arm = int(mon.get("armor", 0))
    can_atk = bool(mon.get("canAttack", True))
    cur_atk = mon.get("currentAttack")
    mon_quick = bool(cur_atk is not None and can_atk and cur_atk.get("isQuick", False))
    mon_dmg = int(cur_atk.get("modifiedDamage", 0)) if (cur_atk is not None and can_atk) else 0
    mon_piercing = bool(cur_atk is not None and cur_atk.get("isPiercing", False))
    mon_heal = int(cur_atk.get("healing", 0)) if (cur_atk is not None and can_atk) else 0

    hero_dmg_to_mon = max(0, hero_atk)
    if not hero_piercing:
        hero_dmg_to_mon = max(0, hero_dmg_to_mon - mon_blk - mon_arm)

    mon_dmg_to_hero = max(0, mon_dmg)
    if not mon_piercing:
        mon_dmg_to_hero = max(0, mon_dmg_to_hero - int(math.ceil(hero_blk)))

    perk_ids = {p.get("id") for p in perks}
    will_parry = float(
        (not ("Cautious" in perk_ids))
        and (not mon_piercing)
        and (mon_dmg > 0)
        and (mon_dmg_to_hero == 0)
        and (hero_blk > 0)
    )

    hero_first = not (mon_quick and not hero_quick)
    pred_h = hero_hp
    pred_m = mon_hp

    if hero_first:
        pred_m = max(0, pred_m - hero_dmg_to_mon)
        pred_h = max(0, pred_h - hero_self_dmg)
        if pred_h > 0 and pred_m > 0 and can_atk:
            pred_h = max(0, pred_h - mon_dmg_to_hero)
            if pred_h > 0:
                pred_m = min(int(mon.get("maxHp", pred_m)), pred_m + mon_heal)
                if mon_dmg > 0 and hero_thorns > 0:
                    pred_m = max(0, pred_m - hero_thorns)
    else:
        if can_atk:
            pred_h = max(0, pred_h - mon_dmg_to_hero)
            if pred_h > 0:
                pred_m = min(int(mon.get("maxHp", pred_m)), pred_m + mon_heal)
                if mon_dmg > 0 and hero_thorns > 0:
                    pred_m = max(0, pred_m - hero_thorns)
        if pred_h > 0 and pred_m > 0:
            pred_m = max(0, pred_m - hero_dmg_to_mon)
            pred_h = max(0, pred_h - hero_self_dmg)

    return (
        float(pred_h) / 20.0,
        float(pred_m) / 100.0,
        1.0 if pred_h <= 0 else 0.0,
        1.0 if pred_m <= 0 else 0.0,
        will_parry,
        1.0 if hero_quick else 0.0,
        1.0 if mon_quick else 0.0,
    )


def _encode_tile_offer_feats(
    tile_dict: Dict[str, Any],
    catalog: Catalog,
    cost_val: float,
    affordable: float,
    gold_cost: float,
) -> np.ndarray:
    feats = np.zeros(20, dtype=np.float32)
    tt = tile_dict.get("tileType")
    if tt == "Item":
        feats[0] = 1.0
    elif tt == "Ability":
        feats[1] = 1.0
    else:
        feats[2] = 1.0
    it = tile_dict.get("itemType")
    if it in _ITEM_TYPE_TO_IDX:
        feats[3 + _ITEM_TYPE_TO_IDX[it]] = 1.0
    feats[9] = cost_val
    feats[10] = affordable
    feats[11] = gold_cost / 10.0

    tid = tile_dict.get("id") or ""
    cdef = catalog.cards_by_id.get(tid, {})
    feats[12] = float(tile_dict.get("damageAmount", cdef.get("damageAmount", 0))) / 10.0
    feats[13] = float(tile_dict.get("blockAdded", cdef.get("blockAdded", 0))) / 10.0
    feats[14] = float(tile_dict.get("maxDurability", cdef.get("maxDurability", 0))) / 5.0
    feats[15] = 1.0 if tile_dict.get("isPiercing", cdef.get("isPiercing", False)) else 0.0
    feats[16] = 1.0 if tile_dict.get("requiresTarget", cdef.get("requiresTarget", False)) else 0.0
    feats[17] = 1.0 if tile_dict.get("skipInventory", cdef.get("skipInventory", False)) else 0.0
    feats[18] = 1.0 if tile_dict.get("canUseOutOfBattle", cdef.get("canUseOutOfBattle", False)) else 0.0
    feats[19] = float(catalog.card_pools.entry_for_tile_id(tid).rarity) / 2.0
    return feats


def encode_state_dict(
    state: Dict[str, Any],
    catalog: Catalog,
    vocab: Vocab,
    dungeon_deck_ids: Optional[List[str]] = None,
    battle_preview: Optional[Dict[str, float]] = None,
    selected_board_slot: Optional[int] = None,
    extra_global: Optional[Dict[str, float]] = None,
    hub_shop_items: Optional[List[Optional[Dict[str, Any]]]] = None,
    unified_hub: bool = False,
    belt_toggle_previews: Optional[np.ndarray] = None,
    next_tile: Optional[Dict[str, Any]] = None,
    remaining_deck_summary: Optional[Dict[str, float]] = None,
    battle_projections: Optional[Dict[int, Dict[str, float]]] = None,
    unified_board: bool = False,
    flee_preview: Optional[Dict[str, float]] = None,
    acquirable_board_slots: Optional[List[bool]] = None,
    unified_belt_mask_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """Encode a simulator or KrumitBridge state JSON dict into fixed-shape RL tensors."""
    phase = state.get("phase") or ""
    meta = state.get("meta") or {}
    dungeon = state.get("dungeon")
    screen = state.get("screenData") or {}

    # -------------------------------------------------------------------------
    # Global features (96,)
    # -------------------------------------------------------------------------
    g = np.zeros(96, dtype=np.float32)
    if phase in _PHASE_TO_IDX:
        g[_PHASE_TO_IDX[phase]] = 1.0

    dungeon_idx = int(meta.get("currentDungeonIndex", 0))
    dungeons_completed = int(meta.get("dungeonsCompleted", 0))
    cur_did = meta.get("currentDungeonId")
    cur_ddef = catalog.dungeons_by_id.get(cur_did) if cur_did else None
    gems = int(meta.get("gems", 0))
    deck_count = int(meta.get("deckCount", 0))
    max_deck_size = int(meta.get("maxDeckSize", 0))
    is_deck_valid = 1.0 if meta.get("isDeckValid", False) else 0.0
    reroll_cost = int(meta.get("rerollCost", 5))
    prestige_level = int(meta.get("prestigeLevel", 0))
    perks_list = meta.get("perks") or []
    hero_deck_list = meta.get("heroDeck") or []
    curse_count = sum(1 for c in hero_deck_list if c.get("isCurse"))

    g[14] = float(dungeon_idx) / 8.0
    g[15] = float(dungeons_completed) / 8.0

    hero_hp = 0
    hero_max_hp = 0
    hero_attack = 0
    hero_block = 0
    hero_thorns = 0
    gold = 0
    dungeon_deck_count = 0
    monsters_remaining = 0
    in_battle = 0.0
    has_attacked = 0.0
    hero_has_piercing = 0.0
    hero_self_dmg = 0.0
    queued_tiles_count = 0.0
    battle_monster_slot = -1
    hero_buffs: Dict[str, int] = {}

    if selected_board_slot is None:
        selected_board_slot = _infer_selected_board_slot(state, dungeon)

    if dungeon is not None:
        hero = dungeon.get("hero") or {}
        hero_hp = int(hero.get("hp", 0))
        hero_max_hp = int(hero.get("maxHp", 0))
        hero_attack = int(hero.get("attack", 0))
        hero_block = int(hero.get("block", 0))
        hero_thorns = int(hero.get("thorns", 0))
        hero_has_piercing = 1.0 if hero.get("hasPiercingAttack", False) else 0.0
        hero_self_dmg = float(hero.get("selfDamageAfterAttacking", 0))
        for b in hero.get("buffs") or []:
            hero_buffs[b["id"]] = int(b.get("level", 0))

        gold = int(dungeon.get("gold", 0))
        dungeon_deck_count = int(dungeon.get("dungeonDeckCount", 0))
        queued_tiles_count = float(dungeon.get("queuedTilesCount", 0))

        board_entries = dungeon.get("board") or []
        for entry in board_entries:
            if entry is not None:
                bt = entry.get("tile") or {}
                if bt.get("tileType") == "Monster" or bt.get("monster") is not None:
                    monsters_remaining += 1
        if dungeon_deck_ids is not None:
            for tid in dungeon_deck_ids:
                if tid in catalog.monsters_by_id:
                    monsters_remaining += 1

        battle = dungeon.get("battle")
        if battle is not None:
            in_battle = 1.0
            has_attacked = 1.0 if battle.get("hasHeroAttackedAtLeastOnce", False) else 0.0
            if battle.get("monsterSlot") is not None:
                battle_monster_slot = int(battle["monsterSlot"])
    elif cur_ddef is not None:
        monsters_remaining = int(sum((cur_ddef.get("monsters") or {}).values()))

    g[16] = float(hero_hp) / float(max(1, hero_max_hp)) if hero_max_hp > 0 else 0.0
    g[17] = float(hero_hp) / 20.0
    g[18] = float(hero_max_hp) / 20.0
    g[19] = float(hero_attack) / 15.0
    g[20] = float(hero_block) / 15.0
    g[21] = float(hero_thorns) / 5.0
    g[22] = float(gold) / 20.0
    g[23] = float(gems) / 100.0
    g[24] = float(deck_count) / 30.0
    g[25] = float(max_deck_size) / 30.0
    g[26] = is_deck_valid
    g[27] = float(dungeon_deck_count) / 40.0
    g[28] = float(monsters_remaining) / 25.0
    g[29] = float(reroll_cost) / 15.0
    g[30] = in_battle
    g[31] = has_attacked

    if dungeon is not None and dungeon.get("battle") is not None:
        if battle_preview is not None:
            g[32] = battle_preview["predicted_hero_hp"] / 20.0
            g[33] = battle_preview["predicted_monster_hp"] / 100.0
            g[34] = battle_preview["predicted_hero_dies"]
            g[35] = battle_preview["predicted_monster_dies"]
            g[36] = battle_preview["will_parry"]
            g[37] = battle_preview["hero_is_quick"]
            g[38] = battle_preview["monster_is_quick"]
        else:
            p_h, p_m, h_dies, m_dies, parry, h_q, m_q = _fallback_battle_preview(dungeon, perks_list)
            g[32] = p_h
            g[33] = p_m
            g[34] = h_dies
            g[35] = m_dies
            g[36] = parry
            g[37] = h_q
            g[38] = m_q

    g[39] = float(selected_board_slot) / 9.0 if selected_board_slot >= 0 else -1.0

    for idx, bkey in enumerate(HERO_BUFF_KEYS):
        if bkey in hero_buffs:
            g[40 + idx] = _encode_buff_value(bkey, hero_buffs[bkey])

    if "ScaredyCat" in hero_buffs:
        g[54] = _encode_buff_value("ScaredyCat", hero_buffs["ScaredyCat"])
    if "Resilient" in hero_buffs:
        g[55] = _encode_buff_value("Resilient", hero_buffs["Resilient"])
    g[56] = hero_has_piercing
    g[57] = hero_self_dmg / 5.0
    g[58] = queued_tiles_count / 10.0
    g[59] = float(battle_monster_slot) / 9.0 if battle_monster_slot >= 0 else -1.0
    g[60] = 1.0 if selected_board_slot >= 0 else 0.0
    g[61] = float(len(hero_deck_list)) / 30.0
    g[62] = float(prestige_level) / 9.0
    g[63] = 1.0 if dungeon is not None else 0.0
    g[64] = float(curse_count) / 10.0
    g[65] = 1.0 if (curse_count > 0 and gems >= 30) else 0.0
    g[66] = 1.0 if gems >= (20 if prestige_level >= 2 else 15) else 0.0
    g[67] = 1.0 if gems >= reroll_cost else 0.0
    g[68] = 1.0 if (max_deck_size > 0 and deck_count >= max_deck_size) else 0.0
    g[69] = float(max(0, deck_count - max_deck_size)) / 5.0
    g[70] = 1.0 if (cur_ddef is not None and cur_ddef.get("hasBoss", False)) else 0.0
    g[71] = float(meta.get("shopRerolls", 0)) / 5.0
    if extra_global is not None and "salamander_available" in extra_global:
        g[72] = float(extra_global["salamander_available"])
    else:
        has_sal = any(p.get("id") == "Salamander" for p in perks_list)
        g[72] = 1.0 if (dungeon is not None and has_sal and "Regenerate" not in hero_buffs) else 0.0
    g[73] = 1.0 if "Deathwish" in hero_buffs else 0.0
    g[74] = (
        float(battle_preview.get("predicted_hero_gains_regen", 0.0))
        if (dungeon is not None and dungeon.get("battle") is not None and battle_preview is not None)
        else 0.0
    )
    g[75] = (
        1.0
        if phase in ("MintBoxReward", "CardDraft", "PerkSelection", "BetweenDungeonHub", "Shop", "DeckView")
        else 0.0
    )

    if remaining_deck_summary is not None:
        g[76] = float(remaining_deck_summary.get("rem_armor_block", 0.0)) / 30.0
        g[77] = float(remaining_deck_summary.get("rem_heal", 0.0)) / 20.0
        g[78] = float(remaining_deck_summary.get("rem_hazards", 0.0)) / 10.0
        g[79] = float(remaining_deck_summary.get("rem_mon_hp", 0.0)) / 150.0
        g[80] = float(remaining_deck_summary.get("rem_mon_frac", 0.0))
        g[81] = float(remaining_deck_summary.get("rem_item_frac", 0.0))
        g[82] = float(remaining_deck_summary.get("boss_in_deck", 0.0))
        g[83] = float(remaining_deck_summary.get("boss_on_board", 0.0))
        g[84] = float(remaining_deck_summary.get("cardoso_needs_toxic_blood", 0.0))
        g[85] = float(remaining_deck_summary.get("holding_toxic_blood", 0.0))
        g[86] = float(remaining_deck_summary.get("doom_in_belt", 0.0)) / 4.0
        g[87] = float(remaining_deck_summary.get("perfect_storm_on_board", 0.0))
        g[94] = min(20.0, float(remaining_deck_summary.get("unused_items_total", 0.0))) / 20.0
        g[95] = min(20.0, float(remaining_deck_summary.get("monsters_remaining_total", monsters_remaining))) / 20.0
    elif dungeon is not None:
        deck_id_list: List[str] = []
        if dungeon_deck_ids is not None:
            deck_id_list = [str(tid) for tid in dungeon_deck_ids]
        elif isinstance(dungeon.get("dungeonDeck"), list):
            for c_obj in dungeon["dungeonDeck"]:
                deck_id_list.append(str(c_obj.get("id") if isinstance(c_obj, dict) else c_obj))
        rem_blk = 0.0
        rem_hl = 0.0
        rem_hz = 0.0
        rem_mhp = 0.0
        n_mon_d = 0
        n_item_d = 0
        boss_d = 0.0
        cardoso_d = False
        for tid in deck_id_list:
            if tid in catalog.monsters_by_id:
                n_mon_d += 1
                mdef = catalog.monsters_by_id[tid]
                rem_mhp += float(mdef.get("health") or mdef.get("maxHealth") or 0)
                if mdef.get("isBoss", False):
                    boss_d = 1.0
                if tid == "Cardoso":
                    cardoso_d = True
            else:
                cdef_d = catalog.cards_by_id.get(tid, {})
                is_hz = bool(cdef_d.get("isCurse", False)) or tid in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
                if is_hz:
                    rem_hz += 1.0
                else:
                    n_item_d += 1
                    blk_d = float(cdef_d.get("blockAdded", 0))
                    dur_d = max(1, int(cdef_d.get("maxDurability", 1)))
                    if blk_d > 0:
                        rem_blk += blk_d * dur_d
                    if tid == "BlessingOfHealth":
                        rem_hl += 4.0
                    else:
                        rem_hl += float(max(0, int(cdef_d.get("healAmount", 0)) + max(0, int(cdef_d.get("healthBonusOnAcquire", 0)))))
        n_tot_d = max(1, len(deck_id_list))
        belt_fb = (dungeon.get("belt") or {}).get("slots") or []
        hold_tb_fb = any(((bs or {}).get("tile") or {}).get("id") == "ToxicBlood" for bs in belt_fb)
        doom_fb = sum(1 for bs in belt_fb if ((bs or {}).get("tile") or {}).get("id") == "Doom")
        board_fb = dungeon.get("board") or []
        boss_b_fb = any(bool((((ent or {}).get("tile") or {}).get("monster") or {}).get("isBoss", False)) for ent in board_fb)
        cardoso_b_fb = any((((ent or {}).get("tile") or {}).get("id") == "Cardoso") for ent in board_fb)
        pstorm_b_fb = any((((ent or {}).get("tile") or {}).get("id") == "PerfectStorm") for ent in board_fb)
        board_mon_fb = sum(
            1 for ent in board_fb if ent is not None and ((ent.get("tile") or {}).get("monster") is not None)
        )
        board_useful_fb = sum(
            1
            for ent in board_fb
            if ent is not None
            and (ent.get("tile") or {}).get("monster") is None
            and not bool((ent.get("tile") or {}).get("isCurse", False))
            and ((ent.get("tile") or {}).get("id") or "") not in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
        )
        belt_useful_fb = sum(
            1
            for bs in belt_fb
            if bs is not None
            and not bool((bs.get("tile") or {}).get("isCurse", False))
            and ((bs.get("tile") or {}).get("id") or "") not in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
        )
        g[76] = rem_blk / 30.0
        g[77] = rem_hl / 20.0
        g[78] = rem_hz / 10.0
        g[79] = rem_mhp / 150.0
        g[80] = float(n_mon_d) / float(n_tot_d)
        g[81] = float(n_item_d) / float(n_tot_d)
        g[82] = boss_d
        g[83] = 1.0 if boss_b_fb else 0.0
        g[84] = 1.0 if ((cardoso_d or cardoso_b_fb) and not hold_tb_fb) else 0.0
        g[85] = 1.0 if hold_tb_fb else 0.0
        g[86] = float(doom_fb) / 4.0
        g[87] = 1.0 if pstorm_b_fb else 0.0
        g[94] = min(20.0, float(n_item_d + board_useful_fb + belt_useful_fb)) / 20.0
        g[95] = min(20.0, float(n_mon_d + board_mon_fb)) / 20.0

    if flee_preview is not None and dungeon is not None and dungeon.get("battle") is not None:
        g[88] = min(20.0, float(flee_preview.get("flee_hp_loss", 0.0))) / 20.0
        g[89] = float(flee_preview.get("flee_is_lethal", 0.0))
        g[90] = float(flee_preview.get("flee_is_free", 0.0))
        g[91] = max(-1.0, min(1.0, float(flee_preview.get("flee_reenter_hp_saving", 0.0))))
        g[92] = min(4.0, float(flee_preview.get("flee_resets_count", 0.0))) / 4.0
        g[93] = float(flee_preview.get("flee_can_buy_board_help", 0.0))

    # -------------------------------------------------------------------------
    # Dungeon ID (scalar int64) and remaining Journey IDs (9,)
    # -------------------------------------------------------------------------
    dungeon_id = np.array(vocab.encode_dungeon(cur_did), dtype=np.int64)
    journey_ids = np.zeros(9, dtype=np.int64)
    for loop_idx, entry in enumerate(meta.get("journey") or []):
        if isinstance(entry, dict):
            idx = int(entry.get("index", loop_idx))
            if 0 <= idx < 9 and idx >= dungeon_idx and not entry.get("isCompleted", False):
                journey_ids[idx] = vocab.encode_dungeon(entry.get("id"))

    # -------------------------------------------------------------------------
    # Board (9,) and (9, 58), plus visible next tile (), (18,)
    # -------------------------------------------------------------------------
    board_ids = np.zeros(9, dtype=np.int64)
    board_feats = np.zeros((9, 58), dtype=np.float32)
    next_tile_id = np.array(0, dtype=np.int64)
    next_tile_feats = np.zeros(18, dtype=np.float32)

    if dungeon is not None:
        if battle_projections is None:
            battle_projections = calc_board_monster_projections_from_dict(state, catalog)
        special_effects = set(
            dungeon.get("specialEffects")
            or (cur_ddef.get("specialEffects", []) if cur_ddef is not None else [])
        )
        is_ghost_king_dungeon = ("GhostKingsCrypt" in special_effects) or (cur_did == "GhostKingsCrypt")
        coins_per_mon = int(catalog.constants["monsterNumbers"]["COINS_PER_MONSTER"])
        base_kill_gold = coins_per_mon + (1 if "BramblesArena" in special_effects else 0)
        board_entries = dungeon.get("board") or []
        unaffordable_costs: List[int] = []
        perfect_storm_on_board = False
        cococat_count_by_row = [0, 0, 0]
        col_non_empty_count = [0, 0, 0]
        for idx_b, entry in enumerate(board_entries[:9]):
            if entry is None:
                continue
            col_non_empty_count[idx_b % 3] += 1
            bt = entry.get("tile") or {}
            bt_id = bt.get("id") or ""
            if bt_id == "PerfectStorm":
                perfect_storm_on_board = True
            if bt_id == "Cococat" and bt.get("monster") is not None:
                cococat_count_by_row[idx_b // 3] += 1
            if bt.get("isAcquireable", False) and bt.get("monster") is None:
                gc = int(bt.get("goldCost", 0))
                if gc > gold:
                    unaffordable_costs.append(gc)

        belt_slots_pre = (dungeon.get("belt") or {}).get("slots") or []
        belt_dmg_bonus = 0
        holding_toxic_blood = False
        for bs in belt_slots_pre[:4]:
            if bs is None:
                continue
            bt = bs.get("tile") or {}
            if (bt.get("id") or "") == "ToxicBlood":
                holding_toxic_blood = True
            b_tt = bt.get("tileType")
            b_it = bt.get("itemType")
            b_dmg = int(bt.get("damageAmount", 0))
            if b_dmg > 0 and (
                (b_tt == "Item" and b_it in ("Attack", "Ranged"))
                or (b_tt == "Ability" and not bt.get("requiresTarget", False))
            ):
                belt_dmg_bonus += b_dmg

        cardoso_needs_toxic_blood = bool(g[84] > 0.5)
        nt_src = next_tile if next_tile is not None else dungeon.get("nextTile")
        has_next_tile = nt_src is not None
        if nt_src is not None:
            nt_id_str = nt_src.get("id") or ""
            next_tile_id = np.array(vocab.encode_tile(nt_id_str), dtype=np.int64)
            nt_tt = nt_src.get("tileType")
            if nt_tt in _TILE_TYPE_TO_IDX:
                next_tile_feats[_TILE_TYPE_TO_IDX[nt_tt]] = 1.0
            nt_it = nt_src.get("itemType")
            if nt_it in _ITEM_TYPE_TO_IDX:
                next_tile_feats[4 + _ITEM_TYPE_TO_IDX[nt_it]] = 1.0
            nt_mon = nt_src.get("monster")
            nt_gc = int(nt_src.get("goldCost", 0))
            cdef_nt = catalog.cards_by_id.get(nt_id_str, {})
            next_tile_feats[10] = float(nt_gc) / 10.0 if nt_mon is None else 0.0
            next_tile_feats[11] = 1.0 if (nt_mon is None and nt_src.get("isAcquireable", False) and gold >= nt_gc) else 0.0
            if nt_mon is not None:
                nt_cur_atk = nt_mon.get("currentAttack")
                nt_atk_dmg = int(nt_cur_atk.get("modifiedDamage", 0)) if nt_cur_atk is not None else 0
                next_tile_feats[12] = float(nt_mon.get("hp", 0)) / 50.0
                next_tile_feats[13] = float(nt_atk_dmg) / 20.0
                next_tile_feats[14] = float(nt_mon.get("armor", 0)) / 10.0
            else:
                next_tile_feats[12] = float(nt_src.get("blockAdded", 0)) / 10.0
                next_tile_feats[13] = float(nt_src.get("damageAmount", 0)) / 10.0
                next_tile_feats[14] = float(nt_src.get("healAmount", cdef_nt.get("healAmount", 0))) / 10.0
            nt_is_haz = bool(nt_src.get("isCurse", False)) or nt_id_str in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
            next_tile_feats[15] = 1.0 if nt_is_haz else 0.0
            nt_spec = str((nt_mon or {}).get("specialDescription") or nt_src.get("description") or "").lower()
            next_tile_feats[16] = 1.0 if (nt_id_str in ("Harpy", "Megaton", "PerfectStorm") or "reaches the bottom row" in nt_spec) else 0.0
            if is_ghost_king_dungeon:
                if bool(nt_src.get("isCurse", False)) or (nt_mon is not None and nt_id_str != "GhostKing"):
                    next_tile_feats[17] = 1.0
                elif nt_mon is None and not nt_is_haz:
                    next_tile_feats[17] = -1.0

        for i in range(min(9, len(board_entries))):
            entry = board_entries[i]
            if entry is None:
                continue
            tile = entry.get("tile") or {}
            tile_id = tile.get("id") or ""
            row_i = i // 3
            col_i = i % 3
            board_ids[i] = vocab.encode_tile(tile_id)
            bf = board_feats[i]

            drops_hazard_to_bottom = 0.0
            drops_hazard_dmg = 0
            if row_i == 2:
                rem_rows = [
                    rr for rr in (0, 1)
                    if (rr * 3 + col_i) < len(board_entries) and board_entries[rr * 3 + col_i] is not None
                ]
                if rem_rows:
                    above_tile = (board_entries[rem_rows[-1] * 3 + col_i] or {}).get("tile") or {}
                    above_id = above_tile.get("id") or ""
                    if above_id == "Megaton":
                        drops_hazard_to_bottom = 1.0
                        drops_hazard_dmg = 5
                    elif above_id == "Harpy":
                        drops_hazard_to_bottom = 1.0
                        drops_hazard_dmg = 2
            drops_lethal_hazard = 1.0 if (drops_hazard_dmg > 0 and hero_hp <= drops_hazard_dmg) else 0.0
            next_lands_bottom = 1.0 if (has_next_tile and col_non_empty_count[col_i] <= 1) else 0.0

            tt = tile.get("tileType")
            if tt in _TILE_TYPE_TO_IDX:
                bf[_TILE_TYPE_TO_IDX[tt]] = 1.0
            it = tile.get("itemType")
            if it in _ITEM_TYPE_TO_IDX:
                bf[4 + _ITEM_TYPE_TO_IDX[it]] = 1.0

            gold_cost = int(tile.get("goldCost", 0))
            is_acq = bool(tile.get("isAcquireable", False))
            bf[10] = float(gold_cost) / 10.0
            bf[11] = 1.0 if (is_acq and gold >= gold_cost) else 0.0
            bf[12] = 1.0 if tile.get("isSelectable", False) else 0.0
            bf[13] = 1.0 if tile.get("isDefended", False) else 0.0
            bf[14] = 1.0 if tile.get("isDiscardable", False) else 0.0
            bf[15] = 1.0 if is_acq else 0.0
            bf[16] = 1.0 if selected_board_slot == i else 0.0
            bf[17] = 1.0 if tile.get("isCurse", False) else 0.0
            bf[18] = 1.0 if tile.get("isBlessing", False) else 0.0

            mon = tile.get("monster")
            if mon is not None:
                m_hp = int(mon.get("hp", 0))
                m_arm = int(mon.get("armor", 0))
                m_blk = int(mon.get("block", 0))
                bf[19] = float(m_hp) / 50.0
                bf[20] = float(mon.get("maxHp", 0)) / 50.0
                bf[21] = float(m_arm) / 10.0
                bf[22] = float(m_blk) / 15.0
                cur_atk = mon.get("currentAttack")
                mon_atk_dmg = int(cur_atk.get("modifiedDamage", 0)) if cur_atk is not None else 0
                mon_pierce = bool(cur_atk.get("isPiercing", False)) if cur_atk is not None else False
                mon_quick = bool(mon.get("isQuick", False)) or bool(
                    cur_atk is not None and cur_atk.get("isQuick", False)
                )
                bf[23] = float(mon_atk_dmg) / 20.0
                bf[24] = 1.0 if mon_pierce else 0.0
                bf[25] = 1.0 if mon_quick else 0.0
                bf[26] = 1.0 if mon.get("canAttack", True) else 0.0

                m_buffs = {b["id"]: int(b.get("level", 0)) for b in (mon.get("buffs") or [])}
                dot_score = 0.0
                for dot_id in ("Poison", "Burn", "Bleed"):
                    if dot_id in m_buffs:
                        dot_score += float(max(0, m_buffs[dot_id]) + 1)
                if mon.get("isFrozen", False) or "Frozen" in m_buffs:
                    dot_score += 2.0
                if mon.get("isCorrupted", False) or "Corrupted" in m_buffs:
                    dot_score += 2.0
                bf[27] = dot_score / 10.0

                # AlphaDefect-style combat & economic consequence features [28..37]
                bf[28] = 1.0 if mon.get("isBoss", False) else 0.0
                bf[29] = 1.0 if mon.get("isElite", False) else 0.0
                bf[30] = (
                    1.0
                    if (
                        cur_atk is not None
                        and (
                            cur_atk.get("isPoisonous", False)
                            or cur_atk.get("isWounding", False)
                            or cur_atk.get("isDisarm", False)
                        )
                    )
                    else 0.0
                )
                bf[31] = (
                    float(
                        (int(cur_atk.get("healing", 0)) if cur_atk is not None else 0)
                        + (int(cur_atk.get("armor", 0)) if cur_atk is not None else 0)
                    )
                    / 10.0
                )
                eff_hero_hit = max(1, hero_attack - m_arm)
                hits_to_kill = math.ceil(max(0, m_hp + m_blk) / eff_hero_hit)
                m_can_atk = bool(mon.get("canAttack", True)) and not bool(
                    cur_atk is not None and cur_atk.get("isNoop", False)
                )
                spec_desc = str(mon.get("specialDescription") or "").lower()
                cant_equip_armor = ("can't equip armor" in spec_desc) or ("cant equip armor" in spec_desc)
                eff_block = 0 if (mon_pierce or cant_equip_armor) else hero_block
                eff_m_dmg = (
                    (mon_atk_dmg if mon_pierce else max(0, mon_atk_dmg - eff_block))
                    if m_can_atk
                    else 0
                )
                hp_cost_1ex = 0 if (hits_to_kill <= 1 and not mon_quick) else eff_m_dmg
                n_hits_taken = hits_to_kill if mon_quick else max(0, hits_to_kill - 1)
                est_total_hp_cost = eff_m_dmg * n_hits_taken
                can_1hit_belt = (
                    1.0 if (max(0, hero_attack + belt_dmg_bonus - m_arm) >= (m_hp + m_blk)) else 0.0
                )
                unlocks_item = (
                    1.0 if any(c <= gold + base_kill_gold for c in unaffordable_costs) else 0.0
                )
                proj = battle_projections.get(i) if battle_projections is not None else None
                bf[32] = min(10.0, float(hits_to_kill)) / 10.0
                bf[33] = min(15.0, float(hp_cost_1ex)) / 15.0
                bf[34] = (
                    min(20.0, float(proj["bare_hp_loss"])) / 20.0
                    if proj is not None
                    else min(20.0, float(est_total_hp_cost)) / 20.0
                )
                bf[35] = can_1hit_belt
                bf[36] = float(base_kill_gold) / 5.0
                bf[37] = unlocks_item

                # v7/v9 P0/P1 hazard & boss special flags [38..51]
                is_curse_tile = bool(tile.get("isCurse", False))
                bf[38] = 1.0 if (is_curse_tile and hero_hp <= 2) else 0.0
                bf[39] = float(max(0, hero_hp - 2) if is_curse_tile else hero_hp) / max(1.0, float(hero_max_hp))
                bf[40] = 1.0 if ("flying" in spec_desc or bool(mon.get("isFlying", False))) else 0.0
                bf[41] = 1.0 if ("stealth" in spec_desc or "Stealth" in m_buffs) else 0.0
                bf[42] = 1.0 if ("prevents you from attacking" in spec_desc) else 0.0
                bf[43] = float(row_i + 1) / 3.0 if ("reaches the bottom row" in spec_desc) else 0.0
                bf[44] = (
                    1.0
                    if (
                        "gains 1 armor whenever" in spec_desc
                        or "double damage while" in spec_desc
                        or "+1 attack this dungeon" in spec_desc
                    )
                    else 0.0
                )
                bf[45] = 0.0
                bf[46] = 1.0 if cant_equip_armor else 0.0
                bf[47] = drops_hazard_to_bottom
                bf[48] = drops_lethal_hazard
                bf[49] = next_lands_bottom
                bf[50] = 1.0 if (tile_id == "Cardoso" and not holding_toxic_blood) else 0.0
                bf[51] = 1.0 if (tile_id == "Cococat" or cococat_count_by_row[row_i] > 0) else 0.0
                if proj is not None:
                    bf[52] = min(20.0, float(proj["opt_hp_loss"])) / 20.0
                    bf[53] = min(8.0, float(proj["opt_dur_used"])) / 8.0
                    bf[54] = float(proj["opt_can_kill_safely"])
                    bf[55] = min(15.0, float(proj["next_atk_dmg"])) / 15.0
                    bf[56] = float(proj["next_atk_is_special"])
                    bf[57] = min(15.0, float(proj["after_next_atk_dmg"])) / 15.0
                else:
                    bf[52:58] = 0.0
            else:
                bf[19] = float(tile.get("durability", 0)) / 5.0
                bf[20] = float(tile.get("maxDurability", 0)) / 5.0
                bf[21] = 0.0
                bf[22] = float(tile.get("blockAdded", 0)) / 10.0
                bf[23] = float(tile.get("damageAmount", 0)) / 10.0
                bf[24] = 1.0 if tile.get("isPiercing", False) else 0.0
                bf[25] = 1.0 if (mon is None and tile.get("isBoss", False)) else 0.0
                bf[26] = 1.0 if tile.get("requiresTarget", False) else 0.0
                bf[27] = float(tile.get("rechargeCount", 0)) / 5.0
                bf[36] = 1.0 / 5.0 if tile.get("isDiscardable", False) else 0.0
                bf[37] = 1.0 if (is_acq and gold < gold_cost and (gold + 1) >= gold_cost) else 0.0

                is_curse_tile = bool(tile.get("isCurse", False))
                cdef_tile = catalog.cards_by_id.get(tile_id, {})
                hp_bonus = int(tile.get("healthBonusOnAcquire") or cdef_tile.get("healthBonusOnAcquire") or 0)
                heal_amt = int(tile.get("healAmount") or cdef_tile.get("healAmount") or 0)
                acquire_hp_loss = (
                    (2 if is_curse_tile else 0)
                    + (3 if tile_id == "Megaton" else 0)
                    + (2 if perfect_storm_on_board else 0)
                    + (2 * cococat_count_by_row[row_i])
                )
                eff_heal = 0 if holding_toxic_blood else max(0, hp_bonus + heal_amt)
                post_hp = min(hero_max_hp, max(0, hero_hp - acquire_hp_loss + eff_heal))
                bf[38] = 1.0 if (acquire_hp_loss > 0 and hero_hp <= acquire_hp_loss) else 0.0
                bf[39] = float(post_hp) / max(1.0, float(hero_max_hp))
                bf[40:45] = 0.0
                bf[43] = float(row_i + 1) / 3.0 if (tile_id in ("Megaton", "PerfectStorm")) else 0.0
                bf[45] = 1.0 if (is_ghost_king_dungeon and tile.get("isDiscardable", False)) else 0.0
                bf[46] = 0.0
                bf[47] = drops_hazard_to_bottom
                bf[48] = drops_lethal_hazard
                bf[49] = next_lands_bottom
                bf[50] = 1.0 if (tile_id == "ToxicBlood" and cardoso_needs_toxic_blood) else 0.0
                bf[51] = 1.0 if cococat_count_by_row[row_i] > 0 else 0.0
                bf[52:58] = 0.0

    # -------------------------------------------------------------------------
    # Belt (4,) and (4, 24)
    # -------------------------------------------------------------------------
    belt_ids = np.zeros(4, dtype=np.int64)
    belt_feats = np.zeros((4, 24), dtype=np.float32)

    if dungeon is not None:
        belt_slots = (dungeon.get("belt") or {}).get("slots") or []
        for j in range(min(4, len(belt_slots))):
            bs = belt_slots[j]
            if bs is None:
                continue
            tile = bs.get("tile") or {}
            belt_ids[j] = vocab.encode_tile(tile.get("id"))
            lf = belt_feats[j]

            tt = tile.get("tileType")
            if tt == "Item":
                lf[0] = 1.0
            elif tt == "Ability":
                lf[1] = 1.0
            else:
                lf[2] = 1.0

            it = tile.get("itemType")
            if it in _ITEM_TYPE_TO_IDX:
                lf[3 + _ITEM_TYPE_TO_IDX[it]] = 1.0

            lf[9] = 1.0 if bs.get("isSelected", False) else 0.0
            lf[10] = 1.0 if bs.get("canActivate", False) else 0.0
            lf[11] = 1.0 if bs.get("hasConfirmButton", False) else 0.0
            lf[12] = float(tile.get("damageAmount", 0)) / 10.0
            lf[13] = float(tile.get("blockAdded", 0)) / 10.0
            lf[14] = float(tile.get("durability", 0)) / 5.0
            lf[15] = float(tile.get("maxDurability", 0)) / 5.0

            if belt_toggle_previews is not None:
                lf[16:24] = belt_toggle_previews[j]
            elif phase == "ActiveBattle" and battle_preview is not None and bs.get("canActivate", False) and not bs.get("isSelected", False):
                cdef_b = catalog.cards_by_id.get(tile.get("id") or "", {})
                b_dmg = int(tile.get("damageAmount") or cdef_b.get("damageAmount") or 0)
                b_blk = int(tile.get("blockAdded") or cdef_b.get("blockAdded") or 0)
                b_heal = int(tile.get("healAmount") or cdef_b.get("healAmount") or 0)
                base_h = float(battle_preview.get("predicted_hero_hp", hero_hp))
                base_m = float(battle_preview.get("predicted_monster_hp", 0.0))
                taken = max(0.0, float(hero_hp) - base_h)
                delta_h = min(taken, float(b_blk)) + float(b_heal)
                lf[16] = max(-2.0, min(2.0, delta_h / 10.0))
                lf[17] = max(-2.0, min(2.0, float(b_dmg) / 10.0))
                lf[18] = 1.0 if (base_m > 0.0 and float(b_dmg) >= base_m) else 0.0
                lf[19] = 1.0 if (base_h <= 0.0 and delta_h > 0.0) else 0.0

    # -------------------------------------------------------------------------
    # Offers (6,), (6,), (6, 20)
    # -------------------------------------------------------------------------
    offer_ids = np.zeros(6, dtype=np.int64)
    offer_is_perk = np.zeros(6, dtype=np.int64)
    offer_feats = np.zeros((6, 20), dtype=np.float32)

    if phase == "MintBoxReward":
        items = screen.get("items") or []
        for k in range(min(6, len(items))):
            entry = items[k]
            if entry is None:
                continue
            t = entry.get("tile") or {}
            offer_ids[k] = vocab.encode_tile(t.get("id"))
            prohibited = bool(entry.get("prohibited", False))
            gc = float(t.get("goldCost", 0))
            offer_feats[k] = _encode_tile_offer_feats(
                t, catalog, cost_val=gc / 10.0, affordable=0.0 if prohibited else 1.0, gold_cost=gc
            )
    elif phase == "CardDraft":
        tiles = screen.get("tiles") or []
        for k in range(min(6, len(tiles))):
            entry = tiles[k]
            if entry is None:
                continue
            t = entry.get("tile") or {}
            offer_ids[k] = vocab.encode_tile(t.get("id"))
            gc = float(t.get("goldCost", 0))
            offer_feats[k] = _encode_tile_offer_feats(
                t, catalog, cost_val=gc / 10.0, affordable=1.0, gold_cost=gc
            )
    elif phase == "PerkSelection":
        perks = screen.get("perks") or []
        for k in range(min(6, len(perks))):
            entry = perks[k]
            if entry is None:
                continue
            offer_ids[k] = vocab.encode_perk(entry.get("id"))
            offer_is_perk[k] = 1
            prohibited = bool(entry.get("prohibited", False))
            offer_feats[k, 2] = 1.0
            offer_feats[k, 10] = 0.0 if prohibited else 1.0
    elif phase == "Shop" or (
        phase == "BetweenDungeonHub"
        and (hub_shop_items is not None or screen.get("items") is not None)
    ):
        items = hub_shop_items if hub_shop_items is not None else (screen.get("items") or [])
        for k in range(min(6, len(items))):
            entry = items[k]
            if entry is None:
                continue
            t = entry.get("tile") or {}
            offer_ids[k] = vocab.encode_tile(t.get("id"))
            gem_cost = float(entry.get("gemCost", 0))
            aff = 1.0 if entry.get("affordable", False) else 0.0
            gc = float(t.get("goldCost", 0))
            offer_feats[k] = _encode_tile_offer_feats(
                t, catalog, cost_val=gem_cost / 100.0, affordable=aff, gold_cost=gc
            )
    elif phase == "ReplaceBeltTile":
        acq = screen.get("acquiredTile")
        if acq is not None:
            offer_ids[0] = vocab.encode_tile(acq.get("id"))
            gc = float(acq.get("goldCost", 0))
            offer_feats[0] = _encode_tile_offer_feats(
                acq, catalog, cost_val=gc / 10.0, affordable=1.0, gold_cost=gc
            )

    # -------------------------------------------------------------------------
    # Perks (16,)
    # -------------------------------------------------------------------------
    perk_ids = np.zeros(16, dtype=np.int64)
    for idx in range(min(16, len(perks_list))):
        perk_ids[idx] = vocab.encode_perk(perks_list[idx].get("id"))

    # -------------------------------------------------------------------------
    # Deck belief & Hero deck counts (TILE_VOCAB_SIZE,)
    # -------------------------------------------------------------------------
    dungeon_deck_counts = np.zeros(vocab.TILE_VOCAB_SIZE, dtype=np.float32)
    if dungeon_deck_ids is not None:
        for tid in dungeon_deck_ids:
            dungeon_deck_counts[vocab.encode_tile(tid)] += 1.0
        dungeon_deck_counts /= 5.0
    elif dungeon is not None and isinstance(dungeon.get("dungeonDeck"), list):
        for card in dungeon["dungeonDeck"]:
            tid = card.get("id") if isinstance(card, dict) else str(card)
            dungeon_deck_counts[vocab.encode_tile(tid)] += 1.0
        dungeon_deck_counts /= 5.0
    elif dungeon is None and cur_ddef is not None:
        for mid, cnt in (cur_ddef.get("monsters") or {}).items():
            dungeon_deck_counts[vocab.encode_tile(mid)] += float(cnt)
        dungeon_deck_counts /= 5.0

    hero_deck_counts = np.zeros(vocab.TILE_VOCAB_SIZE, dtype=np.float32)
    for card in hero_deck_list:
        hero_deck_counts[vocab.encode_tile(card.get("id"))] += 1.0
    hero_deck_counts /= 5.0

    # -------------------------------------------------------------------------
    # Slot-aligned Hero Deck (31,) and (31, 14) for DeckView / trashing
    # -------------------------------------------------------------------------
    deck_slot_ids = np.zeros(31, dtype=np.int64)
    deck_slot_feats = np.zeros((31, 14), dtype=np.float32)
    for i, card in enumerate(hero_deck_list[:31]):
        cid = card.get("id") or ""
        deck_slot_ids[i] = vocab.encode_tile(cid)
        cdef = catalog.cards_by_id.get(cid, {})
        is_curse = bool(card.get("isCurse", cdef.get("isCurse", False)))
        trash_gem_delta = -30.0 if is_curse else 5.0
        can_trash = 1.0 if ((not is_curse) or gems >= 30) else 0.0
        tt = card.get("tileType") or cdef.get("tileType") or ""
        it = cdef.get("itemType") or ""
        df = deck_slot_feats[i]
        df[0] = 1.0
        df[1] = 1.0 if is_curse else 0.0
        df[2] = trash_gem_delta / 30.0
        df[3] = can_trash
        df[4] = float(card.get("goldCost", cdef.get("cost", 0))) / 10.0
        df[5] = float(cdef.get("damageAmount", 0)) / 10.0
        df[6] = float(cdef.get("blockAdded", 0)) / 10.0
        df[7] = float(cdef.get("maxDurability", 0)) / 5.0
        df[8] = float(catalog.card_pools.entry_for_tile_id(cid).rarity) / 2.0
        df[9] = 1.0 if tt == "Item" else 0.0
        df[10] = 1.0 if tt == "Ability" else 0.0
        df[11] = 1.0 if it == "Attack" else 0.0
        df[12] = 1.0 if it == "Armor" else 0.0
        df[13] = 1.0 if (cdef.get("isPiercing", False) or cdef.get("requiresTarget", False)) else 0.0

    # -------------------------------------------------------------------------
    # Action mask (105,)
    # -------------------------------------------------------------------------
    action_mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
    if unified_hub and phase == "BetweenDungeonHub":
        items = hub_shop_items if hub_shop_items is not None else (screen.get("items") or [])
        for k in range(min(6, len(items))):
            entry = items[k]
            if entry is not None and entry.get("affordable", False):
                action_mask[55 + k] = True
        if gems >= reroll_cost:
            action_mask[61] = True
        action_mask[64] = bool(meta.get("isDeckValid", False))
        for i, card in enumerate(hero_deck_list[:31]):
            cid = card.get("id") or ""
            cdef = catalog.cards_by_id.get(cid, {})
            is_curse = bool(card.get("isCurse", cdef.get("isCurse", False)))
            if (not is_curse) or (gems >= 30):
                action_mask[65 + i] = True
        if not meta.get("isDeckValid", False) and action_mask[65:96].any():
            action_mask[55:62] = False
    elif unified_board and phase == "ActiveDungeonBoard" and dungeon is not None:
        board_entries_m = dungeon.get("board") or []
        belt_slots_m = (dungeon.get("belt") or {}).get("slots") or []
        legal_select_slots: set[int] = set()
        for act in state.get("legalActions") or []:
            if act.get("type") == "select_board":
                legal_select_slots.add(int(act["slot"]))

        if acquirable_board_slots is None:
            non_repl = sum(
                1
                for bs in belt_slots_m[:4]
                if bs is not None and not bool((bs.get("tile") or {}).get("isReplaceable", True))
            )
            pstorm_on_b = any(
                ent is not None and ((ent.get("tile") or {}).get("id") == "PerfectStorm")
                for ent in board_entries_m[:9]
            )
            cococat_rows = [0, 0, 0]
            for bi, ent in enumerate(board_entries_m[:9]):
                if ent is not None:
                    bt = ent.get("tile") or {}
                    if bt.get("id") == "Cococat" and bt.get("monster") is not None:
                        cococat_rows[bi // 3] += 1
            ui_flags = _get_card_ui_flags(catalog)
            has_sturdy = any(p.get("id") == "Sturdy" for p in perks_list)

        for slot_i in legal_select_slots:
            if not (0 <= slot_i < 9) or slot_i >= len(board_entries_m) or board_entries_m[slot_i] is None:
                continue
            tile_m = (board_entries_m[slot_i].get("tile") or {})
            if tile_m.get("monster") is not None:
                action_mask[slot_i] = True
            else:
                if acquirable_board_slots is not None:
                    can_acq = bool(acquirable_board_slots[slot_i])
                else:
                    tid_m = tile_m.get("id") or ""
                    hp_b = ui_flags.get(tid_m, (False, 0, False, 0, 0))[3]
                    acq_hp_delta = hp_b
                    if pstorm_on_b and not bool(tile_m.get("isCurse", False)) and tid_m not in ("Tombstone", "RoyalTombstone"):
                        acq_hp_delta -= 2
                    if cococat_rows[slot_i // 3] > 0 and not bool(tile_m.get("isCurse", False)) and tid_m not in ("Tombstone", "RoyalTombstone"):
                        acq_hp_delta -= 2 * cococat_rows[slot_i // 3]
                    if has_sturdy and tile_m.get("tileType") == "Item" and tile_m.get("itemType") == "Armor":
                        acq_hp_delta += 2
                    can_acq = (
                        bool(tile_m.get("isAcquireable", False))
                        and gold >= int(tile_m.get("goldCost", 0))
                        and (hero_hp + acq_hp_delta > 0)
                        and (non_repl < 4 or bool(tile_m.get("skipInventory", False)))
                    )
                if can_acq:
                    action_mask[slot_i] = True
                if tile_m.get("isDiscardable", False):
                    action_mask[96 + slot_i] = True

        if unified_belt_mask_info is not None:
            for j in unified_belt_mask_info["board_toggle_slots"]:
                action_mask[17 + j] = True
            for j in unified_belt_mask_info["board_confirm_slots"]:
                action_mask[21 + j] = True
        else:
            ui_flags = _get_card_ui_flags(catalog)
            for j in range(min(4, len(belt_slots_m))):
                bs = belt_slots_m[j]
                if bs is None or not bs.get("canActivate", False):
                    continue
                bt = bs.get("tile") or {}
                tid_b = bt.get("id") or ""
                req_conf, hp_cost, req_target, _, _ = ui_flags.get(tid_b, (False, 0, False, 0, 0))
                if bool(bt.get("requiresTarget", req_target)):
                    action_mask[17 + j] = True
                elif (req_conf or hp_cost > 0) and (hp_cost == 0 or hero_hp > hp_cost):
                    action_mask[21 + j] = True

        if not action_mask.any():
            for act in state.get("legalActions") or []:
                aid = _action_to_id(act)
                if aid is not None:
                    action_mask[aid] = True
    else:
        for act in state.get("legalActions") or []:
            aid = _action_to_id(act)
            if aid is not None:
                action_mask[aid] = True
        # Real Krumit's Tale requires picking a MintBox treasure / Perk (Cancel only bounces
        # back to PostDungeonRewardHub without consuming the reward).
        if phase == "MintBoxReward" and action_mask[46:49].any():
            action_mask[49] = False
        elif phase == "PerkSelection" and action_mask[50:54].any():
            action_mask[54] = False
        if unified_board and phase == "ActiveBattle" and dungeon is not None:
            if unified_belt_mask_info is not None:
                for j in unified_belt_mask_info["battle_toggle_disable"]:
                    action_mask[17 + j] = False
                for j in unified_belt_mask_info["battle_confirm_enable"]:
                    action_mask[21 + j] = True
                for j in unified_belt_mask_info["battle_confirm_disable"]:
                    action_mask[21 + j] = False
            else:
                belt_slots_m = (dungeon.get("belt") or {}).get("slots") or []
                ui_flags = _get_card_ui_flags(catalog)
                for j in range(min(4, len(belt_slots_m))):
                    bs = belt_slots_m[j]
                    if bs is None:
                        continue
                    bt = bs.get("tile") or {}
                    tid_b = bt.get("id") or ""
                    req_conf, hp_cost, req_target, _, _ = ui_flags.get(tid_b, (False, 0, False, 0, 0))
                    req_target = bool(bt.get("requiresTarget", req_target))
                    if req_conf or hp_cost > 0 or req_target:
                        hp_ok = (hp_cost == 0 or hero_hp > hp_cost)
                        if not bs.get("isSelected", False):
                            action_mask[17 + j] = False
                            if bs.get("canActivate", False) and hp_ok:
                                action_mask[21 + j] = True
                        elif not hp_ok:
                            action_mask[21 + j] = False

    return {
        "global_feats": g,
        "dungeon_id": dungeon_id,
        "journey_ids": journey_ids,
        "board_ids": board_ids,
        "board_feats": board_feats,
        "belt_ids": belt_ids,
        "belt_feats": belt_feats,
        "next_tile_id": next_tile_id,
        "next_tile_feats": next_tile_feats,
        "offer_ids": offer_ids,
        "offer_is_perk": offer_is_perk,
        "offer_feats": offer_feats,
        "perk_ids": perk_ids,
        "dungeon_deck_counts": dungeon_deck_counts,
        "hero_deck_counts": hero_deck_counts,
        "deck_slot_ids": deck_slot_ids,
        "deck_slot_feats": deck_slot_feats,
        "action_mask": action_mask,
    }


_REVERSIBLE_ACTION_IDS = (11, 16, 17, 18, 19, 20, 25, 26, 27, 28, 42, 44)
_HUB_REVERSIBLE_ACTION_IDS = (62, 63)


class KrumitRLEnv:
    """Masked fixed-action RL environment wrapping KrumitSimulator."""

    def __init__(
        self,
        hero_class: str = "warrior",
        hero_level: int = 5,
        prestige_level: int = 9,
        max_steps: int = 2000,
        catalog: Optional[Catalog] = None,
        vocab: Optional[Vocab] = None,
        gem_clear_reward_coef: float = 0.005,
        kill_reward: float = 0.08,
        progressive_tier_reward: bool = True,
        unified_hub: bool = True,
        hp_shaping_coef: float = 0.25,
        unified_board: bool = True,
        boss_dmg_shaping_coef: float = 0.40,
    ) -> None:
        self.catalog: Catalog = catalog if catalog is not None else Catalog.load()
        self.vocab: Vocab = vocab if vocab is not None else get_default_vocab()
        self.hero_class: str = str(hero_class).strip().lower()
        self.hero_level: int = hero_level
        self.prestige_level: int = prestige_level
        self.max_steps: int = max_steps
        self.gem_clear_reward_coef: float = float(gem_clear_reward_coef)
        self.kill_reward: float = float(kill_reward)
        self.progressive_tier_reward: bool = bool(progressive_tier_reward)
        self.unified_hub: bool = bool(unified_hub)
        self.hp_shaping_coef: float = float(hp_shaping_coef)
        self.unified_board: bool = bool(unified_board)
        self.boss_dmg_shaping_coef: float = float(boss_dmg_shaping_coef)
        self.sim: KrumitSimulator = KrumitSimulator(
            catalog=self.catalog,
            hero_level=self.hero_level,
            prestige_level=self.prestige_level,
        )
        self.steps: int = 0
        self.consecutive_noop_steps: int = 0
        self.reversible_steps: int = 0
        self._last_entered_dungeon_idx: int = 0
        self._dead_select_slots: set[int] = set()
        self._cancelled_battle_slots: set[int] = set()
        self._cancelled_replace_slots: set[int] = set()
        self._recent_toggle_states: set[Tuple[str, int, Tuple[int, ...]]] = set()
        self._last_action_id: Optional[int] = None
        self._dungeon_init_mon_hp: int = 1
        self._prev_hp_phi: float = 0.0
        self._boss_min_hp_seen: Dict[str, Tuple[int, int]] = {}
        self._captured_boss_guids: set[str] = set()
        self._active_boss_id: Optional[str] = None

    def _find_dungeon_boss_id(self) -> Optional[str]:
        d = self.sim.dungeon
        if d is None:
            return None
        for t in d.board.tiles:
            if t is not None and t.is_monster and t.is_boss:
                return t.id
        for t in d.dungeon_deck:
            if t is not None and t.is_monster and t.is_boss:
                return t.id
        return None

    def _init_boss_watermarks(self) -> None:
        self._boss_min_hp_seen.clear()
        d = self.sim.dungeon
        if d is None:
            return
        for t in d.board.tiles:
            if t is not None and t.is_monster and (t.is_boss or t.hp.max >= 20):
                self._boss_min_hp_seen[t.guid] = (max(0, int(t.hp.current)), max(1, int(t.hp.max)))
        for t in d.dungeon_deck:
            if t is not None and t.is_monster and (t.is_boss or t.hp.max >= 20):
                self._boss_min_hp_seen[t.guid] = (max(0, int(t.hp.current)), max(1, int(t.hp.max)))

    def _total_remaining_monster_hp(self) -> int:
        d = self.sim.dungeon
        if d is None:
            return 0
        total = 0
        for t in d.board.tiles:
            if t is not None and t.is_monster:
                total += max(0, int(t.hp.current))
        for t in d.dungeon_deck:
            if t is not None and t.is_monster:
                total += max(0, int(t.hp.current))
        return total

    def clone_sim(self) -> KrumitSimulator:
        return self.sim.clone()

    def _auto_advance(self) -> None:
        """Auto-advance forced / zero-choice phases until a decision or terminal phase."""
        for _ in range(32):
            p = self.sim.phase
            if p in ("RunOverVictory", "RunOverDefeat"):
                return
            if p == "DungeonCompleteBanner":
                self.sim.step({"type": "confirm_dungeon_complete"})
            elif p == "PostDungeonRewardHub":
                legal = self.sim.legal_actions()
                types = {a["type"] for a in legal}
                if "open_treasure" in types:
                    self.sim.step({"type": "open_treasure"})
                elif "open_perk" in types:
                    self.sim.step({"type": "open_perk"})
                else:
                    return
            elif p == "ShopBuyConfirm":
                legal = self.sim.legal_actions()
                types = {a["type"] for a in legal}
                if "confirm_shop_buy" in types:
                    self.sim.step({"type": "confirm_shop_buy"})
                elif "cancel_shop_buy" in types:
                    self.sim.step({"type": "cancel_shop_buy"})
                else:
                    return
            elif p == "ConfirmDialog":
                self.sim.step({"type": "confirm_dialog"})
            elif p == "JourneyMap":
                self.sim.step({"type": "enter_dungeon"})
            elif self.unified_hub and p == "Shop":
                self.sim.step({"type": "close_shop"})
            elif self.unified_hub and p == "DeckView":
                self.sim.step({"type": "close_deck"})
            elif p in _DISMISS_MODAL_PHASES:
                self.sim.step({"type": "dismiss_modal"})
            else:
                return

    def _fingerprint(self) -> Tuple[Any, ...]:
        m = self.sim.meta
        d = self.sim.dungeon
        if m is None:
            return (self.sim.phase,)
        if d is None:
            return (
                self.sim.phase,
                m.current_dungeon_index,
                m.dungeons_completed,
                m.gems,
                m.shop_rerolls,
                len(m.hero_deck),
                len(m.treasure_items),
                len(m.perk_choices),
                sum(1 for it in m.shop_items if it is not None),
            )
        return (
            self.sim.phase,
            m.current_dungeon_index,
            d.hero.hp.current,
            d.gold,
            m.gems,
            m.monsters_defeated,
            d.board.selected_slot,
            tuple((t.id, t.hp.current) if t is not None else None for t in d.board.tiles),
            tuple(
                (t.id, t.durability.current, d.belt.is_slot_selected(i)) if t is not None else None
                for i, t in enumerate(d.belt.tiles)
            ),
            len(d.dungeon_deck),
            d.battle.monster_slot if d.battle is not None else None,
            d.battle.has_hero_attacked_at_least_once if d.battle is not None else None,
        )

    def _progress_fingerprint(self) -> Tuple[Any, ...]:
        """Irreversible state signature (excludes UI selection/phase/belt toggles)."""
        m = self.sim.meta
        d = self.sim.dungeon
        if m is None:
            return ()
        meta_sig = (
            m.current_dungeon_index,
            m.dungeons_completed,
            m.gems,
            m.shop_rerolls,
            m.monsters_defeated,
            len(m.hero_deck),
            tuple(t.id for t in m.hero_deck),
            len(m.hero.perks),
            sum(1 for it in m.shop_items if it is not None),
        )
        if d is None:
            return meta_sig
        return (
            meta_sig,
            d.hero.hp.current,
            d.hero.hp.max,
            d.gold,
            tuple((t.id, t.hp.current, t.armor) if t is not None else None for t in d.board.tiles),
            tuple((t.id, t.durability.current) if t is not None else None for t in d.belt.tiles),
            len(d.dungeon_deck),
            bool(d.battle is not None and d.battle.has_hero_attacked_at_least_once),
        )

    def _compute_battle_preview(self) -> Optional[Dict[str, float]]:
        d = self.sim.dungeon
        if d is None or d.battle is None:
            return None
        m = d.board.tiles[d.battle.monster_slot]
        if m is None:
            return None

        hero_quick = is_hero_quick(self.sim)
        mon_can_atk = bool(
            m.current_attack is not None
            and all(buff_can_attack(b) for b in m.buffs.values())
        )
        mon_quick = bool(mon_can_atk and m.current_attack.is_quick)
        parry = bool(mon_can_atk and will_parry_trigger(self.sim))

        sim_clone = self.sim.clone()
        assert sim_clone.dungeon is not None and sim_clone.dungeon.battle is not None
        hero_clone = sim_clone.dungeon.hero
        had_regen = "Regenerate" in hero_clone.buffs
        mon_clone = sim_clone.dungeon.board.tiles[sim_clone.dungeon.battle.monster_slot]
        sim_clone._execute_attack()

        pred_hero_hp = max(0, hero_clone.hp.current)
        pred_mon_hp = max(0, mon_clone.hp.current) if mon_clone is not None else 0
        gains_regen = (not had_regen) and ("Regenerate" in hero_clone.buffs)

        return {
            "predicted_hero_hp": float(pred_hero_hp),
            "predicted_monster_hp": float(pred_mon_hp),
            "predicted_hero_dies": 1.0 if pred_hero_hp <= 0 else 0.0,
            "predicted_monster_dies": 1.0 if pred_mon_hp <= 0 else 0.0,
            "will_parry": 1.0 if parry else 0.0,
            "hero_is_quick": 1.0 if hero_quick else 0.0,
            "monster_is_quick": 1.0 if mon_quick else 0.0,
            "predicted_hero_gains_regen": 1.0 if gains_regen else 0.0,
        }

    def _compute_belt_toggle_previews(
        self, base_preview: Optional[Dict[str, float]]
    ) -> Optional[np.ndarray]:
        if (
            self.sim.phase != "ActiveBattle"
            or base_preview is None
            or self.sim.dungeon is None
            or self.sim.dungeon.battle is None
        ):
            return None
        d = self.sim.dungeon
        mon_slot = d.battle.monster_slot
        m = d.board.tiles[mon_slot]
        base_h = float(base_preview["predicted_hero_hp"])
        base_m = float(base_preview["predicted_monster_hp"])
        base_parry = bool(base_preview["will_parry"] > 0.5)
        out = np.zeros((4, 8), dtype=np.float32)

        for j in range(4):
            bt = d.belt.tiles[j]
            if bt is None:
                continue
            was_selected = d.belt.is_slot_selected(j)
            if not (was_selected or can_activate_belt_tile(bt, self.sim)):
                continue
            sim_c = self.sim.clone()
            assert sim_c.dungeon is not None
            hero_c = sim_c.dungeon.hero
            mon_c = sim_c.dungeon.board.tiles[mon_slot]
            sim_c._toggle_belt(j)
            bt_c = sim_c.dungeon.belt.tiles[j] if sim_c.dungeon is not None else None
            if bt_c is not None and has_active_confirm_button(bt_c, sim_c):
                sim_c._confirm_belt(j)
            parry_after = False
            if (
                sim_c.phase == "ActiveBattle"
                and sim_c.dungeon is not None
                and sim_c.dungeon.battle is not None
            ):
                mc_p = sim_c.dungeon.board.tiles[mon_slot]
                mc_can_atk = bool(
                    mc_p is not None
                    and mc_p.current_attack is not None
                    and all(buff_can_attack(b) for b in mc_p.buffs.values())
                )
                parry_after = bool(mc_can_atk and will_parry_trigger(sim_c))
                sim_c._execute_attack()
            pred_h = float(max(0, hero_c.hp.current))
            pred_m = (
                float(max(0, mon_c.hp.current))
                if (
                    mon_c is not None
                    and sim_c.dungeon is not None
                    and sim_c.dungeon.board.tiles[mon_slot] is mon_c
                )
                else 0.0
            )
            out[j, 0] = max(-2.0, min(2.0, (pred_h - base_h) / 10.0))
            out[j, 1] = max(-2.0, min(2.0, (base_m - pred_m) / 10.0))
            out[j, 2] = 1.0 if (base_m > 0.0 and pred_m <= 0.0) else 0.0
            out[j, 3] = 1.0 if (base_h <= 0.0 and pred_h > 0.0) else 0.0
            out[j, 4] = 1.0 if ((not base_parry) and parry_after) else 0.0
            out[j, 5] = 1.0 if (base_parry and not parry_after) else 0.0
            is_armor_like = (bt.item_type == "Armor") or (get_tile_block_added(bt, self.sim) > 0)
            if was_selected and is_armor_like and pred_h >= base_h and out[j, 5] < 0.5 and pred_m <= base_m:
                out[j, 6] = 1.0

        mon_swings = bool(
            m is not None
            and m.current_attack is not None
            and all(buff_can_attack(b) for b in m.buffs.values())
            and (base_m > 0.0 or base_preview.get("monster_is_quick", 0.0) > 0.5)
        )
        if (
            (not base_parry)
            and mon_swings
            and m is not None
            and m.current_attack is not None
            and (not d.hero.has_perk("Cautious"))
            and (not is_monster_attack_piercing(m.current_attack, m))
        ):
            if out[:, 4].sum() > 0.5:
                out[:, 7] = out[:, 4]
            else:
                blk_slots = [
                    i
                    for i, t in enumerate(d.belt.tiles)
                    if t is not None
                    and ((t.item_type == "Armor") or (get_tile_block_added(t, self.sim) > 0))
                    and (d.belt.is_slot_selected(i) or can_activate_belt_tile(t, self.sim))
                ]
                if len(blk_slots) >= 2 and ("Wounded" not in d.hero.buffs):
                    orig_sel = list(d.belt.selected_slots)
                    blk_set = set(blk_slots)
                    keep_non_blk = [s for s in orig_sel if s not in blk_set]
                    has_one_armed = d.hero.has_perk("OneArmed")
                    try:
                        found_subset = False
                        for r in range(2, len(blk_slots) + 1):
                            for comb in itertools.combinations(blk_slots, r):
                                if has_one_armed:
                                    comb_items = sum(
                                        1
                                        for c_i in comb
                                        if d.belt.tiles[c_i] is not None and d.belt.tiles[c_i].is_item
                                    )
                                    if comb_items >= 2 or (
                                        comb_items >= 1
                                        and any(
                                            d.belt.tiles[s] is not None and d.belt.tiles[s].is_item
                                            for s in keep_non_blk
                                        )
                                    ):
                                        continue
                                comb_types = {
                                    d.belt.tiles[c_i].item_type
                                    for c_i in comb
                                    if d.belt.tiles[c_i] is not None and d.belt.tiles[c_i].is_item
                                }
                                if any(
                                    d.belt.tiles[c_i] is not None
                                    and d.belt.tiles[c_i].cant_equip_other_type in comb_types
                                    for c_i in comb
                                ):
                                    continue
                                filtered_keep = [
                                    s
                                    for s in keep_non_blk
                                    if d.belt.tiles[s] is not None
                                    and not any(
                                        d.belt.tiles[c_i] is not None
                                        and d.belt.tiles[c_i].cant_equip_other_type is not None
                                        and d.belt.tiles[s].is_item
                                        and d.belt.tiles[s].item_type == d.belt.tiles[c_i].cant_equip_other_type
                                        for c_i in comb
                                    )
                                ]
                                d.belt.selected_slots[:] = filtered_keep + list(comb)
                                if will_parry_trigger(self.sim):
                                    for idx_c in comb:
                                        out[idx_c, 7] = 1.0
                                    found_subset = True
                                    break
                            if found_subset:
                                break
                    finally:
                        d.belt.selected_slots[:] = orig_sel
        return out

    def _unified_belt_mask_info(self) -> Optional[Dict[str, Any]]:
        d = self.sim.dungeon
        if not self.unified_board or d is None:
            return None
        hero_hp = int(d.hero.hp.current)
        if self.sim.phase == "ActiveDungeonBoard":
            board_toggle_slots: List[int] = []
            board_confirm_slots: List[int] = []
            for j, bt in enumerate(d.belt.tiles):
                if bt is None:
                    continue
                if bt.requires_target:
                    if _find_clearable_conflicts_on_board(self.sim, j) is not None:
                        board_toggle_slots.append(j)
                elif bt.requires_confirmation or bt.health_cost_confirmation > 0:
                    if (
                        bt.health_cost_confirmation == 0 or hero_hp > bt.health_cost_confirmation
                    ) and _find_clearable_conflicts_on_board(self.sim, j) is not None:
                        board_confirm_slots.append(j)
            return {
                "board_toggle_slots": board_toggle_slots,
                "board_confirm_slots": board_confirm_slots,
                "battle_toggle_disable": [],
                "battle_confirm_enable": [],
                "battle_confirm_disable": [],
            }
        if self.sim.phase == "ActiveBattle":
            battle_toggle_disable: List[int] = []
            battle_confirm_enable: List[int] = []
            battle_confirm_disable: List[int] = []
            for j, bt in enumerate(d.belt.tiles):
                if bt is None:
                    continue
                is_confirmable = (
                    bt.requires_confirmation or bt.health_cost_confirmation > 0 or bt.requires_target
                )
                if not is_confirmable:
                    continue
                hp_ok = bt.health_cost_confirmation == 0 or hero_hp > bt.health_cost_confirmation
                if not d.belt.is_slot_selected(j):
                    battle_toggle_disable.append(j)
                    if can_activate_belt_tile(bt, self.sim) and hp_ok:
                        battle_confirm_enable.append(j)
                elif not hp_ok:
                    battle_confirm_disable.append(j)
            return {
                "board_toggle_slots": [],
                "board_confirm_slots": [],
                "battle_toggle_disable": battle_toggle_disable,
                "battle_confirm_enable": battle_confirm_enable,
                "battle_confirm_disable": battle_confirm_disable,
            }
        return None

    def _apply_anti_loop_mask(self, mask: np.ndarray) -> np.ndarray:
        d = self.sim.dungeon
        blocked_board_slots = (
            self._dead_select_slots | self._cancelled_battle_slots | self._cancelled_replace_slots
        )
        if self.sim.phase == "ActiveDungeonBoard" and blocked_board_slots:
            block = np.zeros(NUM_ACTIONS, dtype=np.bool_)
            for s in blocked_board_slots:
                if 0 <= s < 9:
                    block[s] = True
            filtered = mask & ~block
            if filtered.any():
                mask = filtered

        if (
            self.sim.phase == "ActiveBattle"
            and self.reversible_steps >= 4
            and d is not None
            and d.battle is not None
            and self._recent_toggle_states
        ):
            block = np.zeros(NUM_ACTIONS, dtype=np.bool_)
            for j in range(4):
                if mask[17 + j]:
                    new_sel = tuple(sorted(set(d.belt.selected_slots) ^ {j}))
                    if ("ActiveBattle", int(d.battle.monster_slot), new_sel) in self._recent_toggle_states:
                        block[17 + j] = True
            filtered = mask & ~block
            if filtered.any():
                mask = filtered

        if self.sim.meta is not None and not self.sim._is_deck_valid():
            if self.sim.phase == "BetweenDungeonHub":
                block = np.zeros(NUM_ACTIONS, dtype=np.bool_)
                block[62] = True
                filtered = mask & ~block
                if filtered.any():
                    mask = filtered
            elif self.sim.phase == "DeckView":
                if mask[65:96].any():
                    block = np.zeros(NUM_ACTIONS, dtype=np.bool_)
                    block[63] = True
                    filtered = mask & ~block
                    if filtered.any():
                        mask = filtered

        if self.consecutive_noop_steps >= 2 and self._last_action_id is not None:
            if 0 <= self._last_action_id < NUM_ACTIONS and mask[self._last_action_id]:
                filtered = mask.copy()
                filtered[self._last_action_id] = False
                if filtered.any():
                    mask = filtered

        if self.reversible_steps >= 8:
            block = np.zeros(NUM_ACTIONS, dtype=np.bool_)
            block[list(_REVERSIBLE_ACTION_IDS)] = True
            if self.sim.phase == "BetweenDungeonHub":
                block[list(_HUB_REVERSIBLE_ACTION_IDS)] = True
            filtered = mask & ~block
            if filtered.any():
                mask = filtered
        return mask

    def get_action_mask(self) -> np.ndarray:
        """Fast legal-action mask matching encode_obs()['action_mask'] without observation encoding."""
        mask = np.zeros(NUM_ACTIONS, dtype=np.bool_)
        p = self.sim.phase
        m = self.sim.meta
        d = self.sim.dungeon
        if self.unified_hub and p == "BetweenDungeonHub" and m is not None:
            for k, it in enumerate(m.shop_items[:6]):
                if it is not None and m.gems >= self.catalog.shop_cost_for_tile_id(it.id, m.prestige_level):
                    mask[55 + k] = True
            if m.gems >= self.sim._reroll_cost():
                mask[61] = True
            mask[64] = bool(self.sim._is_deck_valid())
            for i, c in enumerate(m.hero_deck[:31]):
                if (not c.is_curse) or (m.gems >= 30):
                    mask[65 + i] = True
            if not self.sim._is_deck_valid() and mask[65:96].any():
                mask[55:62] = False
        elif self.unified_board and p == "ActiveDungeonBoard" and d is not None:
            if not self.sim._is_dungeon_completed():
                for slot_i, tile in enumerate(d.board.tiles):
                    if tile is not None and can_tile_be_selected_on_board(tile, d):
                        if tile.is_monster:
                            mask[slot_i] = True
                        else:
                            if self.sim._can_acquire_board_tile(tile):
                                mask[slot_i] = True
                            if tile.is_discardable:
                                mask[96 + slot_i] = True
            belt_info = self._unified_belt_mask_info()
            if belt_info is not None:
                for j in belt_info["board_toggle_slots"]:
                    mask[17 + j] = True
                for j in belt_info["board_confirm_slots"]:
                    mask[21 + j] = True
            if not mask.any():
                for act in self.sim.legal_actions():
                    aid = _action_to_id(act)
                    if aid is not None:
                        mask[aid] = True
        else:
            for act in self.sim.legal_actions():
                aid = _action_to_id(act)
                if aid is not None:
                    mask[aid] = True
            if p == "MintBoxReward" and mask[46:49].any():
                mask[49] = False
            elif p == "PerkSelection" and mask[50:54].any():
                mask[54] = False
            if self.unified_board and p == "ActiveBattle" and d is not None:
                belt_info = self._unified_belt_mask_info()
                if belt_info is not None:
                    for j in belt_info["battle_toggle_disable"]:
                        mask[17 + j] = False
                    for j in belt_info["battle_confirm_enable"]:
                        mask[21 + j] = True
                    for j in belt_info["battle_confirm_disable"]:
                        mask[21 + j] = False
        return self._apply_anti_loop_mask(mask)

    def decode_action(self, action_idx: int, phase: Optional[str] = None) -> Dict[str, Any]:
        p = phase if phase is not None else self.sim.phase
        cancel_slot = 0
        if p == "BoardTargeting" and self.sim.dungeon is not None:
            src = next((t for t in self.sim.dungeon.belt.active_tiles() if t.requires_target), None)
            if src is not None:
                slot = self.sim.dungeon.belt.index_of(src)
                if slot >= 0:
                    cancel_slot = slot
        return decode_action_id(action_idx, phase=p, cancel_target_slot=cancel_slot)

    def encode_obs(self, state: Optional[Dict[str, Any]] = None) -> Dict[str, np.ndarray]:
        if state is None:
            state = self.sim.get_state()
        d = self.sim.dungeon
        dungeon_deck_ids = [t.id for t in d.dungeon_deck] if d is not None else None
        next_tile = (
            self.sim._serialize_tile_core(d.dungeon_deck[0])
            if (d is not None and len(d.dungeon_deck) > 0)
            else None
        )
        remaining_deck_summary: Optional[Dict[str, float]] = None
        if d is not None:
            rem_armor_block = 0.0
            rem_heal = 0.0
            rem_hazards = 0.0
            rem_mon_hp = 0.0
            n_mon = 0
            n_item_blessing = 0
            boss_in_deck = 0.0
            cardoso_present = False
            for t in d.dungeon_deck:
                if t.is_monster:
                    n_mon += 1
                    rem_mon_hp += float(max(0, t.hp.current))
                    if t.is_boss:
                        boss_in_deck = 1.0
                    if t.id == "Cardoso":
                        cardoso_present = True
                else:
                    is_haz = t.is_curse or t.id in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
                    if is_haz:
                        rem_hazards += 1.0
                    else:
                        n_item_blessing += 1
                        blk_t = get_tile_block_added(t, self.sim)
                        if blk_t > 0:
                            rem_armor_block += float(blk_t) * float(max(1, t.durability.max))
                        if t.id == "BlessingOfHealth":
                            rem_heal += 4.0
                        else:
                            rem_heal += float(max(0, t.heal_amount + max(0, t.health_bonus_on_acquire)))
            n_tot = max(1, len(d.dungeon_deck))
            boss_on_board = 0.0
            perfect_storm_on_board = 0.0
            board_mon = 0
            board_useful_items = 0
            for bt in d.board.tiles:
                if bt is None:
                    continue
                if bt.is_monster:
                    board_mon += 1
                    if bt.is_boss:
                        boss_on_board = 1.0
                    if bt.id == "Cardoso":
                        cardoso_present = True
                else:
                    is_haz_b = bt.is_curse or bt.id in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
                    if not is_haz_b:
                        board_useful_items += 1
                    if bt.id == "PerfectStorm":
                        perfect_storm_on_board = 1.0
            belt_useful_items = sum(
                1
                for bt in d.belt.tiles
                if bt is not None
                and not bt.is_curse
                and bt.id not in ("Megaton", "PerfectStorm", "ToxicBlood", "Doom")
            )
            holding_toxic_blood = 1.0 if any(bt is not None and bt.id == "ToxicBlood" for bt in d.belt.tiles) else 0.0
            doom_in_belt = float(sum(1 for bt in d.belt.tiles if bt is not None and bt.id == "Doom"))
            remaining_deck_summary = {
                "rem_armor_block": rem_armor_block,
                "rem_heal": rem_heal,
                "rem_hazards": rem_hazards,
                "rem_mon_hp": rem_mon_hp,
                "rem_mon_frac": float(n_mon) / float(n_tot),
                "rem_item_frac": float(n_item_blessing) / float(n_tot),
                "boss_in_deck": boss_in_deck,
                "boss_on_board": boss_on_board,
                "cardoso_needs_toxic_blood": 1.0 if (cardoso_present and holding_toxic_blood < 0.5) else 0.0,
                "holding_toxic_blood": holding_toxic_blood,
                "doom_in_belt": doom_in_belt,
                "perfect_storm_on_board": perfect_storm_on_board,
                "unused_items_total": float(n_item_blessing + board_useful_items + belt_useful_items),
                "monsters_remaining_total": float(n_mon + board_mon),
            }
        selected_slot = d.board.selected_slot if (d is not None and d.board.selected_slot is not None) else None
        if selected_slot is None and d is not None and d.battle is not None:
            selected_slot = d.battle.monster_slot
        battle_preview = self._compute_battle_preview()
        belt_toggle_previews = self._compute_belt_toggle_previews(battle_preview)
        salamander_available = float(
            d is not None and any(pk.id == "Salamander" and not pk.salamander_used for pk in d.hero.perks)
        )
        hub_shop_items = None
        if self.unified_hub and self.sim.phase == "BetweenDungeonHub" and self.sim.meta is not None:
            m = self.sim.meta
            hub_shop_items = [
                {
                    "index": idx,
                    "gemCost": self.catalog.shop_cost_for_tile_id(it.id, m.prestige_level),
                    "affordable": m.gems >= self.catalog.shop_cost_for_tile_id(it.id, m.prestige_level),
                    "tile": self.sim._serialize_tile_core(it),
                }
                if it is not None
                else None
                for idx, it in enumerate(m.shop_items)
            ]
        battle_projections = calc_board_monster_projections(self.sim, self.catalog) if d is not None else None
        flee_preview = (
            calc_flee_vs_stay_preview(self.sim, self.catalog, battle_projections=battle_projections)
            if (d is not None and d.battle is not None)
            else None
        )
        acquirable_board_slots: Optional[List[bool]] = None
        unified_belt_mask_info: Optional[Dict[str, Any]] = None
        if self.unified_board and d is not None:
            acquirable_board_slots = [
                bool(t is not None and (not t.is_monster) and self.sim._can_acquire_board_tile(t))
                for t in d.board.tiles[:9]
            ]
            unified_belt_mask_info = self._unified_belt_mask_info()
        obs = encode_state_dict(
            state=state,
            catalog=self.catalog,
            vocab=self.vocab,
            dungeon_deck_ids=dungeon_deck_ids,
            battle_preview=battle_preview,
            selected_board_slot=selected_slot,
            extra_global={"salamander_available": salamander_available},
            hub_shop_items=hub_shop_items,
            unified_hub=self.unified_hub,
            belt_toggle_previews=belt_toggle_previews,
            next_tile=next_tile,
            remaining_deck_summary=remaining_deck_summary,
            battle_projections=battle_projections,
            unified_board=self.unified_board,
            flee_preview=flee_preview,
            acquirable_board_slots=acquirable_board_slots,
            unified_belt_mask_info=unified_belt_mask_info,
        )
        obs["action_mask"] = self._apply_anti_loop_mask(obs["action_mask"])
        return obs

    def _build_info(
        self,
        entered_new_dungeon: bool = False,
        cleared_dungeon: bool = False,
        gems_earned_on_clear: int = 0,
        boss_encounter_id: Optional[str] = None,
        boss_died_id: Optional[str] = None,
        boss_cleared_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        assert self.sim.meta is not None
        m = self.sim.meta
        d = self.sim.dungeon
        hero_hp = d.hero.hp.current if d is not None else m.hero.hp.current
        hero_max_hp = d.hero.hp.max if d is not None else m.hero.hp.max
        return {
            "dungeon_idx": int(m.current_dungeon_index),
            "dungeons_completed": int(m.dungeons_completed),
            "monsters_killed": int(m.monsters_defeated),
            "victory": self.sim.phase == "RunOverVictory",
            "defeat": self.sim.phase == "RunOverDefeat",
            "phase": self.sim.phase,
            "hero_hp": int(hero_hp),
            "hero_max_hp": int(hero_max_hp),
            "gems": int(m.gems),
            "gems_earned_on_clear": int(gems_earned_on_clear),
            "entered_new_dungeon": bool(entered_new_dungeon),
            "cleared_dungeon": bool(cleared_dungeon),
            "boss_encounter_id": boss_encounter_id,
            "boss_died_id": boss_died_id,
            "boss_cleared_id": boss_cleared_id,
        }

    def reset(
        self,
        seed: Optional[int] = None,
        snapshot: Optional[KrumitSimulator] = None,
    ) -> Dict[str, np.ndarray]:
        if snapshot is not None:
            self.sim = snapshot.clone()
        else:
            self.sim.reset(
                seed=seed,
                hero=self.hero_class,
                hero_level=self.hero_level,
                prestige_level=self.prestige_level,
            )
        self._auto_advance()
        self.steps = 0
        self.consecutive_noop_steps = 0
        self.reversible_steps = 0
        self._dead_select_slots.clear()
        self._cancelled_battle_slots.clear()
        self._cancelled_replace_slots.clear()
        self._recent_toggle_states.clear()
        self._last_action_id = None
        assert self.sim.meta is not None
        cur_idx = int(self.sim.meta.current_dungeon_index)
        self._last_entered_dungeon_idx = cur_idx if self.sim.phase == "ActiveDungeonBoard" else cur_idx - 1
        self._dungeon_init_mon_hp = max(1, self._total_remaining_monster_hp())
        self._prev_hp_phi = 0.0
        self._captured_boss_guids.clear()
        self._init_boss_watermarks()
        self._active_boss_id = self._find_dungeon_boss_id()
        return self.encode_obs()

    def step(
        self, action_idx: int, encode_obs: bool = True
    ) -> Tuple[Optional[Dict[str, np.ndarray]], float, bool, bool, Dict[str, Any]]:
        assert self.sim.meta is not None
        if self.sim.phase in ("RunOverVictory", "RunOverDefeat"):
            obs = self.encode_obs() if encode_obs else None
            return obs, 0.0, True, False, self._build_info(False)

        prev_dc = self.sim.meta.dungeons_completed
        prev_idx = int(self.sim.meta.current_dungeon_index)
        prev_active_boss_id = self._active_boss_id
        prev_mk = self.sim.meta.monsters_defeated
        prev_gems = self.sim.meta.gems
        prev_fp = self._fingerprint()
        prev_prog_fp = self._progress_fingerprint()
        pre_phase = self.sim.phase
        pre_d = self.sim.dungeon
        pre_battle_slot = (
            int(pre_d.battle.monster_slot)
            if (pre_d is not None and pre_d.battle is not None)
            else -1
        )
        pre_replace_slot = (
            int(self.sim._pending_replace_board_slot)
            if (pre_phase == "ReplaceBeltTile" and self.sim._pending_replace_board_slot is not None)
            else -1
        )
        pre_toggle_key = (
            (pre_phase, pre_battle_slot, tuple(sorted(pre_d.belt.selected_slots)))
            if pre_d is not None
            else None
        )

        action_dict = self.decode_action(action_idx)
        atype = action_dict.get("type")
        if self.unified_hub and self.sim.phase == "BetweenDungeonHub":
            if atype in ("shop_buy", "shop_reroll"):
                self.sim.step({"type": "open_shop"})
                self.sim.step(action_dict)
                self._auto_advance()
                if self.sim.phase == "Shop":
                    self.sim.step({"type": "close_shop"})
            elif atype == "deck_trash":
                self.sim.step({"type": "open_deck"})
                self.sim.step(action_dict)
                if self.sim.phase == "DeckView":
                    self.sim.step({"type": "close_deck"})
            else:
                self.sim.step(action_dict)
        elif self.unified_board and pre_phase == "ActiveDungeonBoard":
            if atype == "select_board":
                slot = int(action_dict["slot"])
                pre_tile = (
                    pre_d.board.tiles[slot]
                    if (pre_d is not None and 0 <= slot < 9)
                    else None
                )
                self.sim.step(action_dict)
                if (
                    pre_tile is not None
                    and not pre_tile.is_monster
                    and self.sim.phase == "BoardTileAcquireOrDiscard"
                ):
                    self.sim.step({"type": "acquire_tile"})
            elif atype == "discard_board":
                slot = int(action_dict["slot"])
                self.sim.step({"type": "select_board", "slot": slot})
                if self.sim.phase == "BoardTileAcquireOrDiscard":
                    self.sim.step({"type": "discard_tile"})
            elif atype == "confirm_belt":
                slot = int(action_dict["slot"])
                conflicts = _find_clearable_conflicts_on_board(self.sim, slot)
                if conflicts:
                    for cs in conflicts:
                        self.sim.step({"type": "toggle_belt", "slot": cs})
                if self.sim.dungeon is not None and not self.sim.dungeon.belt.is_slot_selected(slot):
                    self.sim.step({"type": "toggle_belt", "slot": slot})
                if self.sim.phase == "BoardBeltConfirm":
                    self.sim.step({"type": "confirm_belt", "slot": slot})
            elif atype == "toggle_belt":
                slot = int(action_dict["slot"])
                conflicts = _find_clearable_conflicts_on_board(self.sim, slot)
                if conflicts:
                    for cs in conflicts:
                        self.sim.step({"type": "toggle_belt", "slot": cs})
                self.sim.step(action_dict)
            else:
                self.sim.step(action_dict)
        elif self.unified_board and pre_phase == "ActiveBattle" and atype == "confirm_belt":
            slot = int(action_dict["slot"])
            if self.sim.dungeon is not None and not self.sim.dungeon.belt.is_slot_selected(slot):
                self.sim.step({"type": "toggle_belt", "slot": slot})
            if (
                self.sim.phase == "ActiveBattle"
                and self.sim.dungeon is not None
                and self.sim.dungeon.belt.is_slot_selected(slot)
            ):
                self.sim.step(action_dict)
        else:
            self.sim.step(action_dict)

        if atype == "select_board" and self.sim.phase == "BoardTileAcquireOrDiscard":
            legal_types = {a.get("type") for a in self.sim.legal_actions()}
            if "acquire_tile" not in legal_types and "discard_tile" not in legal_types:
                self._dead_select_slots.add(int(action_dict["slot"]))
        elif pre_phase == "ActiveBattle" and atype == "cancel_battle" and pre_battle_slot >= 0:
            self._cancelled_battle_slots.add(pre_battle_slot)
        elif pre_phase == "ReplaceBeltTile" and atype == "cancel_replace" and 0 <= pre_replace_slot < 9:
            self._cancelled_replace_slots.add(pre_replace_slot)
        elif atype == "toggle_belt":
            self._cancelled_battle_slots.clear()
        self._auto_advance()

        self.steps += 1
        self._last_action_id = int(action_idx)
        cur_fp = self._fingerprint()
        if cur_fp == prev_fp:
            self.consecutive_noop_steps += 1
        else:
            self.consecutive_noop_steps = 0

        cur_prog_fp = self._progress_fingerprint()
        if cur_prog_fp == prev_prog_fp:
            self.reversible_steps += 1
            if pre_toggle_key is not None and atype == "toggle_belt":
                self._recent_toggle_states.add(pre_toggle_key)
            if self.sim.dungeon is not None and self.sim.phase == "ActiveBattle" and self.sim.dungeon.battle is not None:
                self._recent_toggle_states.add(
                    (
                        self.sim.phase,
                        int(self.sim.dungeon.battle.monster_slot),
                        tuple(sorted(self.sim.dungeon.belt.selected_slots)),
                    )
                )
        else:
            self.reversible_steps = 0
            self._dead_select_slots.clear()
            self._cancelled_battle_slots.clear()
            self._cancelled_replace_slots.clear()
            self._recent_toggle_states.clear()

        delta_dc = self.sim.meta.dungeons_completed - prev_dc
        delta_mk = self.sim.meta.monsters_defeated - prev_mk
        gems_earned_on_clear = max(0, self.sim.meta.gems - prev_gems) if delta_dc > 0 else 0
        if delta_dc > 0:
            clear_bonus = (
                (1.0 + 0.5 * float(prev_dc)) * float(delta_dc)
                if self.progressive_tier_reward
                else 1.5 * float(delta_dc)
            )
        else:
            clear_bonus = 0.0

        reward = (
            -0.0005
            + clear_bonus
            + self.kill_reward * float(delta_mk)
            + self.gem_clear_reward_coef * float(gems_earned_on_clear)
        )
        if self.sim.phase == "RunOverVictory":
            reward += 10.0

        terminated = self.sim.phase in ("RunOverVictory", "RunOverDefeat")
        truncated = (not terminated) and (
            self.steps >= self.max_steps or self.reversible_steps >= 20
        )
        if truncated:
            reward -= 1.0

        cur_idx = int(self.sim.meta.current_dungeon_index)
        entered_new_dungeon = False
        if self.sim.phase == "ActiveDungeonBoard" and cur_idx > self._last_entered_dungeon_idx:
            entered_new_dungeon = True
            self._last_entered_dungeon_idx = cur_idx
        cleared_dungeon = (delta_dc > 0) and (not terminated)

        if self.hp_shaping_coef > 0.0:
            if delta_dc > 0:
                hp_delta = max(0.0, self.hp_shaping_coef - self._prev_hp_phi)
                reward += hp_delta
                self._prev_hp_phi = 0.0
                self._dungeon_init_mon_hp = max(1, self._total_remaining_monster_hp())
            elif entered_new_dungeon:
                self._dungeon_init_mon_hp = max(1, self._total_remaining_monster_hp())
                self._prev_hp_phi = 0.0
            elif self.sim.dungeon is not None:
                cur_rem = self._total_remaining_monster_hp()
                cur_phi = self.hp_shaping_coef * (
                    1.0 - min(1.0, float(cur_rem) / float(max(1, self._dungeon_init_mon_hp)))
                )
                hp_delta = max(-0.05, cur_phi - self._prev_hp_phi)
                reward += hp_delta
                self._prev_hp_phi = cur_phi

        if self.boss_dmg_shaping_coef > 0.0:
            if delta_dc > 0:
                for guid, (prev_min, max_hp) in list(self._boss_min_hp_seen.items()):
                    if prev_min > 0:
                        reward += self.boss_dmg_shaping_coef * float(prev_min) / float(max(1, max_hp))
                self._init_boss_watermarks()
            elif entered_new_dungeon:
                self._init_boss_watermarks()
            elif self.sim.dungeon is not None:
                d_cur = self.sim.dungeon
                alive_targets: Dict[str, Any] = {}
                for t in d_cur.board.tiles:
                    if t is not None and t.is_monster and (t.is_boss or t.hp.max >= 20):
                        alive_targets[t.guid] = t
                for t in d_cur.dungeon_deck:
                    if t is not None and t.is_monster and (t.is_boss or t.hp.max >= 20):
                        alive_targets[t.guid] = t
                for guid, t in alive_targets.items():
                    if guid not in self._boss_min_hp_seen:
                        mhp = max(1, int(t.hp.max))
                        self._boss_min_hp_seen[guid] = (mhp, mhp)
                    prev_min, max_hp = self._boss_min_hp_seen[guid]
                    cur_hp = max(0, int(t.hp.current))
                    if cur_hp < prev_min:
                        reward += self.boss_dmg_shaping_coef * float(prev_min - cur_hp) / float(max(1, max_hp))
                        self._boss_min_hp_seen[guid] = (cur_hp, max_hp)
                for guid, (prev_min, max_hp) in list(self._boss_min_hp_seen.items()):
                    if guid not in alive_targets and prev_min > 0:
                        reward += self.boss_dmg_shaping_coef * float(prev_min) / float(max(1, max_hp))
                        self._boss_min_hp_seen[guid] = (0, max_hp)

        if delta_dc > 0 or entered_new_dungeon:
            self._active_boss_id = self._find_dungeon_boss_id()

        boss_encounter_id: Optional[str] = None
        if (
            not terminated
            and not truncated
            and self.sim.phase == "ActiveDungeonBoard"
            and 2 <= cur_idx <= 8
            and self.sim.dungeon is not None
            and self.sim.dungeon.hero.hp.current >= 3
        ):
            for bt in self.sim.dungeon.board.tiles:
                if (
                    bt is not None
                    and bt.is_monster
                    and bt.is_boss
                    and bt.guid not in self._captured_boss_guids
                ):
                    self._captured_boss_guids.add(bt.guid)
                    boss_encounter_id = bt.id
                    break

        boss_cleared_id: Optional[str] = (
            prev_active_boss_id
            if (delta_dc > 0 and prev_active_boss_id is not None and 2 <= prev_idx <= 8)
            else None
        )
        boss_died_id: Optional[str] = None
        if terminated and self.sim.phase == "RunOverDefeat" and self.sim.dungeon is not None:
            d_end = self.sim.dungeon
            if d_end.battle is not None:
                mb = d_end.board.tiles[d_end.battle.monster_slot]
                if mb is not None and mb.is_monster and mb.is_boss:
                    boss_died_id = mb.id
            if boss_died_id is None:
                for bt in d_end.board.tiles:
                    if bt is not None and bt.is_monster and bt.is_boss:
                        boss_died_id = bt.id
                        break

        obs = self.encode_obs() if encode_obs else None
        info = self._build_info(
            entered_new_dungeon=entered_new_dungeon,
            cleared_dungeon=cleared_dungeon,
            gems_earned_on_clear=gems_earned_on_clear,
            boss_encounter_id=boss_encounter_id,
            boss_died_id=boss_died_id,
            boss_cleared_id=boss_cleared_id,
        )
        return obs, float(reward), terminated, truncated, info
