"""Tier 2 Live Oracle Coverage Testing against headless krumit.app (KrumitBridge /test_scenario)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from client.krumit_client import KrumitClient, launch_headless_game
from sim.engine import KrumitSimulator
from sim.models import Catalog


def _slot_map(belt_obj: Dict[str, Any]) -> List[Optional[Tuple[Any, ...]]]:
    out: List[Optional[Tuple[Any, ...]]] = [None, None, None, None]
    for s in belt_obj.get("slots", []):
        if s is None:
            continue
        idx = s["slot"]
        tile = s.get("tile")
        if tile is None:
            out[idx] = None
        else:
            out[idx] = (
                tile["id"],
                tile.get("durability"),
                bool(s.get("isSelected", False)),
                bool(s.get("canActivate", False)),
            )
    return out


def _board_summary(board_list: List[Any]) -> List[Optional[Tuple[Any, ...]]]:
    out: List[Optional[Tuple[Any, ...]]] = []
    for slot_obj in board_list:
        if slot_obj is None:
            out.append(None)
        else:
            tile = slot_obj.get("tile")
            if tile is None:
                out.append(None)
            else:
                m = tile.get("monster")
                out.append(
                    (
                        tile["id"],
                        m["hp"] if m else None,
                        m["armor"] if m else None,
                        m["block"] if m else None,
                        bool(slot_obj.get("isDefended", tile.get("isDefended", False))),
                    )
                )
    return out


def _battle_summary(battle: Optional[Dict[str, Any]]) -> Optional[Tuple[Any, ...]]:
    if battle is None:
        return None
    m = battle.get("monster") or {}
    return (
        battle.get("monsterSlot"),
        battle.get("monsterId"),
        m.get("hp"),
        m.get("armor"),
        m.get("block"),
        bool(m.get("isStunned", False)),
        bool(m.get("isFrozen", False)),
        bool(battle.get("hasHeroAttackedAtLeastOnce", False)),
    )


def diff_states(sim_state: Dict[str, Any], rec_state: Dict[str, Any]) -> List[str]:
    diffs: List[str] = []
    s_phase = sim_state.get("phase")
    r_phase = rec_state.get("phase")
    if s_phase != r_phase:
        diffs.append(f"phase: sim={s_phase!r} != rec={r_phase!r}")

    sd = sim_state.get("dungeon")
    rd = rec_state.get("dungeon")
    if (sd is None) != (rd is None):
        diffs.append(f"dungeon presence: sim={sd is not None} != rec={rd is not None}")
        return diffs
    if sd is None or rd is None:
        return diffs

    sh = sd["hero"]
    rh = rd["hero"]
    s_hero = (sh["hp"], sh["maxHp"], sh["attack"], sh["block"], sh.get("thorns", 0))
    r_hero = (rh["hp"], rh["maxHp"], rh["attack"], rh["block"], rh.get("thorns", 0))
    if s_hero != r_hero:
        diffs.append(f"hero(hp,max,atk,blk,thorns): sim={s_hero} != rec={r_hero}")

    if sd["gold"] != rd["gold"]:
        diffs.append(f"gold: sim={sd['gold']} != rec={rd['gold']}")

    s_board = _board_summary(sd["board"])
    r_board = _board_summary(rd["board"])
    if s_board != r_board:
        diffs.append(f"board: sim={s_board} != rec={r_board}")

    s_belt = _slot_map(sd["belt"])
    r_belt = _slot_map(rd["belt"])
    if s_belt != r_belt:
        diffs.append(f"belt: sim={s_belt} != rec={r_belt}")

    s_bat = _battle_summary(sd.get("battle"))
    r_bat = _battle_summary(rd.get("battle"))
    if s_bat != r_bat:
        diffs.append(f"battle: sim={s_bat} != rec={r_bat}")

    return diffs


def _action_key(a: Dict[str, Any]) -> Tuple[Any, ...]:
    return (a.get("type"), a.get("slot"))


def _scenario(
    name: str,
    setup: Dict[str, Any],
    actions: List[Dict[str, Any]],
    *,
    check_legal_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[str]]] = None,
) -> Dict[str, Any]:
    return {
        "name": name,
        "setup": setup,
        "actions": actions,
        "check_legal_fn": check_legal_fn,
    }


def build_scenarios() -> List[Dict[str, Any]]:
    """Build ~46 focused differential test scenarios covering late-game cards, perks, and bosses."""
    scenarios: List[Dict[str, Any]] = []

    # --- Group 1: Weapons & Combat ---
    scenarios.append(_scenario(
        "spear_piercing_vs_armor",
        {"board": [None]*6 + ["AncientSkeleton", None, None], "belt": ["Spear"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "goat_axe_quick_vs_gobloid",
        {"board": [None]*6 + ["Gobloid", None, None], "belt": ["GoatAxe"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "butchers_cleaver_full_vs_damaged",
        {"board": [None]*6 + ["Skeleton", None, None], "belt": ["ButchersCleaver"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "spiked_club_self_damage",
        {"heroHp": 10, "board": [None]*6 + ["Skeleton", None, None], "belt": ["SpikedClub"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "tentacle_scales_over_rounds",
        {"heroHp": 20, "heroMaxHp": 20, "board": [None]*6 + ["SkeletonKing", None, None], "belt": ["Tentacle"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "smashgud_stuns_and_buffs",
        {"heroHp": 20, "heroMaxHp": 20, "board": [None]*6 + ["Bear", None, None], "belt": ["Smashgud"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "crossbow_top_and_mid_row",
        {
            "board": ["Skeleton", None, None, "Skeleton", None, None, "Skeleton", None, None],
            "belt": ["Crossbow"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 0},
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 3},
        ],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))
    scenarios.append(_scenario(
        "longbow_top_row_only",
        {
            "board": ["Skeleton", None, None, "Skeleton", None, None, "Skeleton", None, None],
            "belt": ["Longbow"],
        },
        [{"type": "toggle_belt", "slot": 0}, {"type": "target_board", "slot": 0}],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))

    # --- Group 2: Armor & Parry ---
    scenarios.append(_scenario(
        "plate_armor_cost_scales_with_belt",
        {"gold": 12, "board": ["Skeleton", None, None, None, None, None, "PlateArmor", None, None], "belt": ["ShortSword", "ChainMail"]},
        [{"type": "select_board", "slot": 6}, {"type": "acquire_tile"}],
    ))
    scenarios.append(_scenario(
        "plate_helm_blocks_weapons_and_parries",
        {"board": [None]*6 + ["Skeleton", None, None], "belt": ["ShortSword", "PlateHelm"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 1},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "spiked_shield_thorns",
        {"board": [None]*6 + ["Skeleton", None, None], "belt": ["SpikedShield"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "lionguard_low_attack_zero_block",
        {"board": [None]*6 + ["Skeleton", None, None], "belt": ["Lionguard"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "lionguard_high_attack_full_block",
        {"board": [None]*6 + ["RoyalGuardElite", None, None], "belt": ["Lionguard"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "lords_helm_gold_cost",
        {"gold": 3, "board": [None]*6 + ["Skeleton", None, None], "belt": ["LordsHelm"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "miners_hat_parry_gold",
        {"gold": 1, "board": [None]*6 + ["Skeleton", None, None], "belt": ["MinersHat"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "oniguard_helm_heal_after_attack",
        {"heroHp": 4, "heroMaxHp": 10, "heroBaseAttack": 3, "board": [None]*6 + ["Skeleton", None, None], "belt": ["OniguardHelm"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))

    # --- Group 3: Abilities & Potions ---
    scenarios.append(_scenario(
        "parry_ability_blocks_and_stuns",
        {"board": [None]*6 + ["RoyalGuardElite", None, None], "belt": ["Parry", "ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "body_slam_deals_block_and_exhausts_armor",
        {"board": [None]*6 + ["Skeleton", None, None], "belt": ["BodySlam", "ChainMail"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
        ],
    ))
    scenarios.append(_scenario(
        "iron_skin_health_cost_and_block",
        {"heroHp": 10, "board": [None]*6 + ["Skeleton", None, None], "belt": ["IronSkin"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "cleave_bottom_row",
        {"board": [None, None, None, "Skeleton", None, None, "Skeleton", "Gobloid", "Peasant"], "belt": ["Cleave"]},
        [{"type": "toggle_belt", "slot": 0}, {"type": "confirm_belt", "slot": 0}],
    ))
    scenarios.append(_scenario(
        "execute_damaged_nonboss",
        {"board": [None]*6 + ["Bear", None, None], "belt": ["Execute", "ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "flee_battle"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
        ],
    ))
    scenarios.append(_scenario(
        "crowbar_strips_armor_and_spawns_plate_armor",
        {"heroHp": 6, "heroMaxHp": 10, "perks": ["Sturdy"], "board": [None]*6 + ["RoyalGuard", None, None], "belt": ["Crowbar"]},
        [{"type": "toggle_belt", "slot": 0}, {"type": "target_board", "slot": 6}],
    ))
    scenarios.append(_scenario(
        "flex_and_sharpen_instant_tiles",
        {"gold": 12, "board": ["Skeleton", None, None, None, None, None, "Flex", "Sharpen", "ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 8},
            {"type": "acquire_tile"},
        ],
    ))
    scenarios.append(_scenario(
        "liquid_armor_potion",
        {"board": [None]*6 + ["Skeleton", None, None], "belt": ["LiquidArmor"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "potion_of_regeneration_heals_on_spawn",
        {
            "heroHp": 5,
            "heroMaxHp": 10,
            "gold": 10,
            "board": [None]*6 + ["ShortSword", None, None],
            "belt": ["PotionOfRegeneration"],
            "deck": ["Skeleton"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
        ],
    ))

    # --- Group 4: Perks ---
    scenarios.append(_scenario(
        "warmonger_and_berserker_two_weapons",
        {"perks": ["Warmonger", "Berserker"], "board": [None]*6 + ["Bear", None, None], "belt": ["ShortSword", "ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 1},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "cautious_adds_block_and_disables_parry",
        {"perks": ["Cautious"], "board": [None]*6 + ["Skeleton", None, None], "belt": ["ShortSword", "ChainMail"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 1},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "thorny_perk_when_block_ge_4",
        {"perks": ["Thorny"], "board": [None]*6 + ["RoyalGuardElite", None, None], "belt": ["PlateHelm"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "fencer_perk_heals_on_parry",
        {"heroHp": 5, "heroMaxHp": 10, "perks": ["Fencer"], "board": [None]*6 + ["Skeleton", None, None], "belt": ["ChainMail"]},
        [{"type": "select_board", "slot": 6}, {"type": "toggle_belt", "slot": 0}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "valiant_perk_six_monsters",
        {
            "perks": ["Valiant"],
            "board": ["Skeleton", "Skeleton", "Skeleton", "Skeleton", "Skeleton", "Skeleton", "Bear", None, None],
        },
        [{"type": "select_board", "slot": 6}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "scrapper_giantslayer_reaper",
        {
            "heroHp": 20,
            "heroMaxHp": 20,
            "perks": ["Scrapper", "Giantslayer", "Reaper"],
            "board": [None]*6 + ["AncientSkeleton", "SkeletonKing", None],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "flee_battle"},
            {"type": "select_board", "slot": 7},
            {"type": "attack"},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "one_armed_perk_cost_and_single_equip",
        {"gold": 5, "perks": ["OneArmed"], "board": [None]*6 + ["ChainMail", "Skeleton", None], "belt": ["ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 7},
            {"type": "toggle_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 1},
        ],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))
    scenarios.append(_scenario(
        "greedy_and_packrat_perks",
        {
            "heroHp": 10,
            "heroMaxHp": 10,
            "gold": 5,
            "perks": ["GreedyPerk", "PackRat"],
            "board": ["Skeleton", None, None, None, None, None, "ShortSword", "ShortSword", None],
            "belt": ["ChainMail", "ChainMail"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 2},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "martial_artist_and_peaceful_perks",
        {"heroHp": 16, "heroMaxHp": 20, "perks": ["MartialArtist", "Peaceful"], "board": [None]*6 + ["SkeletonKing", None, None], "belt": ["ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "survivor_and_vampire_perks",
        {"heroHp": 4, "heroMaxHp": 10, "heroBaseAttack": 6, "perks": ["Survivor", "Vampire"], "board": [None]*6 + ["Skeleton", "Skeleton", None]},
        [{"type": "select_board", "slot": 6}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "hornet_and_chill_perks",
        {"heroHp": 20, "heroMaxHp": 20, "perks": ["Hornet", "Chill"], "board": [None]*6 + ["Bear", None, None], "belt": ["ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "salamander_fatal_revive",
        {"heroHp": 2, "heroMaxHp": 10, "perks": ["Salamander"], "board": [None]*6 + ["RoyalGuardElite", None, None]},
        [{"type": "select_board", "slot": 6}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "scaredy_cat_flee_block",
        {"heroHp": 20, "heroMaxHp": 20, "perks": ["ScaredyCat"], "board": [None]*6 + ["Bear", "Skeleton", None]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "flee_battle"},
            {"type": "select_board", "slot": 7},
            {"type": "attack"},
        ],
    ))

    # --- Group 5: Monsters & Late-Game Bosses ---
    scenarios.append(_scenario(
        "royal_guard_blocks_weapons_from_board",
        {"board": [None]*6 + ["RoyalGuard", "Skeleton", None], "belt": ["ShortSword", "ChainMail"]},
        [{"type": "select_board", "slot": 7}, {"type": "toggle_belt", "slot": 1}],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))
    scenarios.append(_scenario(
        "royal_guard_elite_defender_row_guard",
        {"board": [None]*6 + ["RoyalGuardElite", "Skeleton", None]},
        [{"type": "select_board", "slot": 6}],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))
    scenarios.append(_scenario(
        "slime_and_viking_battle_restrictions",
        {"board": [None]*6 + ["Slime", "Viking", None], "belt": ["ShortSword", "ChainMail"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "cancel_battle"},
            {"type": "select_board", "slot": 7},
            {"type": "toggle_belt", "slot": 0},
        ],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))
    scenarios.append(_scenario(
        "wind_runner_flying_round_1_only",
        {"heroHp": 20, "heroMaxHp": 20, "board": [None]*6 + ["WindRunner", None, None], "belt": ["ShortSword"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "biker_enrage",
        {"heroHp": 30, "heroMaxHp": 30, "board": [None]*6 + ["Biker", None, None]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "attack"},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "treant_self_destruct_at_zero_armor",
        {"heroHp": 20, "heroMaxHp": 20, "heroBaseAttack": 12, "board": [None]*6 + ["Treant", "Skeleton", None]},
        [{"type": "select_board", "slot": 6}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "cococat_same_row_penalty",
        {"heroHp": 10, "gold": 10, "board": [None]*6 + ["Cococat", "ShortSword", None]},
        [{"type": "select_board", "slot": 7}, {"type": "acquire_tile"}],
    ))
    scenarios.append(_scenario(
        "skeleton_king_scales_board_and_deck",
        {
            "heroBaseAttack": 6,
            "board": [None]*6 + ["Skeleton", "SkeletonKing", None],
            "deck": ["SkeletonKing"],
        },
        [{"type": "select_board", "slot": 6}, {"type": "attack"}],
    ))
    scenarios.append(_scenario(
        "toxic_blood_reduces_healing",
        {"heroHp": 5, "heroMaxHp": 10, "gold": 10, "board": ["Skeleton", None, None, None, None, None, "ToxicBlood", "MinorHealth", None]},
        [
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
        ],
    ))
    scenarios.append(_scenario(
        "elmer_stunned_and_treant_death",
        {
            "heroHp": 20,
            "heroMaxHp": 20,
            "heroBaseAttack": 12,
            "board": [None]*6 + ["Treant", "Elmer", None],
            "belt": ["Smashgud"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
            {"type": "select_board", "slot": 7},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "the_exile_solitary_only",
        {"heroBaseAttack": 6, "board": [None]*6 + ["TheExile", "Skeleton", None]},
        [
            {"type": "select_board", "slot": 7},
            {"type": "attack"},
            {"type": "select_board", "slot": 6},
        ],
        check_legal_fn=lambda sim_s, rec_s: (
            None
            if {_action_key(a) for a in sim_s["legalActions"]} == {_action_key(a) for a in rec_s["legalActions"]}
            else f"legalActions diff: sim={sim_s['legalActions']} rec={rec_s['legalActions']}"
        ),
    ))
    scenarios.append(_scenario(
        "dragon_flyaway_threshold_60",
        {"heroHp": 30, "heroMaxHp": 30, "heroBaseAttack": 10, "board": [None]*6 + ["Dragon", None, None], "deck": ["Skeleton"]},
        [
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
        ],
    ))
    scenarios.append(_scenario(
        "uberlich_adds_doom_to_belt",
        {"heroHp": 30, "heroMaxHp": 30, "board": [None]*6 + ["Uberlich", None, None]},
        [{"type": "select_board", "slot": 6}, {"type": "attack"}],
    ))

    return scenarios


def run_oracle_suite() -> Tuple[int, int, List[str]]:
    catalog = Catalog.load()
    scenarios = build_scenarios()
    passed = 0
    failures: List[str] = []

    with launch_headless_game(log_path=ROOT_DIR / "logs" / "oracle_headless.log") as _proc:
        with KrumitClient(timeout=15.0) as client:
            client.wait_for_server(timeout=45.0)
            client.set_speed(time_scale=8.0, animation_speed=10.0, skip_tutorials=True)

            for idx, sc in enumerate(scenarios):
                name = sc["name"]
                setup = sc["setup"]
                actions = sc["actions"]
                check_legal_fn = sc["check_legal_fn"]

                try:
                    resp = client.test_scenario(setup)
                    if not resp.get("ok"):
                        failures.append(f"[{idx+1}/{len(scenarios)}] {name}: /test_scenario error: {resp}")
                        print(failures[-1])
                        continue

                    time.sleep(0.12)
                    rec_state = client.wait_until_ready(timeout=15.0)
                except Exception as exc:
                    st = None
                    try:
                        st = client.get_state()
                    except Exception:
                        pass
                    msg = f"[FAIL] ({idx+1}/{len(scenarios)}) {name}: init wait error: {exc} (phase={st.get('phase') if st else None}, isBusy={st.get('isBusy') if st else None}, battle={((st.get('dungeon') or {}).get('battle')) is not None if st else None}, selected={st.get('dungeon', {}).get('board') if st and st.get('dungeon') else None})"
                    print(msg)
                    failures.append(msg)
                    continue

                sim = KrumitSimulator(catalog=catalog)
                sim_state = sim.load_scenario(setup)

                diffs = diff_states(sim_state, rec_state)
                if not diffs and check_legal_fn is not None:
                    lmsg = check_legal_fn(sim_state, rec_state)
                    if lmsg:
                        diffs.append(lmsg)

                step_fail: Optional[str] = None
                if diffs:
                    step_fail = f"initial state mismatch: {diffs}"
                else:
                    for s_i, act in enumerate(actions):
                        try:
                            if act.get("type") in ("confirm_belt", "acquire_tile", "discard_tile"):
                                time.sleep(1.05)
                            act_resp = client.act(act)
                            if not act_resp.get("ok", True):
                                step_fail = f"step {s_i} {act} rejected by bridge: {act_resp}"
                                break
                            if act.get("type") == "attack" and name == "lords_helm_gold_cost":
                                time.sleep(0.9)
                            else:
                                time.sleep(0.12)
                            rec_state = client.wait_until_ready(timeout=15.0)
                        except Exception as exc:
                            st = None
                            try:
                                st = client.get_state()
                            except Exception:
                                pass
                            step_fail = f"step {s_i} {act} bridge wait error: {exc} (phase={st.get('phase') if st else None}, isBusy={st.get('isBusy') if st else None})"
                            break
                        sim_state, _, _, _ = sim.step(act)

                        diffs = diff_states(sim_state, rec_state)
                        if not diffs and check_legal_fn is not None:
                            lmsg = check_legal_fn(sim_state, rec_state)
                            if lmsg:
                                diffs.append(lmsg)
                        if diffs:
                            step_fail = f"step {s_i} {act} mismatch: {diffs}"
                            break

                if step_fail is None:
                    passed += 1
                    print(f"[PASS] ({idx+1}/{len(scenarios)}) {name}")
                else:
                    msg = f"[FAIL] ({idx+1}/{len(scenarios)}) {name}: {step_fail}"
                    print(msg)
                    failures.append(msg)

    print(f"\nOracle coverage summary: {passed}/{len(scenarios)} scenarios passed ({100.0 * passed / len(scenarios):.1f}%)")
    return passed, len(scenarios), failures


def test_oracle_coverage() -> None:
    passed, total, failures = run_oracle_suite()
    assert passed == total, f"{len(failures)}/{total} oracle scenarios failed"


if __name__ == "__main__":
    test_oracle_coverage()
