"""Live Unity differential oracle & full-run parity tests for Greybeard (mage).

Covers all 53 Greybeard cards, all 5 mage perks (Arcanist, Anarchist, Battlemage,
Elementalist, Magician), Trap arming/triggering, Burn/Frozen/PushUp/Teleport/Draft
mechanics, plus live full-run replays at P0 and P9.

Automatically backs up and restores ~/Library/Application Support/com.Slothwerks.KrumitsTale.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from client.krumit_client import KrumitClient, launch_headless_game
from sim.engine import KrumitSimulator
from sim.models import Catalog
from tests.test_oracle_coverage import diff_states
from tests.test_replay_parity import _compare_states

SAVE_DIR = Path.home() / "Library" / "Application Support" / "com.Slothwerks.KrumitsTale"
BACKUP_ROOT = ROOT_DIR / "backups"


def _sc(name: str, setup: Dict[str, Any], actions: List[Dict[str, Any]]) -> Dict[str, Any]:
    s = dict(setup)
    s.setdefault("hero", "mage")
    s.setdefault("heroLevel", 5)
    s.setdefault("heroHp", 20)
    s.setdefault("heroMaxHp", 20)
    s.setdefault("gold", 20)
    return {"name": name, "setup": s, "actions": actions}


def build_mage_scenarios() -> List[Dict[str, Any]]:
    scenarios: List[Dict[str, Any]] = []

    # 1. Starter cards + Arcanist + MageRobes
    scenarios.append(_sc(
        "arcanist_and_magerobes_on_ability_acquire",
        {
            "perks": ["Arcanist"],
            "board": [
                "Skeleton", None, None,
                "AncientSkeleton", None, None,
                "Scorch", None, None,
            ],
            "belt": ["MageRobes"],
            "deck": ["Fireball", "Icebolt"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            # Now enter battle with Skeleton (slot 3 after gravity? slot 0 fell to 3) and toggle MageRobes (should be +1 block)
            {"type": "select_board", "slot": 3},
            {"type": "toggle_belt", "slot": 0},
        ],
    ))

    scenarios.append(_sc(
        "scorch_icebolt_fireball_targeted_spells",
        {
            "board": [None] * 6 + ["SkeletonKing", "AncientSkeleton", None],
            "belt": ["Scorch", "Icebolt", "Fireball"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 6},
            {"type": "toggle_belt", "slot": 2},
            {"type": "target_board", "slot": 6},
        ],
    ))

    # 2. Anarchist + Char + Burn gravity tick
    scenarios.append(_sc(
        "anarchist_char_burn_gravity",
        {
            "perks": ["Anarchist"],
            "board": [
                None, None, None,
                "SkeletonKing", None, None,
                "Fireball", None, None,
            ],
            "belt": ["Char"],
            "deck": ["Icebolt", "Scorch"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 3},
            # Discard slot 6 so SkeletonKing falls 1 row and takes Burn(3+1=4) piercing damage!
            {"type": "select_board", "slot": 6},
            {"type": "discard_tile"},
        ],
    ))

    # 3. Battlemage + Elementalist + Snowball + Matches
    scenarios.append(_sc(
        "battlemage_elementalist_snowball_matches",
        {
            "perks": ["Battlemage", "Elementalist"],
            "board": [None] * 6 + ["SkeletonKing", "OracleRod", "FirestarterStaff"],
            "belt": ["Snowball", "Matches"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 6},
            # Attack SkeletonKing (Elementalist +1 atk, Frozen clamps damage to 0)
            {"type": "select_board", "slot": 6},
            {"type": "attack"},
        ],
    ))

    # 4. Magician perk (push mid-row monster up, and push top-row monster back into deck!)
    scenarios.append(_sc(
        "magician_pushup_mid_and_top_row",
        {
            "seed": 22001,
            "perks": ["Magician"],
            "board": [
                "Skeleton", None, None,
                "AncientSkeleton", None, None,
                "SkeletonKing", None, None,
            ],
            "belt": ["Snowball", "Matches"],
            "deck": ["Fireball", "Icebolt", "Scorch"],
        },
        [
            # Target slot 3 (mid row) -> swaps up to slot 0
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 3},
            # Target slot 0 (now AncientSkeleton in top row) -> pushed back into deck + shuffle + spawn!
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 0},
        ],
    ))

    # 5. Meditate (instant) + ApprenticeCap (sets adj abilities base cost to 2)
    scenarios.append(_sc(
        "meditate_and_apprentice_cap",
        {
            "board": [
                None, None, None,
                "Pyroclasm", "ApprenticeCap", "Scorch",
                "Meditate", "Fireball", "Skeleton",
            ],
            "deck": ["Icebolt", "Char", "Zap"],
        },
        [
            {"type": "select_board", "slot": 4},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            # Acquire Fireball (was 2, now 1 after Meditate) to verify cost
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
        ],
    ))

    # 6. TomeOfElementalMagic (Draft abilities cost < 3)
    scenarios.append(_sc(
        "tome_of_elemental_magic_draft",
        {
            "seed": 22002,
            "board": [None] * 6 + ["Skeleton", None, None],
            "belt": ["TomeOfElementalMagic"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            {"type": "pick_draft", "index": 0},
        ],
    ))

    # 7. FirestarterStaff + DragonPaw + Incinerate (Burn NOT removed!)
    scenarios.append(_sc(
        "firestarter_dragonpaw_incinerate",
        {
            "board": [
                None, None, None,
                None, "SkeletonKing", None,
                None, "FirestarterStaff", None,
            ],
            "belt": ["DragonPaw", "Incinerate"],
            "deck": ["Icebolt"],
        },
        [
            # Acquire FirestarterStaff -> burns adjacent SkeletonKing (slot 4) with Burn(2)
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            # SkeletonKing fell to slot 7 -> Burn ticked once (2 dmg, Burn now 1)
            # Use Incinerate (4 + 6 = 10 piercing, Burn stays!)
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 7},
            # Attack with DragonPaw (3 + Burn(1) = 4 weapon dmg + 2 base = 6)
            {"type": "select_board", "slot": 7},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))

    # 8. GustOfWind (swap with top of column + 2-tile recharge + cantUseInBattle)
    scenarios.append(_sc(
        "gust_of_wind_swap_and_recharge",
        {
            "board": [
                "Skeleton", None, None,
                "AncientSkeleton", None, None,
                "Fireball", "Icebolt", "Scorch",
            ],
            "belt": ["GustOfWind"],
            "deck": ["Char", "Zap", "Fireball"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            # Acquire 2 board tiles to trigger 2 spawns -> GustOfWind recharges!
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 8},
            {"type": "acquire_tile"},
        ],
    ))

    # 9. OracleRod + SnowPiercer + IcePick
    scenarios.append(_sc(
        "oracle_rod_snowpiercer_icepick",
        {
            "board": [None] * 6 + ["AncientSkeleton", "OracleRod", None],
            "belt": ["Snowball", "SnowPiercer", "IcePick"],
            "deck": ["Fireball"],
        },
        [
            # Freeze AncientSkeleton (armor=2) -> OracleRod cost drops by 1 (4 -> 3)
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            # Fight AncientSkeleton with SnowPiercer (piercing vs Frozen!) + IcePick (+4 vs Frozen!)
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "toggle_belt", "slot": 2},
            {"type": "attack"},
        ],
    ))

    # 10. PipeStaff (restores durability on ability acquire) + MysticDagger (dmg = board abilities)
    scenarios.append(_sc(
        "pipestaff_and_mystic_dagger",
        {
            "board": [None] * 6 + ["SkeletonKing", "Scorch", "Fireball"],
            "belt": ["PipeStaff", "MysticDagger"],
            "deck": ["Icebolt"],
        },
        [
            # Attack once with PipeStaff + MysticDagger (2 board abilities -> MysticDagger = 2)
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 1},
            {"type": "attack"},
            {"type": "flee_battle"},
            # Acquire Scorch -> PipeStaff durability +1!
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
        ],
    ))

    # 11. ChillStaff (adds Icebolt on kill, including last durability!)
    scenarios.append(_sc(
        "chillstaff_icebolt_on_kill",
        {
            "board": [None] * 6 + ["Skeleton", "Skeleton", None],
            "belt": ["ChillStaff"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            # Kill 2nd Skeleton on last charge of ChillStaff -> still adds 2nd Icebolt!
            {"type": "select_board", "slot": 7},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))

    # 12. Zap (deck count dmg) + Pyroclasm
    scenarios.append(_sc(
        "zap_deck_scaling_and_pyroclasm",
        {
            "board": [None] * 6 + ["SkeletonKing", None, None],
            "belt": ["Zap", "Pyroclasm"],
            "deck": ["Zap", "Zap", "Zap", "Fireball"],
        },
        [
            # Zap deals 2 + 3 = 5 piercing
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            # Pyroclasm deals 15 piercing -> kills 20-HP SkeletonKing!
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 6},
        ],
    ))

    # 13. MageHat (clones row abilities into deck) + LuckyAce (clones belt abilities into deck)
    scenarios.append(_sc(
        "magehat_and_luckyace_cloning",
        {
            "seed": 22003,
            "board": [None] * 6 + ["MageHat", "Fireball", "LuckyAce"],
            "belt": ["Scorch"],
            "deck": ["Icebolt", "Char", "Skeleton"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 8},
            {"type": "acquire_tile"},
        ],
    ))

    # 14. Shatter (+3 atk + Stunned + Frozen stays + 2-round recharge!)
    scenarios.append(_sc(
        "shatter_stun_preserves_frozen_and_recharges",
        {
            "board": [None] * 6 + ["SkeletonKing", None, None],
            "belt": ["Snowball", "IcePick", "Shatter"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "toggle_belt", "slot": 2},
            {"type": "attack"},
            # Next round: Monster was Stunned so Frozen STILL active! Shatter on recharge (1/2) -> attack once to recharge Shatter!
            {"type": "attack"},
        ],
    ))

    # 15. LightningStorm + Blizzard + ElementalDestruction
    scenarios.append(_sc(
        "lightningstorm_blizzard_elemental_destruction",
        {
            "board": [None] * 6 + ["SkeletonKing", "AncientSkeleton", "Skeleton"],
            "belt": ["ElementalDestruction", "Blizzard", "LightningStorm"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            {"type": "toggle_belt", "slot": 1},
            {"type": "confirm_belt", "slot": 1},
            {"type": "toggle_belt", "slot": 2},
            {"type": "confirm_belt", "slot": 2},
        ],
    ))

    # 16. SnowParka + Snowshoes + IcicleDagger
    scenarios.append(_sc(
        "snowparka_snowshoes_icicledagger",
        {
            "board": [
                "Skeleton", None, None,
                "SnowParka", "AncientSkeleton", None,
                "Snowshoes", None, None,
            ],
            "belt": ["IcicleDagger"],
            "deck": ["Fireball", "Icebolt"],
        },
        [
            # Acquire SnowParka -> freezes slot 0 (col) and slot 4 (row); IcicleDagger gets dur update; Snowshoes cost drops!
            {"type": "select_board", "slot": 3},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
        ],
    ))

    # 17. SurgingFlame + RedbeardsGlove (scales on board AND belt!) + Warmblooded (Burn recharge!)
    scenarios.append(_sc(
        "surgingflame_redbeardsglove_warmblooded",
        {
            "heroHp": 12,
            "heroMaxHp": 20,
            "board": [None] * 6 + ["SkeletonKing", "AncientSkeleton", "RedbeardsGlove"],
            "belt": ["SurgingFlame", "Warmblooded"],
            "deck": ["Fireball"],
        },
        [
            # Use Warmblooded first (+2 HP -> 14, uncharged)
            {"type": "toggle_belt", "slot": 1},
            {"type": "confirm_belt", "slot": 1},
            # Use SurgingFlame on slot 6 -> burns slot 6 (Burn 4) & slot 7 (Burn 2) -> RedbeardsGlove on board gets +2 atk AND Warmblooded recharges!
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            # Use recharged Warmblooded again (+2 HP -> 16)
            {"type": "toggle_belt", "slot": 1},
            {"type": "confirm_belt", "slot": 1},
            # Acquire RedbeardsGlove and attack slot 6 to verify its +2 bonus attack!
            {"type": "select_board", "slot": 8},
            {"type": "acquire_tile"},
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
        ],
    ))

    # 18. FrostTrap (arm for 1 gold -> monster falls into row via gravity -> freezes row & disarms!)
    scenarios.append(_sc(
        "frosttrap_arm_and_gravity_trigger",
        {
            "board": [
                None, None, None,
                "Skeleton", None, None,
                "Scorch", "FrostTrap", "AncientSkeleton",
            ],
            "deck": ["Fireball", "Icebolt"],
        },
        [
            # Arm FrostTrap at slot 7 (1 gold)
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            # Discard Scorch at slot 6 -> Skeleton falls from slot 3 into slot 6 (same row as armed FrostTrap!) -> triggers Freeze on slots 6 & 8 and disarms!
            {"type": "select_board", "slot": 6},
            {"type": "discard_tile"},
        ],
    ))

    # 19. AncientTome (drafts previously acquired ability including starter!)
    scenarios.append(_sc(
        "ancient_tome_draft_acquired_ability",
        {
            "seed": 22004,
            "board": [None] * 6 + ["Scorch", "Icebolt", "Skeleton"],
            "belt": ["AncientTome"],
            "deck": ["Fireball", "Char"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            {"type": "pick_draft", "index": 0},
        ],
    ))

    # 20. Jumpstart (fills empty belt slots with unique <=1-cost non-starter spells, no OnOtherTileAcquired)
    scenarios.append(_sc(
        "jumpstart_fills_belt",
        {
            "seed": 22005,
            "board": [None] * 6 + ["Jumpstart", "Skeleton", None],
            "belt": ["MageRobes"],
            "deck": ["Fireball", "Icebolt"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
        ],
    ))

    # 21. Disintegrate (dmg 2 -> 3, 3-ability recharge) + BottledLightning (spawns Zaps & triggers Disintegrate!)
    scenarios.append(_sc(
        "disintegrate_and_bottled_lightning",
        {
            "board": [None] * 6 + ["SkeletonKing", "BottledLightning", "Scorch"],
            "belt": ["Disintegrate"],
            "deck": ["Fireball", "Icebolt"],
        },
        [
            # Fire Disintegrate (2 dmg, uncharged, dmg now 3)
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            # Acquire BottledLightning (1st ability + fills 3 empty belt slots with 3 Zaps -> Disintegrate recharges!)
            {"type": "select_board", "slot": 7},
            {"type": "acquire_tile"},
            # Fire Disintegrate again (now 3 dmg!)
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
        ],
    ))

    # 22. SpellbenderBracers (Burn+Freeze -> 99 dmg on non-boss!)
    scenarios.append(_sc(
        "spellbender_bracers_combo_kill",
        {
            "board": [None] * 6 + ["AncientSkeleton", "Skeleton", None],
            "belt": ["SpellbenderBracers"],
        },
        [
            # 1st use: applies Burn(1) + Frozen
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            # 2nd use: already Burning & Frozen non-boss -> 99 piercing kill!
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
        ],
    ))

    # 23. ArchmagisAmulet (free acquire ability on board) + WitchesBroom (2 clones into deck)
    scenarios.append(_sc(
        "archmagis_amulet_and_witches_broom",
        {
            "seed": 22006,
            "gold": 0,
            "board": [None] * 6 + ["Pyroclasm", "Fireball", "Skeleton"],
            "belt": ["ArchmagisAmulet", "WitchesBroom"],
            "deck": ["Icebolt", "Scorch", "Char"],
        },
        [
            # WitchesBroom clones Fireball twice into deck
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 7},
            # ArchmagisAmulet acquires Pyroclasm for 0 gold!
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
        ],
    ))

    # 24. GatheringStorm (cycles itself + shuffles Zap)
    scenarios.append(_sc(
        "gathering_storm_cycle_and_zap",
        {
            "seed": 22007,
            "board": [None] * 6 + ["GatheringStorm", "Skeleton", None],
            "deck": ["Fireball", "Icebolt", "Scorch"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
        ],
    ))

    # 25. Teleport (heal 4 + flee without attack + NO-SHUFFLE deck cycle!) & JeweledSlippers
    scenarios.append(_sc(
        "teleport_and_jeweled_slippers_in_battle",
        {
            "heroHp": 10,
            "heroMaxHp": 20,
            "board": [
                "Fireball", "Icebolt", "Scorch",
                "Char", "Zap", "Pyroclasm",
                "SkeletonKing", "AncientSkeleton", "Skeleton",
            ],
            "belt": ["Teleport", "JeweledSlippers"],
            "deck": ["Matches", "Snowball", "MageRobes"],
        },
        [
            # Enter battle with SkeletonKing, then Teleport out (heal 4 -> 14, no enemy attack, deterministic cycle!)
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
            # Use JeweledSlippers out of battle (no heal, deterministic cycle!)
            {"type": "toggle_belt", "slot": 1},
            {"type": "confirm_belt", "slot": 1},
        ],
    ))

    # 26. FrostbiteCharm (transforms Frozen non-boss into 6/6 Skeleton)
    scenarios.append(_sc(
        "frostbite_charm_transform",
        {
            "board": [None] * 6 + ["TrashGolem", "Skeleton", None],
            "belt": ["Snowball", "FrostbiteCharm"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 6},
        ],
    ))

    # 27. LightningStrike (12 // N split) + LeechMana (adj abilities -2 cost + 2 dmg) + ExplosiveRunes (adj cost+2 dmg + remove)
    scenarios.append(_sc(
        "lightningstrike_leechmana_explosiverunes",
        {
            "board": [
                None, "SkeletonKing", None,
                "AncientSkeleton", "SkeletonKing", "Fireball",
                None, "Pyroclasm", "Skeleton",
            ],
            "belt": ["LightningStrike", "LeechMana", "ExplosiveRunes"],
            "deck": ["Icebolt", "Scorch"],
        },
        [
            # LightningStrike on center slot 4: adj monsters are slot 3 (Left), slot 1 (Up) -> 3 monsters total => 12//3 = 4 piercing each!
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 4},
            # LeechMana on slot 4 -> adj abilities slot 5 (Fireball 2->0) and slot 7 (Pyroclasm 4->2) reduced by 2, slot 4 takes 2 dmg!
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 4},
            # ExplosiveRunes on slot 7 (Pyroclasm adjusted cost = 2 -> deals 2+2 = 4 piercing to adj monsters slot 4 & slot 8, destroys Pyroclasm!)
            {"type": "toggle_belt", "slot": 2},
            {"type": "target_board", "slot": 7},
        ],
    ))

    # 28. IceArmor (+6 block + OnBeforeExhaust Freeze + 6-tile recharge)
    scenarios.append(_sc(
        "ice_armor_block_freeze_and_recharge",
        {
            "board": [None] * 6 + ["SkeletonKing", "Fireball", "Icebolt"],
            "belt": ["IceArmor"],
            "deck": ["Scorch", "Char", "Zap", "Matches", "Snowball", "Fireball"],
        },
        [
            {"type": "select_board", "slot": 6},
            {"type": "toggle_belt", "slot": 0},
            {"type": "attack"},
            {"type": "flee_battle"},
        ],
    ))

    # 29. MysticEyepatch (on-spawn col -2 cost) + RubyRing (4 dmg vs Burn, kill -> +1 dungeon atk!)
    scenarios.append(_sc(
        "mystic_eyepatch_and_ruby_ring",
        {
            "board": [
                None, None, None,
                "Pyroclasm", None, None,
                "Skeleton", "Fireball", "AncientSkeleton",
            ],
            "belt": ["Scorch", "RubyRing"],
            "deck": ["MysticEyepatch", "Icebolt"],
        },
        [
            # Scorch Skeleton (slot 6: 6 -> 3 HP, Burn 1), then kill with RubyRing (4 dmg -> dead -> hero +1 attack + MysticEyepatch spawns into col 0 reducing Pyroclasm by 2!)
            {"type": "toggle_belt", "slot": 0},
            {"type": "target_board", "slot": 6},
            {"type": "toggle_belt", "slot": 1},
            {"type": "target_board", "slot": 6},
            # Verify Pyroclasm (now at slot 6) costs 2 instead of 4 by acquiring it!
            {"type": "select_board", "slot": 6},
            {"type": "acquire_tile"},
        ],
    ))

    # 30. Blastwave (5 dmg + Burn 5 + shuffle survivors into deck!)
    scenarios.append(_sc(
        "blastwave_bottom_row",
        {
            "seed": 22008,
            "board": [
                "Fireball", "Icebolt", "Scorch",
                "Char", "Zap", "Matches",
                "SkeletonKing", "Skeleton", "AncientSkeleton",
            ],
            "belt": ["Blastwave"],
            "deck": ["Snowball", "Pyroclasm", "MageRobes", "IcePick"],
        },
        [
            {"type": "toggle_belt", "slot": 0},
            {"type": "confirm_belt", "slot": 0},
        ],
    ))

    return scenarios


def _backup_save() -> Optional[Path]:
    if not SAVE_DIR.exists():
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = BACKUP_ROOT / f"save_pre_mage_oracle_{ts}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(SAVE_DIR, dst)
    return dst


def _restore_save(backup: Optional[Path]) -> None:
    if backup is None or not backup.exists():
        return
    if SAVE_DIR.exists():
        shutil.rmtree(SAVE_DIR)
    shutil.copytree(backup, SAVE_DIR)


def _record_and_check_full_runs(client: KrumitClient, catalog: Catalog) -> Tuple[int, int, List[str]]:
    """Run 4 live full Greybeard games (2 P0 + 2 P9) and verify 100% step-by-step parity."""
    runs = [(2000, 0), (2001, 0), (2002, 9), (2003, 9)]
    replay_dir = ROOT_DIR / "logs" / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)

    total_steps = 0
    matched_steps = 0
    failures: List[str] = []

    for seed, prestige in runs:
        rng = random.Random(seed + prestige * 100)
        client.new_run(hero="mage", seed=seed, skip_map=True, prestige=prestige, hero_level=5)
        time.sleep(0.6)
        st0 = client.get_state()
        if st0.get("phase") == "MainMenu" and not st0.get("isBusy") and not (st0.get("legalActions") or []):
            client.new_run(hero="mage", seed=seed, skip_map=True, prestige=prestige, hero_level=5)
            time.sleep(0.6)
        rec = client.wait_until_ready(timeout=20.0)
        # Dismiss any initial modal/intro
        while rec.get("phase") in ("IntroAnimation", "TutorialPrompt", "NotesPopup", "BossIntro", "PrestigeUnlocked", "VictoryCutsceneDialog"):
            client.act({"type": "dismiss_modal"})
            time.sleep(0.2)
            rec = client.wait_until_ready(timeout=15.0)
        if rec.get("phase") == "JourneyMap":
            client.act({"type": "enter_dungeon"})
            time.sleep(0.5)
            rec = client.wait_until_ready(timeout=15.0)

        sim = KrumitSimulator(catalog=catalog, hero_level=5, prestige_level=prestige)
        sim_state = sim.reset(seed=seed, hero="mage", hero_level=5, prestige_level=prestige)
        # Advance sim past JourneyMap if needed
        while sim_state.get("phase") == "JourneyMap" and rec.get("phase") != "JourneyMap":
            sim_state, _, _, _ = sim.step({"type": "enter_dungeon"})

        diffs = _compare_states(sim_state, rec)
        if diffs:
            msg = f"[FAIL] full_run mage seed={seed} P{prestige}: init mismatch: {diffs}"
            print(msg, flush=True)
            failures.append(msg)
            continue

        records = []
        run_ok = True
        run_steps = 0
        for step_i in range(120):
            if rec.get("phase") in ("RunOverDefeat", "RunOverVictory"):
                break
            legal = rec.get("legalActions") or []
            if not legal:
                break
            # Prefer varied actions (avoid infinite open/close loops)
            cands = [a for a in legal if a.get("type") not in ("cancel_tile", "cancel_battle", "cancel_target", "cancel_belt_confirm", "cancel_replace", "skip_treasure", "skip_perk", "skip_draft")]
            if not cands:
                cands = legal
            act = rng.choice(cands)
            pre_rec = rec

            if act.get("type") in ("select_board", "confirm_belt", "acquire_tile", "discard_tile", "target_board"):
                time.sleep(0.75)
            resp = client.act(act)
            if not resp.get("ok", True):
                failures.append(f"[FAIL] full_run mage seed={seed} P{prestige} step={step_i} {act}: bridge rejected {resp}")
                run_ok = False
                break
            time.sleep(0.25)
            rec = client.wait_until_ready(timeout=20.0)
            while rec.get("phase") in ("IntroAnimation", "TutorialPrompt", "NotesPopup", "BossIntro", "PrestigeUnlocked", "VictoryCutsceneDialog"):
                client.act({"type": "dismiss_modal"})
                time.sleep(0.2)
                rec = client.wait_until_ready(timeout=15.0)

            sim_act = act
            if act.get("type") == "deck_trash":
                # DeckBox.TileViews is sorted alphabetically by Unity UI; map trashed card ID to sim.meta.hero_deck index.
                dv_cards = (pre_rec.get("screenData") or {}).get("cards") or []
                live_idx = int(act.get("index", -1))
                trashed_id = None
                for c_ent in dv_cards:
                    if isinstance(c_ent, dict) and int(c_ent.get("index", -1)) == live_idx:
                        trashed_id = (c_ent.get("tile") or {}).get("id")
                        break
                if trashed_id and sim.meta is not None:
                    for hi, hc in enumerate(sim.meta.hero_deck):
                        if hc.id == trashed_id:
                            sim_act = {"type": "deck_trash", "index": hi}
                            break
            sim_state, _, _, _ = sim.step(sim_act)
            run_steps += 1
            total_steps += 1
            records.append({"step": step_i, "action": act, "pre_state": pre_rec, "post_state": rec})

            diffs = _compare_states(sim_state, rec)
            if diffs:
                msg = f"[FAIL] full_run mage seed={seed} P{prestige} step={step_i} {act}: {diffs}"
                print(msg, flush=True)
                failures.append(msg)
                run_ok = False
                break
            matched_steps += 1

        out_f = replay_dir / f"mage_seed_{seed}_p{prestige}.jsonl"
        with open(out_f, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        if run_ok:
            print(f"[PASS] full_run mage seed={seed} P{prestige}: {run_steps}/{run_steps} steps matched (saved {out_f.name})", flush=True)
        # Exit SummaryScreen cleanly before starting next run
        if rec.get("phase") in ("RunOverDefeat", "RunOverVictory"):
            try:
                client.act({"type": "continue_run_over"})
                time.sleep(0.8)
            except Exception:
                pass

    return matched_steps, total_steps, failures


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only-full-runs", action="store_true", help="Skip Part A oracle scenarios and run Part B full runs only")
    args = ap.parse_args()

    catalog = Catalog.load()
    scenarios = [] if args.only_full_runs else build_mage_scenarios()
    backup = _backup_save()
    passed = 0
    failures: List[str] = []

    try:
        with launch_headless_game(log_path=ROOT_DIR / "logs" / "mage_oracle_headless.log"):
            with KrumitClient(timeout=15.0) as client:
                client.wait_for_server(timeout=45.0)
                client.set_speed(time_scale=8.0, animation_speed=10.0, skip_tutorials=True)

                if scenarios:
                    print(f"=== Part A: {len(scenarios)} Greybeard Oracle Scenarios ===", flush=True)
                for idx, sc in enumerate(scenarios):
                    name = sc["name"]
                    setup = sc["setup"]
                    actions = sc["actions"]
                    try:
                        resp = client.test_scenario(setup)
                        if not resp.get("ok"):
                            failures.append(f"[{idx+1}/{len(scenarios)}] {name}: /test_scenario error: {resp}")
                            print(f"[FAIL] ({idx+1}/{len(scenarios)}) {name}: {resp}", flush=True)
                            continue
                        time.sleep(0.18)
                        rec_state = client.wait_until_ready(timeout=15.0)
                    except Exception as exc:
                        msg = f"[FAIL] ({idx+1}/{len(scenarios)}) {name}: init error: {exc}"
                        print(msg, flush=True)
                        failures.append(msg)
                        continue

                    sim = KrumitSimulator(catalog=catalog, hero_level=setup.get("heroLevel", 5))
                    sim_state = sim.load_scenario(setup)
                    diffs = diff_states(sim_state, rec_state)
                    step_fail: Optional[str] = None
                    if diffs:
                        step_fail = f"init mismatch: {diffs}"
                    else:
                        for s_i, act in enumerate(actions):
                            try:
                                if act.get("type") in ("confirm_belt", "acquire_tile", "discard_tile", "target_board"):
                                    time.sleep(0.95)
                                act_resp = client.act(act)
                                if not act_resp.get("ok", True):
                                    step_fail = f"step {s_i} {act} rejected: {act_resp}"
                                    break
                                if name in ("jumpstart_fills_belt", "spellbender_bracers_combo_kill", "gathering_storm_cycle_and_zap"):
                                    time.sleep(1.35)
                                else:
                                    time.sleep(0.25)
                                rec_state = client.wait_until_ready(timeout=15.0)
                            except Exception as exc:
                                step_fail = f"step {s_i} {act} wait error: {exc}"
                                break
                            sim_state, _, _, _ = sim.step(act)
                            diffs = diff_states(sim_state, rec_state)
                            if diffs:
                                step_fail = f"step {s_i} {act} mismatch: {diffs}"
                                break

                    if step_fail is None:
                        passed += 1
                        print(f"[PASS] ({idx+1}/{len(scenarios)}) {name}", flush=True)
                    else:
                        msg = f"[FAIL] ({idx+1}/{len(scenarios)}) {name}: {step_fail}"
                        print(msg, flush=True)
                        failures.append(msg)

                if scenarios:
                    print(f"\nOracle scenarios: {passed}/{len(scenarios)} passed ({100.0*passed/len(scenarios):.1f}%)", flush=True)
                print("\n=== Part B: 4 Live Full Greybeard Runs (P0 & P9) ===", flush=True)
                m_steps, t_steps, run_fails = _record_and_check_full_runs(client, catalog)
                failures.extend(run_fails)
                print(f"\nFull-run parity: {m_steps}/{t_steps} steps matched ({100.0*m_steps/max(1,t_steps):.2f}%)", flush=True)
    finally:
        _restore_save(backup)
        print(f"Restored original save from {backup}", flush=True)

    if failures:
        print(f"\nTOTAL FAILURES: {len(failures)}")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print("\nALL GREYBEARD ORACLE & FULL-RUN PARITY TESTS PASSED 100%!")


if __name__ == "__main__":
    main()
