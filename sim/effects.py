"""Exact game mechanics for all Buffs, Bruno cards/tokens/curses/blessings, Perks, Monsters, and Dungeons."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, List, Optional

from sim.models import (
    INFINITE,
    Attack,
    AttackDetail,
    Buff,
    Catalog,
    DungeonState,
    GameState,
    Hero,
    Stat,
    Tile,
)
from sim.rng import list_shuffle

if TYPE_CHECKING:
    from sim.engine import KrumitSimulator


# =============================================================================
# Buff Creation & Lifecycle
# =============================================================================

def create_buff(buff_id: str, level: int = 0, **kwargs: Any) -> Buff:
    if buff_id == "Poison":
        return Buff("Poison", "Poison", level=level, is_stackable=True)
    if buff_id == "Burn":
        return Buff("Burn", "Burn", level=level, is_stackable=True)
    if buff_id == "Bleed":
        return Buff("Bleed", "Bleed", level=level, is_stackable=True)
    if buff_id == "Regenerate":
        return Buff("Regenerate", "Regenerate", level=99, is_buff=True, is_stackable=False)
    if buff_id == "Stunned":
        # Note: C# Stunned() defaults to Level=1, Stunned(0) passes level=0
        return Buff("Stunned", "Stunned", level=level, is_stackable=False)
    if buff_id == "Frozen":
        return Buff("Frozen", "Frozen", level=level, is_stackable=False)
    if buff_id == "Corrupted":
        return Buff("Corrupted", "Corruption", level=level, is_stackable=True)
    if buff_id == "Marked":
        return Buff("Marked", "Marked", level=0, is_stackable=False)
    if buff_id == "Disarm":
        return Buff("Disarm", "Disarm", level=1, is_stackable=True)
    if buff_id == "Wounded":
        return Buff("Wounded", "Wounded", level=0, is_stackable=False)
    if buff_id == "Vulnerable":
        return Buff("Vulnerable", "Vulnerable", level=level, is_stackable=True)
    if buff_id == "Rage":
        return Buff("Rage", "Rage", level=level, is_stackable=True, flat_damage_added=0)
    if buff_id == "Berserk":
        return Buff("Berserk", "Berserk", level=level, is_buff=True, is_stackable=True)
    if buff_id == "Resilient":
        return Buff("Resilient", "Resilient", level=level, is_stackable=True)
    if buff_id == "StealthBuff":
        return Buff("StealthBuff", "StealthBuff", level=0, is_stackable=False, has_stealth=True)
    if buff_id == "Charging":
        return Buff("Charging", "Charging", level=0, is_buff=True, is_stackable=True)
    if buff_id == "Deathwish":
        return Buff("Deathwish", "Deathwish", level=0, is_buff=True, is_stackable=True)
    if buff_id == "TempBlockBuff":
        return Buff("TempBlockBuff", "TempBlockBuff", level=level, is_stackable=True)
    if buff_id == "IronSkinBuff":
        return Buff("IronSkinBuff", "IronSkinBuff", level=0, is_stackable=True)
    if buff_id == "BlockBuff":
        return Buff("BlockBuff", "Defensive Stance", level=0, is_stackable=False)
    if buff_id == "FrenzyBuff":
        return Buff("FrenzyBuff", "Frenzied", level=0, is_stackable=True, damage_bonus=kwargs.get("damage_bonus", 2))
    if buff_id == "ScaredyCat":
        return Buff("ScaredyCat", "ScaredyCat", level=0, is_stackable=True)
    if buff_id == "WagguBuff":
        return Buff("WagguBuff", "WagguBuff", level=0, is_stackable=True)
    if buff_id == "ModifyHealing":
        return Buff("ModifyHealing", "ModifyHealing", level=99, is_stackable=True, amount=kwargs.get("amount", 0))
    if buff_id == "ModifyEnemyAttackOneRound":
        return Buff("ModifyEnemyAttackOneRound", "ModifyEnemyAttackOneRound", level=0, is_stackable=True, delta=kwargs.get("delta", 0))
    if buff_id == "EnemyAttackOverride":
        return Buff("EnemyAttackOverride", "EnemyAttackOverride", level=0, is_stackable=False, monster_attack=kwargs.get("monster_attack"))
    return Buff(buff_id, buff_id, level=level)


def get_burn_bonus(sim: KrumitSimulator) -> int:
    """Exact port of Effect.BurnBonus(provider) — Anarchist adds +1 Burn stack."""
    d = sim.dungeon
    if d is None:
        return 0
    total = 0
    for perk in d.hero.perks:
        if perk.id == "Anarchist":
            total += 1
    return total


def _notify_buff_applied_to_unit(sim: KrumitSimulator, unit: Any, buff: Buff) -> None:
    """Port of Effect.NotifyBurned + Monster.ApplyBuff -> Effect.NotifyBuffAppliedToMonsterAction."""
    d = sim.dungeon
    if d is None:
        return
    # Effect.NotifyBurned(unit): fires on BOTH Board and Belt tiles (RedbeardsGlove / PyroGloves)
    if buff.id == "Burn":
        for bt in d.board.non_null_tiles():
            if "RedbeardsGlove" in bt.effect_ids:
                bt.bonus_attack += 1
        for bt in d.belt.non_null_tiles():
            if "RedbeardsGlove" in bt.effect_ids:
                bt.bonus_attack += 1

    # Monster.ApplyBuff -> Effect.NotifyBuffAppliedToMonsterAction(monster, buff):
    # fires on Belt tiles + Hero Perks (NOT board tiles), even when re-applying non-stackable Frozen
    is_monster = isinstance(unit, Tile) and unit.is_monster
    if not is_monster:
        return

    if buff.id == "Burn":
        for bt in d.belt.non_null_tiles():
            if "Warmblooded" in bt.effect_ids and not bt.can_use:
                bt.can_use = True
    elif buff.id == "Frozen":
        for bt in d.belt.non_null_tiles():
            if "IcicleDagger" in bt.effect_ids:
                bt.durability.update(1)

    if buff.id in ("Burn", "Frozen"):
        for perk in d.hero.perks:
            if perk.id == "Battlemage":
                for row_t in d.board.tiles_in_row(unit):
                    if row_t is not unit and row_t.is_melee_weapon:
                        row_t.cost_reduction += 2


def apply_buff_to_unit(sim: KrumitSimulator, unit: Any, buff: Buff) -> None:
    """Exact port of UnitDelegate.ApplyBuff + Monster/Hero overrides."""
    is_monster = isinstance(unit, Tile) and unit.is_monster
    if is_monster and buff.id == "EnemyAttackOverride":
        if "EnemyAttackOverride" in unit.buffs:
            unit.buffs["EnemyAttackOverride"].monster_attack = buff.monster_attack
            sync_monster_current_attack(sim, unit)
            return
        unit.buffs[buff.id] = buff
        sync_monster_current_attack(sim, unit)
        return

    if buff.id == "Burn":
        buff.level_bonus = get_burn_bonus(sim)

    if buff.id in unit.buffs:
        existing = unit.buffs[buff.id]
        if existing.is_stackable:
            if buff.id == "TempBlockBuff":
                existing.level += buff.level
            else:
                existing.level += buff.level + buff.level_bonus + 1
    else:
        if buff.id == "Burn":
            buff.level += buff.level_bonus
        unit.buffs[buff.id] = buff
        # Attach side effects
        if buff.id == "Disarm" and not is_monster:
            # Disarm deselects active melee weapons in belt & sets Level=1
            d = sim.dungeon
            if d is not None:
                for slot in list(d.belt.selected_slots):
                    t = d.belt.tiles[slot]
                    if t is not None and t.is_melee_weapon and t.durability.current > 0:
                        d.belt.select_slot(slot, False)
            buff.level = 1
        elif buff.id == "Corrupted" and is_monster:
            if not buff.has_been_attached:
                buff.has_been_attached = True
                unit.is_corrupted_death_replace = True

    _notify_buff_applied_to_unit(sim, unit, buff)


def remove_buff_from_unit(sim: KrumitSimulator, unit: Any, buff_id: str) -> None:
    if buff_id in unit.buffs:
        del unit.buffs[buff_id]
        if isinstance(unit, Tile) and unit.is_monster and buff_id == "EnemyAttackOverride":
            sync_monster_current_attack(sim, unit)


def buff_flat_damage_dealt(buff: Buff, unit: Any, sim: KrumitSimulator) -> int:
    if buff.id == "Frozen":
        return -99
    if buff.id == "Rage":
        return buff.flat_damage_added
    if buff.id == "Berserk":
        return buff.level * 2
    if buff.id == "StealthBuff":
        d = sim.dungeon
        has_weapon = d is not None and any(t.is_melee_weapon for t in d.belt.active_tiles())
        return 2 + (1 if has_weapon else 0)
    if buff.id == "BlockBuff":
        return -1
    if buff.id == "FrenzyBuff":
        return buff.damage_bonus * (buff.level + 1)
    if buff.id == "WagguBuff":
        return 1
    if buff.id == "ModifyEnemyAttackOneRound":
        return buff.delta
    return 0


def buff_flat_damage_for_opponent(buff: Buff) -> int:
    if buff.id == "Bleed":
        return buff.level + 1
    return 0


def buff_block_added(buff: Buff) -> int:
    if buff.id == "TempBlockBuff":
        return buff.level
    if buff.id == "IronSkinBuff":
        return 4 * (buff.level + 1)
    if buff.id == "BlockBuff":
        return 2
    if buff.id == "ScaredyCat":
        return 2
    return 0


def buff_flat_healing(buff: Buff) -> int:
    if buff.id == "ModifyHealing":
        return buff.amount
    return 0


def buff_flat_damage_taken(buff: Buff) -> int:
    if buff.id == "Berserk":
        return 1
    return 0


def buff_take_damage_multiplier(buff: Buff) -> float:
    if buff.id == "Vulnerable":
        return (buff.level + 1) * 0.25
    return 0.0


def buff_damage_multiplier(buff: Buff) -> float:
    if buff.id == "Charging":
        return 1.0
    return 0.0


def buff_armor_multiplier(buff: Buff) -> float:
    if buff.id == "Resilient":
        return 2.0
    return 1.0


def buff_can_attack(buff: Buff) -> bool:
    if buff.id == "Stunned":
        return buff.level < 0
    return True


def buff_can_tile_activate(buff: Buff, tile: Tile, dungeon: DungeonState) -> bool:
    if buff.id == "Disarm":
        return not tile.is_melee_weapon
    if buff.id == "Wounded":
        is_sel = dungeon.belt.is_tile_selected(tile)
        no_active = not any(t.tile_type != "Minion" for t in dungeon.belt.active_tiles())
        return is_sel or no_active
    return True


# =============================================================================
# Tile & Monster Factory
# =============================================================================

def create_tile(tile_id: str, catalog: Catalog, guid: str = "") -> Tile:
    """Create a fresh Tile or Monster instance matching TileFactory.cs."""
    if tile_id in catalog.monsters_by_id:
        return _create_monster(tile_id, catalog, guid)
    return _create_card(tile_id, catalog, guid)


def _create_monster(monster_id: str, catalog: Catalog, guid: str) -> Tile:
    mdata = catalog.monsters_by_id[monster_id]
    m = Tile(monster_id, guid)
    m.name = mdata["name"]
    m.tile_type = "Monster"
    m.hp = Stat(mdata["maxHp"])
    m.armor = mdata.get("armor", 0)
    m.block = mdata.get("block", 0)
    m.is_boss = mdata.get("isBoss", False)
    m.is_elite = mdata.get("isElite", False)
    m.is_quick_monster = mdata.get("isQuick", False)
    m.special_description = mdata.get("specialDescription") or ""

    attacks: List[Attack] = []
    for adata in mdata.get("attacks", []):
        details: List[AttackDetail] = []
        for d in adata.get("details", []):
            dtype = d["type"]
            val = d.get("value", 0)
            buff_id = None
            buff_level = 0
            special_id = None
            if dtype == "Poison":
                buff_id = "Poison"
                buff_level = max(0, val - 1)
            elif dtype == "Debuff":
                desc = d.get("description", "")
                if "Disarm" in desc:
                    buff_id = "Disarm"
                    buff_level = 1
                elif "Wound" in desc:
                    buff_id = "Wounded"
                    buff_level = 0
            elif dtype == "Special":
                if monster_id == "Uberlich":
                    special_id = "Uberlich"
            details.append(
                AttackDetail(
                    detail_type=dtype,
                    value=val,
                    damage=d.get("damage", 0),
                    armor=d.get("armor", 0),
                    healing=d.get("healing", 0),
                    self_damage=d.get("selfDamage", 0),
                    description=d.get("description", ""),
                    buff_id=buff_id,
                    buff_level=buff_level,
                    special_id=special_id,
                )
            )
        attacks.append(Attack(adata.get("name", ""), details))
    m.attacks = attacks
    if attacks:
        m.current_attack = attacks[0].clone()
        for det in m.current_attack.details:
            det.is_current_attack = True

    # Attach exact monster specials / effects matching TileFactory.cs
    if monster_id == "Cardoso":
        m.special_ids.append("Cardoso")
    elif monster_id == "Elmer":
        m.special_ids.append("Elmer")
    elif monster_id == "Treant":
        m.special_ids.append("Treant")
    elif monster_id == "RoyalGuard":
        m.effect_ids.append("TownGuard")
    elif monster_id == "RoyalGuardElite":
        m.effect_ids.append("Defender")
    elif monster_id == "Jackal":
        m.effect_ids.append("Stealth")
        m.stealth_active = True
    elif monster_id == "JackalAssassin":
        m.special_ids.append("Stealth")
        m.stealth_active = True
    elif monster_id == "Trickster":
        m.special_ids.append("Stealth")
        m.stealth_active = True
    elif monster_id == "Cleric":
        m.special_ids.append("ClericSpecial")
    elif monster_id == "SkeletonKing":
        m.special_ids.append("SkeletonKing")
    elif monster_id == "PirateGirl":
        m.special_ids.append("Rascal")
    elif monster_id == "TrashGolem":
        m.special_ids.append("TrashGolem")
        m.extra_gold_on_kill = 1
    elif monster_id == "Biker":
        m.effect_ids.append("Enrage")
    elif monster_id == "Cococat":
        m.effect_ids.append("CococatSpecial")
    elif monster_id == "GobloidKnucklehead":
        m.special_ids.append("GobloidKnucklehead")
    elif monster_id == "Uberlich":
        m.effect_ids.append("UberlichStart")
    elif monster_id == "Dragon":
        m.effect_ids.append("Dragon")
    elif monster_id == "Nukadog":
        m.special_ids.append("PackBonus")
    elif monster_id == "Harpy":
        m.effect_ids.append("Harpy")
    elif monster_id == "WindRunner":
        m.special_ids.append("Flying")
    elif monster_id == "Viking":
        m.special_ids.append("CantEquipArmor")
        m.cant_equip_other_type = "Armor"
    elif monster_id == "Slime":
        m.special_ids.append("CantEquipAttack")
        m.cant_equip_other_type = "Attack"
    elif monster_id == "TheExile":
        m.effect_ids.append("Collector")
    return m


def _create_card(tile_id: str, catalog: Catalog, guid: str) -> Tile:
    cdata = catalog.cards_by_id[tile_id]
    t = Tile(tile_id, guid)
    t.name = cdata["name"]
    t.tile_type = cdata["tileType"]
    t.item_type = cdata.get("itemType")
    t.primary_attribute = cdata.get("primaryAttribute") or "None"
    t.cost = cdata.get("cost", 0)
    t.base_damage = cdata.get("damageAmount", 0)
    t.base_block = cdata.get("blockAdded", 0)
    max_dur = cdata.get("maxDurability", 0)
    t.durability = Stat(max_dur)
    t.is_piercing = cdata.get("isPiercing", False)
    t.is_curse = cdata.get("isCurse", False)
    t.is_blessing = cdata.get("isBlessing", False)
    t.is_acquireable = cdata.get("isAcquireable", True)
    t.is_discardable = cdata.get("isDiscardable", True)
    t.is_replaceable = cdata.get("isReplaceable", True)
    t.skip_inventory = cdata.get("skipInventory", False)
    t.can_use_out_of_battle = cdata.get("canUseOutOfBattle", True)
    t.requires_target = cdata.get("requiresTarget", False)
    t.is_trap = cdata.get("isTrap", False)
    t.description = cdata.get("description") or ""

    if t.is_curse or tile_id in ("Stupidity", "ToxicBlood", "PerfectStorm", "Megaton", "Doom"):
        t.sprite_color_red = True
    if t.is_curse or tile_id in ("Megaton", "Doom"):
        t.is_forbidden_to_initial_spawn = True
    if tile_id in ("Megaton", "Tombstone", "RoyalTombstone"):
        t.hide_gold_cost = True
    if tile_id == "ToxicBlood":
        t.is_passive = True

    # Configure exact card-specific flags & effects matching TileFactory.cs
    if tile_id == "ShortSword":
        pass  # base_damage=1
    elif tile_id == "ChainMail":
        pass  # base_block=2
    elif tile_id == "BucketHelm":
        pass  # base_block=1
    elif tile_id == "Slash":
        t.requires_weapon = True
    elif tile_id == "MinorHealth":
        t.heal_amount = 2
        t.requires_confirmation = True
    elif tile_id == "TreasureChest":
        t.gain_coins_on_acquire = 2
    elif tile_id == "LeatherHelm":
        t.gain_coins_on_acquire = 1
    elif tile_id == "Charge":
        t.requires_target = True
        t.target_filter = "BottomRowMonsters"
        t.effect_ids.append("Charge")
    elif tile_id == "MightySwing":
        t.requires_weapon = True
        t.recharge_max = 6
        t.effect_ids.append("NewMightySwing")
    elif tile_id == "GoatAxe":
        t.is_quick_tile = True
    elif tile_id == "Execute":
        t.requires_target = True
        t.target_filter = "NonBossDamagedMonsters"
        t.effect_ids.append("Execute")
    elif tile_id == "PlateHelm":
        t.base_block = 6
        t.cant_equip_other_type = "Attack"
        t.effect_ids.append("PlateHelmet")
    elif tile_id == "Spear":
        t.is_piercing = True
        t.base_damage = 4
    elif tile_id == "Hamstring":
        t.requires_confirmation = True
        t.activate_in_battle_only = True
        t.apply_once_per_battle = True
        t.effect_ids.append("Hamstring")
    elif tile_id == "PlateArmor":
        t.base_block = 4
        t.effect_ids.append("PlateArmor")
    elif tile_id == "Crossbow":
        t.requires_target = True
        t.target_filter = "MonstersNotInBottomRow"
        t.is_piercing = True
        t.effect_ids.append("DirectDamage2Piercing")
    elif tile_id == "Longbow":
        t.requires_target = True
        t.target_filter = "TopRowMonsters"
        t.is_piercing = True
        t.effect_ids.append("Longbow")
    elif tile_id == "SpikedShield":
        t.base_block = 4
        t.effect_ids.append("SpikedShield")
    elif tile_id == "ButchersCleaver":
        t.base_damage = 2
        t.effect_ids.append("ButchersCleaver")
    elif tile_id == "PipeSword":
        t.base_damage = 3
    elif tile_id == "Taunt":
        t.requires_confirmation = True
        t.cant_use_in_battle = True
        t.recharge_max = 3
        t.effect_ids.append("Taunt")
    elif tile_id == "Crowbar":
        t.requires_target = True
        t.target_filter = "ArmoredOrBlockedMonsters"
        t.effect_ids.append("Crowbar")
    elif tile_id == "Sharpen":
        t.effect_ids.append("Sharpen")
    elif tile_id == "CaptainsCutlass":
        t.base_damage = 4
        t.effect_ids.append("CaptainsCutlass")
    elif tile_id == "Tentacle":
        t.base_damage = 5
        t.effect_ids.append("Tentacle")
    elif tile_id == "Retaliate":
        t.apply_once_per_battle = True
        t.activate_in_battle_only = True
        t.effect_ids.append("Retaliate")
    elif tile_id == "Claymore":
        t.base_damage = 7
        t.cant_equip_other_type = "Attack"
    elif tile_id == "Parry":
        t.requires_weapon = True
        t.apply_once_per_battle = True
        t.activate_in_battle_only = True
        t.base_block = 6
        t.effect_ids.append("Parry")
    elif tile_id == "Cleave":
        t.requires_confirmation = True
        t.effect_ids.append("Cleave")
    elif tile_id == "Boast":
        t.requires_confirmation = True
        t.effect_ids.append("Boast")
    elif tile_id == "Lionguard":
        t.base_block = 8
        t.effect_ids.append("Lionguard")
    elif tile_id == "Intimidate":
        t.base_damage = 2
        t.effect_ids.append("Intimidate")
    elif tile_id == "ArmorUp":
        t.requires_confirmation = True
        t.effect_ids.append("ArmorUp")
    elif tile_id == "Salvage":
        t.requires_target = True
        t.target_filter = "AllItems"
        t.effect_ids.append("Salvage")
    elif tile_id == "Thrust":
        t.gain_coins_on_acquire = 1
        t.base_damage = 2
        t.is_piercing = True
        t.requires_weapon = True
    elif tile_id == "Drums":
        t.requires_confirmation = True
        t.activate_in_battle_only = True
        t.effect_ids.append("Drum")
    elif tile_id == "BattlewornGauntlets":
        t.base_block = 3
        t.effect_ids.append("BattlewornGauntlet")
    elif tile_id == "WidowsGrasp":
        t.base_block = 4
        t.effect_ids.append("WidowsGrasp")
    elif tile_id == "SpikedClub":
        t.base_damage = 4
        t.self_damage_after_attacking = 1
    elif tile_id == "LordsHelm":
        t.base_block = 5
        t.effect_ids.append("LordsHelm")
    elif tile_id == "GreatAxe":
        t.base_damage = 6
        t.effect_ids.append("GreatAxe")
    elif tile_id == "DualWield":
        t.requires_target = True
        t.target_filter = "DualWieldWeapons"
        t.effect_ids.append("DualWield")
    elif tile_id == "Slam":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("DirectDamage10")
    elif tile_id == "MinersHat":
        t.base_block = 2
        t.effect_ids.append("MinersHat")
    elif tile_id == "IronSkin":
        t.health_cost_confirmation = 3
        t.activate_in_battle_only = True
        t.effect_ids.append("IronSkin")
    elif tile_id == "BodySlam":
        t.requires_confirmation = True
        t.apply_once_per_battle = True
        t.activate_in_battle_only = True
        t.effect_ids.append("BodySlam")
    elif tile_id == "DefensiveStance":
        t.requires_confirmation = True
        t.apply_once_per_battle = True
        t.activate_in_battle_only = True
        t.can_use_out_of_battle = False
        t.effect_ids.append("DefensiveStance")
    elif tile_id == "BattleSong":
        t.requires_confirmation = True
        t.effect_ids.append("BattleSong")
    elif tile_id == "DeathblowKatana":
        t.base_damage = 9
        t.effect_ids.append("DeathblowKatana")
    elif tile_id == "Flex":
        t.effect_ids.append("Flex")
    elif tile_id == "Smashgud":
        t.base_damage = 5
        t.effect_ids.append("Smashgud")
    elif tile_id == "OniguardHelm":
        t.base_block = 4
        t.effect_ids.append("OniguardHelm")
    elif tile_id == "Rage":
        t.effect_ids.append("RageAbility")
    elif tile_id == "HealthPotion":
        t.heal_amount = 2
        t.requires_confirmation = True
    elif tile_id == "GoldChest":
        t.gain_coins_on_acquire = 3
    elif tile_id == "FlaskOfRehydration":
        t.heal_amount = 1
        t.requires_confirmation = True
        t.effect_ids.append("PotionOfRehydration")
    elif tile_id == "DragonsGold":
        t.requires_target = True
        t.target_filter = "AllItems"
        t.effect_ids.append("DragonsGold")
    elif tile_id == "Tranquilizer":
        t.requires_target = True
        t.target_filter = "BattleMonster"
        t.activate_in_battle_only = True
        t.effect_ids.append("Tranquilizer")
    elif tile_id == "PirateLockbox":
        t.requires_confirmation = True
        t.draft_filter = "ItemsNoTraps"
        t.effect_ids.append("DraftCard")
    elif tile_id == "LiquidArmor":
        t.requires_confirmation = True
        t.activate_in_battle_only = True
        t.temp_block_amount = 3
        t.effect_ids.append("LiquidArmor")
    elif tile_id == "WishingLamp":
        t.requires_confirmation = True
        t.draft_ids = ["WishHealth", "WishGold", "WishStrength"]
        t.effect_ids.append("DraftCard")
    elif tile_id == "AmanitaEssence":
        t.requires_target = True
        t.target_filter = "AbilitiesWithCost"
        t.effect_ids.append("AmanitaEssence")
    elif tile_id == "UnicornPotion":
        t.requires_target = True
        t.target_filter = "AllItems"
        t.effect_ids.append("TransmogPotion")
    elif tile_id == "PotionOfRegeneration":
        t.requires_confirmation = True
        t.effect_ids.append("PotionOfRegeneration")
    elif tile_id == "Screwdriver":
        t.base_damage = 1
        t.effect_ids.append("Screwdriver")
    elif tile_id == "SpiderBite":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("SpiderBite")
    elif tile_id == "WishHealth":
        t.effect_ids.append("WishHealth")
    elif tile_id == "WishGold":
        t.effect_ids.append("WishGold")
    elif tile_id == "WishStrength":
        t.effect_ids.append("WishStrength")
    elif tile_id == "Stupidity":
        t.health_cost_confirmation = 2
        t.effect_ids.append("Stupidity")
    elif tile_id == "ToxicBlood":
        t.health_cost_confirmation = 1
        t.modify_hero_healing = -1
        t.effect_ids.append("ToxicBlood")
    elif tile_id == "PerfectStorm":
        t.effect_ids.append("GatheringStorm")
    elif tile_id == "Megaton":
        t.health_bonus_on_acquire = -3
        t.effect_ids.append("Megaton")
    elif tile_id == "Doom":
        t.health_cost_confirmation = 3
        t.effect_ids.append("Doom")
    elif tile_id == "Matches":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Matches")
    elif tile_id == "Frenzy":
        t.health_cost_confirmation = 2
        t.effect_ids.append("Frenzy")
    elif tile_id == "BlessingOfMagic":
        t.effect_ids.append("BlessingOfMagic")
    elif tile_id == "BlessingOfMight":
        t.adjacent_passive_damage = 1
        t.effect_ids.append("BlessingOfMight")
    elif tile_id == "BlessingOfHealth":
        t.effect_ids.append("BlessingOfHealth")
    elif tile_id == "BlessingOfPlenty":
        t.effect_ids.append("BlessingOfPlenty")
    elif tile_id == "CurseOfWeakness":
        t.adjacent_passive_damage = -1
        t.health_bonus_on_acquire = -2
        t.effect_ids.append("CurseOfWeakness")
    elif tile_id == "CurseOfTongues":
        t.health_bonus_on_acquire = -2
        t.modify_hero_healing = -1
    elif tile_id == "CurseOfRadiation":
        t.health_bonus_on_acquire = -2
        t.effect_ids.append("CurseOfRadiation")
    elif tile_id == "CurseOfSilence":
        t.health_bonus_on_acquire = -2
        t.effect_ids.append("CurseOfSilence")
    elif tile_id == "CurseOfGreed":
        t.health_bonus_on_acquire = -2
        t.effect_ids.append("CurseOfGreed")

    # ---- Greybeard (Mage) Cards ----
    elif tile_id == "MageRobes":
        t.base_block = 0
        t.effect_ids.append("MageRobes")
    elif tile_id == "Scorch":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Scorch")
    elif tile_id == "Icebolt":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Icebolt")
    elif tile_id == "Fireball":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Fireball")
    elif tile_id == "Char":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Char")
    elif tile_id == "Meditate":
        t.skip_inventory = True
        t.effect_ids.append("Meditate")
    elif tile_id == "TomeOfElementalMagic":
        t.requires_confirmation = True
        t.draft_filter = "AbilitiesCostLt3"
        t.effect_ids.append("DraftCard")
    elif tile_id == "FirestarterStaff":
        t.base_damage = 3
        t.effect_ids.append("FirestarterStaff")
    elif tile_id == "Snowball":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Snowball")
    elif tile_id == "GustOfWind":
        t.requires_target = True
        t.target_filter = "TilesNotInTopRow"
        t.cant_use_in_battle = True
        t.recharge_max = 2
        t.recharge_mode = "tiles"
        t.effect_ids.append("GustOfWind")
    elif tile_id == "OracleRod":
        t.base_damage = 5
        t.effect_ids.append("OracleRod")
    elif tile_id == "SnowPiercer":
        t.base_damage = 3
        t.effect_ids.append("SnowPiercer")
    elif tile_id == "PipeStaff":
        t.base_damage = 4
        t.effect_ids.append("PipeStaff")
    elif tile_id == "ApprenticeCap":
        t.base_block = 2
        t.effect_ids.append("ApprenticeCap")
    elif tile_id == "ChillStaff":
        t.base_damage = 5
        t.effect_ids.append("ChillStaff")
    elif tile_id == "Zap":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Zap")
    elif tile_id == "Pyroclasm":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Pyroclasm")
    elif tile_id == "MysticDagger":
        t.base_damage = 0
        t.effect_ids.append("MysticDagger")
    elif tile_id == "IcePick":
        t.base_damage = 1
        t.effect_ids.append("IcePick")
    elif tile_id == "MageHat":
        t.base_block = 1
        t.effect_ids.append("MageHat")
    elif tile_id == "Shatter":
        t.base_damage = 3
        t.requires_weapon = True
        t.activate_in_battle_only = True
        t.can_use_out_of_battle = False
        t.recharge_max = 2
        t.recharge_mode = "rounds"
        t.effect_ids.append("Shatter")
    elif tile_id == "LuckyAce":
        t.skip_inventory = True
        t.effect_ids.append("LuckyAce")
    elif tile_id == "Incinerate":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("Incinerate")
    elif tile_id == "LightningStorm":
        t.requires_confirmation = True
        t.effect_ids.append("LightningStorm")
    elif tile_id == "SnowParka":
        t.base_block = 4
        t.effect_ids.append("SnowParka")
    elif tile_id == "DragonPaw":
        t.base_damage = 3
        t.effect_ids.append("DragonPaw")
    elif tile_id == "SurgingFlame":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("SurgingFlame")
    elif tile_id == "FrostTrap":
        t.is_trap = True
        t.skip_inventory = True
        t.is_acquireable = True
        t.is_armed = False
        t.durability = Stat(1)
        t.durability.set(0)
        t.effect_ids.append("FrostTrap")
    elif tile_id == "RedbeardsGlove":
        t.base_damage = 2
        t.effect_ids.append("RedbeardsGlove")
    elif tile_id == "Snowshoes":
        t.base_block = 4
        t.effect_ids.append("Snowshoes")
    elif tile_id == "Blizzard":
        t.requires_confirmation = True
        t.effect_ids.append("Blizzard")
    elif tile_id == "AncientTome":
        t.requires_confirmation = True
        t.draft_filter = "AncientTome"
        t.effect_ids.append("AncientTome")
    elif tile_id == "Jumpstart":
        t.skip_inventory = True
        t.effect_ids.append("Jumpstart")
    elif tile_id == "Disintegrate":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.recharge_max = 3
        t.recharge_mode = "abilities"
        t.disintegrate_damage = 2
        t.effect_ids.append("Disintegrate")
    elif tile_id == "SpellbenderBracers":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("SpellbenderBracers")
    elif tile_id == "ArchmagisAmulet":
        t.requires_target = True
        t.target_filter = "AllAbilitiesRaw"
        t.effect_ids.append("ArchmagisAmulet")
    elif tile_id == "BottledLightning":
        t.skip_inventory = True
        t.effect_ids.append("BottledLightning")
    elif tile_id == "GatheringStorm":
        t.skip_inventory = True
        t.effect_ids.append("GatheringStormCard")
    elif tile_id == "Teleport":
        t.requires_confirmation = True
        t.heal_amount = 4
        t.effect_ids.append("Teleport")
    elif tile_id == "FrostbiteCharm":
        t.requires_target = True
        t.target_filter = "FrozenNonBossMonsters"
        t.effect_ids.append("FrostbiteCharm")
    elif tile_id == "ElementalDestruction":
        t.requires_confirmation = True
        t.effect_ids.append("ElementalDestruction")
    elif tile_id == "LightningStrike":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("LightningStrike")
    elif tile_id == "LeechMana":
        t.requires_target = True
        t.target_filter = "AllMonsters"
        t.effect_ids.append("LeechMana")
    elif tile_id == "ExplosiveRunes":
        t.requires_target = True
        t.target_filter = "AllAbilities"
        t.effect_ids.append("ExplosiveRunes")
    elif tile_id == "IcicleDagger":
        t.base_damage = 2
        t.effect_ids.append("IcicleDagger")
    elif tile_id == "IceArmor":
        t.base_block = 6
        t.recharge_max = 6
        t.recharge_mode = "tiles"
        t.effect_ids.append("IceArmor")
    elif tile_id == "WitchesBroom":
        t.requires_target = True
        t.target_filter = "AllAbilities"
        t.effect_ids.append("WitchesBroom")
    elif tile_id == "MysticEyepatch":
        t.base_block = 2
        t.effect_ids.append("MysticEyepatch")
    elif tile_id == "Warmblooded":
        t.requires_confirmation = True
        t.heal_amount = 2
        t.recharge_mode = "burn"
        t.effect_ids.append("Warmblooded")
    elif tile_id == "RubyRing":
        t.requires_target = True
        t.target_filter = "BurningMonsters"
        t.effect_ids.append("RubyRing")
    elif tile_id == "Blastwave":
        t.requires_confirmation = True
        t.effect_ids.append("Blastwave")
    elif tile_id == "JeweledSlippers":
        t.requires_confirmation = True
        t.effect_ids.append("JeweledSlippers")

    return t


# =============================================================================
# Cost, Stat, Damage, Block, Target, Activation Queries
# =============================================================================

def get_adjusted_gold_cost(tile: Tile, sim: KrumitSimulator) -> int:
    """Exact port of Item.AdjustedCost() and Ability.GetAdjustedGoldCost()."""
    if tile.is_monster or tile.tile_type == "Minion":
        return 0
    if tile.is_trap:
        return tile.cost

    d = sim.dungeon
    cost = tile.cost

    if tile.is_ability:
        if d is not None:
            for perk in d.hero.perks:
                if perk.id == "BalancedPerk" and tile.is_replaceable:
                    cost = 2
        # Board tile ModifyCost + ModifyCostFunc
        if d is not None:
            for bt in d.board.non_null_tiles():
                cost = _apply_tile_modify_cost(bt, tile, cost, d)
            if tile not in d.board.tiles:
                cost = _apply_tile_modify_cost(tile, tile, cost, d)
        # Dungeon special effects
        if d is not None:
            for se in d.special_effects:
                if se == "ModifyCost" and not tile.is_curse:
                    cost += 1
        # Belt tiles (excluding self)
        if d is not None:
            for bt in d.belt.non_null_tiles():
                if bt is not tile:
                    cost = _apply_tile_modify_cost(bt, tile, cost, d)
        # Perks ModifyCost
        if d is not None:
            cost = _apply_perks_modify_cost(d, tile, cost)
        return max(0, cost)

    # Item.AdjustedCost()
    if d is not None:
        for bt in d.belt.non_null_tiles():
            cost = _apply_tile_modify_cost(bt, tile, cost, d)
        for bt in d.board.non_null_tiles():
            if bt not in d.belt.tiles:
                cost = _apply_tile_modify_cost(bt, tile, cost, d)
        if tile not in d.board.tiles:
            cost = _apply_tile_modify_cost(tile, tile, cost, d)
        for se in d.special_effects:
            if se == "ModifyCost" and not tile.is_curse:
                cost += 1
        cost = _apply_perks_modify_cost(d, tile, cost)
    return max(0, cost)


def _apply_tile_modify_cost(source: Tile, target: Tile, cost: int, d: DungeonState) -> int:
    if source is target:
        cost -= source.cost_reduction
    if "GreatAxe" in source.effect_ids and source is target:
        cost = max(0, cost - source.great_axe_cost_reduction)
    if "PlateArmor" in source.effect_ids and source is target:
        cost += sum(1 for t in d.belt.tiles if t is not None and t.is_item)
    if "Stupidity" in source.effect_ids and target.is_ability:
        cost += 1
    if "CurseOfGreed" in source.effect_ids and not target.is_curse:
        cost += 1
    if "OracleRod" in source.effect_ids and source is target:
        cnt = sum(1 for m in d.board.all_monsters() if ("Burn" in m.buffs or "Frozen" in m.buffs))
        cost = max(0, cost - cnt)
    if "Snowshoes" in source.effect_ids and source is target and d.are_initial_tasks_completed:
        seen_ids = set()
        cnt = 0
        for t in d.board.tiles_in_column(source) + d.board.tiles_in_row(source):
            if t is not source and t.is_monster and "Frozen" in t.buffs and id(t) not in seen_ids:
                seen_ids.add(id(t))
                cnt += 1
        cost -= cnt
    return cost


def _apply_perks_modify_cost(d: DungeonState, tile: Tile, cost: int) -> int:
    for perk in d.hero.perks:
        if perk.id == "OneArmed" and tile.is_item:
            cost -= 1
        elif perk.id == "StreetRat" and not perk.street_rat_acquired:
            cost -= 99
    return cost


def get_tile_damage_amount(tile: Tile, sim: KrumitSimulator) -> int:
    """Matches Item.DamageAmount / Ability effect DamageAmount."""
    d = sim.dungeon
    if "NewMightySwing" in tile.effect_ids:
        if d is None or not _is_tile_condition_met(tile, d):
            return 0
        return sum(get_tile_damage_amount(wt, sim) for wt in d.belt.active_tiles() if wt.is_melee_weapon)
    if tile.id == "Slash":
        if d is not None and not _is_tile_condition_met(tile, d):
            return 0
        return 3
    if "ButchersCleaver" in tile.effect_ids:
        dmg = 2
        if d is not None and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and not m.hp.is_max:
                dmg = 4
        dmg += tile.bonus_attack
    elif "Tentacle" in tile.effect_ids:
        dmg = 5 + tile.tentacle_bonus + tile.bonus_attack
    elif "Retaliate" in tile.effect_ids:
        dmg = tile.retaliate_bonus + tile.bonus_attack
    elif "Intimidate" in tile.effect_ids:
        if d is not None and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and d.hero.hp.current <= m.hp.current:
                return 0
        dmg = 2 + tile.bonus_attack
    elif "RageAbility" in tile.effect_ids:
        dmg = (3 if tile.can_use else 0) + tile.bonus_attack
    elif "MysticDagger" in tile.effect_ids:
        dmg = (len(d.board.all_abilities()) if d is not None else 0) + tile.bonus_attack
    elif "IcePick" in tile.effect_ids:
        bonus = 0
        if d is not None and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and "Frozen" in m.buffs:
                bonus = 4
        dmg = 1 + bonus + tile.bonus_attack
    elif "DragonPaw" in tile.effect_ids:
        bonus = 0
        if d is not None and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and "Burn" in m.buffs:
                bonus = m.buffs["Burn"].level + 1
        dmg = 3 + bonus + tile.bonus_attack
    elif "Shatter" in tile.effect_ids:
        if d is not None and not _is_tile_condition_met(tile, d):
            return 0
        return 3 + tile.bonus_attack
    else:
        dmg = tile.base_damage + tile.bonus_attack

    if tile.is_melee_weapon and d is not None:
        for perk in d.hero.perks:
            if perk.id == "Warmonger":
                dmg += 1
    return dmg


def get_tile_block_added(tile: Tile, sim: KrumitSimulator) -> int:
    d = sim.dungeon
    if "Parry" in tile.effect_ids:
        if d is not None and not _is_tile_condition_met(tile, d):
            return 0
        return tile.base_block + tile.bonus_block
    if "Lionguard" in tile.effect_ids:
        if d is not None and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and m.current_attack is not None:
                max_det = 0
                for det in m.current_attack.details:
                    max_det = max(max_det, get_attack_detail_damage(det, m, sim, is_current_attack=True))
                if max_det <= 3:
                    return tile.bonus_block
        return 8 + tile.bonus_block
    return tile.base_block + tile.bonus_block


def get_hero_base_attack(sim: KrumitSimulator) -> int:
    """Exact port of HeroUtil.GetBaseAttack(hero)."""
    d = sim.dungeon
    if d is None:
        return sim.meta.hero.attack.current
    atk = d.hero.attack.current
    m = d.board.tiles[d.battle.monster_slot] if d.battle is not None else None
    for perk in d.hero.perks:
        pid = perk.id
        if pid == "Bandit":
            if m is not None and is_monster_solitary(m, d):
                atk += 1
        elif pid == "Reaper":
            if m is not None and not m.hp.is_max:
                atk += 1
        elif pid == "Judicator":
            if d.health_lost >= 15:
                atk += 1
        elif pid == "Hornet":
            if m is not None and "Poison" in m.buffs:
                has_poison = True
                if not is_hero_quick(sim) and m.buffs["Poison"].level == 0 and m.current_attack is not None and m.current_attack.is_quick:
                    has_poison = False
                if has_poison:
                    atk += 1
        elif pid == "Beggar":
            if len(d.belt.non_null_tiles()) == 0:
                atk += 1
        elif pid == "Scrapper":
            if m is not None and (m.armor > 0 or m.block > 0):
                atk += 2
        elif pid == "PackRat":
            if len(d.belt.non_null_tiles()) == 4:
                atk += 1
        elif pid == "GreedyPerk":
            atk += 1 if d.gold >= 4 else -1
        elif pid == "Valiant":
            if len(d.board.all_monsters()) >= 6:
                atk += 2
        elif pid == "Privileged":
            atk -= 1
        elif pid == "Crafty":
            if m is not None and "Stunned" in m.buffs:
                atk += 1
        elif pid == "Giantslayer":
            if m is not None and m.is_boss:
                atk += 2
        elif pid == "Sneaky":
            if not perk.sneaky_used:
                atk += 1
        elif pid == "MartialArtist":
            has_melee = any(t.is_melee_weapon for t in d.belt.active_tiles())
            atk += -1 if has_melee else 1
        elif pid == "Elementalist":
            if m is not None and ("Burn" in m.buffs or "Poison" in m.buffs or "Frozen" in m.buffs):
                atk += 1
    return atk


def get_hero_block_amount(sim: KrumitSimulator) -> int:
    """Exact port of Hero.BlockAmount = CalculateArmorAfterBuffs(EquippedArmorAmount)."""
    d = sim.dungeon
    if d is None:
        return 0
    amount = 0
    for t in d.belt.active_tiles():
        blk = get_tile_block_added(t, sim)
        if blk > 0:
            amount += blk
    for b in d.hero.buffs.values():
        amount += buff_block_added(b)
    for perk in d.hero.perks:
        if perk.id == "Cautious":
            amount += sum(2 for t in d.belt.active_tiles() if t.is_weapon)
    mult = 1.0
    for b in d.hero.buffs.values():
        mult *= buff_armor_multiplier(b)
    return int(math.ceil(amount * mult))


def get_hero_thorns(sim: KrumitSimulator) -> int:
    d = sim.dungeon
    if d is None:
        return 0
    amount = 0
    for perk in d.hero.perks:
        if perk.id == "Thorny":
            if get_hero_block_amount(sim) > 3:
                amount += 2
    for t in d.belt.active_tiles():
        if "SpikedShield" in t.effect_ids:
            amount += 2
    return amount


def get_hero_self_damage(sim: KrumitSimulator) -> int:
    d = sim.dungeon
    if d is None:
        return 0
    return sum(t.self_damage_after_attacking for t in d.belt.active_tiles())


def has_hero_piercing(sim: KrumitSimulator) -> bool:
    d = sim.dungeon
    if d is None:
        return False
    m = d.board.tiles[d.battle.monster_slot] if d.battle is not None else None
    for t in d.belt.active_tiles():
        if t.is_piercing:
            return True
        if "SnowPiercer" in t.effect_ids and m is not None and "Frozen" in m.buffs:
            return True
    return False


def is_hero_quick(sim: KrumitSimulator) -> bool:
    d = sim.dungeon
    if d is None:
        return False
    for t in d.belt.active_tiles():
        if t.is_quick_tile:
            return True
    for t in d.belt.non_null_tiles():
        if t.is_item and t.item_type == "Armor" and t.is_quick_tile:
            return True
    if "StealthBuff" in d.hero.buffs:
        return True
    return False


def is_monster_solitary(monster: Tile, d: DungeonState) -> bool:
    row = d.board.tiles_in_row(monster)
    return sum(1 for t in row if t.is_monster) == 1


def _is_tile_condition_met(tile: Tile, d: DungeonState) -> bool:
    if tile.requires_weapon:
        return any(t.is_melee_weapon for t in d.belt.active_tiles())
    return True


def can_tile_be_targeted(tile: Tile, d: DungeonState) -> bool:
    if "Collector" in tile.effect_ids:
        return len(d.board.all_monsters()) == 1
    if tile.stealth_active:
        return False
    if "Untargetable" in tile.effect_ids or tile.is_curse or tile.is_blessing or tile.id in ("Tombstone", "RoyalTombstone", "PerfectStorm", "Megaton"):
        return False
    return True


def can_tile_be_selected_on_board(tile: Tile, d: DungeonState) -> bool:
    if tile.is_finished or tile.defended:
        return False
    if "Collector" in tile.effect_ids:
        return len(d.board.all_monsters()) == 1
    return True


def get_valid_targets(source: Tile, sim: KrumitSimulator) -> List[Tile]:
    d = sim.dungeon
    if d is None or not source.requires_target:
        return []
    tf = source.target_filter
    if tf == "BottomRowMonsters":
        return [t for t in d.board.tiles[6:9] if t is not None and t.is_monster and can_tile_be_targeted(t, d)]
    if tf == "NonBossDamagedMonsters":
        return [t for t in d.board.all_monsters() if not t.hp.is_max and not t.is_boss]
    if tf == "MonstersNotInBottomRow":
        return [t for t in d.board.tiles[0:6] if t is not None and t.is_monster and can_tile_be_targeted(t, d)]
    if tf == "TopRowMonsters":
        return [t for t in d.board.tiles[0:3] if t is not None and t.is_monster and can_tile_be_targeted(t, d)]
    if tf == "ArmoredOrBlockedMonsters":
        return [t for t in d.board.all_monsters() if t.armor > 0 or t.block > 0]
    if tf == "AllItems":
        return [t for t in d.board.non_null_tiles() if t.is_item and can_tile_be_targeted(t, d)]
    if tf == "DualWieldWeapons":
        return [
            t
            for t in d.board.non_null_tiles()
            if t.is_item and t.is_weapon and get_adjusted_gold_cost(t, sim) <= 2
        ]
    if tf == "AllMonsters":
        return [t for t in d.board.all_monsters() if can_tile_be_targeted(t, d)]
    if tf == "BattleMonster":
        if d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None:
                return [m]
        return []
    if tf == "AbilitiesWithCost":
        return [t for t in d.board.all_abilities() if get_adjusted_gold_cost(t, sim) > 0]
    if tf == "TilesNotInTopRow":
        return [t for t in d.board.tiles[3:9] if t is not None]
    if tf == "AllAbilities":
        return [t for t in d.board.all_abilities() if can_tile_be_targeted(t, d)]
    if tf == "AllAbilitiesRaw":
        return [t for t in d.board.all_abilities()]
    if tf == "FrozenNonBossMonsters":
        return [t for t in d.board.all_monsters() if (not t.is_boss) and ("Frozen" in t.buffs)]
    if tf == "BurningMonsters":
        return [t for t in d.board.all_monsters() if "Burn" in t.buffs]
    return []


def can_activate_belt_tile(tile: Tile, sim: KrumitSimulator) -> bool:
    d = sim.dungeon
    if d is None:
        return False
    if tile not in d.belt.tiles:
        return False
    # Hero buffs CanTileActivate
    for b in d.hero.buffs.values():
        if not buff_can_tile_activate(b, tile, d):
            return False
    # Board CurseOfSilence & Monster TownGuard (passive from board), plus battle-active CantEquipOtherItemsOfType / Flying
    battle_monster = d.board.tiles[d.battle.monster_slot] if d.battle is not None else None
    for bt in d.board.non_null_tiles():
        if bt.id == "CurseOfSilence":
            if tile.is_ability and tile.is_replaceable and not tile.is_passive:
                return False
        if bt.is_monster:
            if "TownGuard" in bt.effect_ids and tile.is_melee_weapon:
                return False
            if bt is battle_monster:
                if bt.cant_equip_other_type == "Attack" and tile.is_melee_weapon:
                    return False
                if bt.cant_equip_other_type == "Armor" and tile.is_item and tile.item_type == "Armor":
                    return False
                if "Flying" in bt.special_ids and tile.is_melee_weapon:
                    return False
    # Belt sibling CantEquipOtherItemsOfType (Claymore, PlateHelm)
    for bt in d.belt.active_tiles():
        if bt is not tile and bt.cant_equip_other_type is not None:
            if tile.is_item and tile.item_type == bt.cant_equip_other_type:
                return False
    # OneArmed perk
    if d.hero.has_perk("OneArmed") and tile.is_item and not d.belt.is_tile_selected(tile):
        if any(t.is_item for t in d.belt.active_tiles()):
            return False
    # Tile-level checks
    if tile.activate_in_battle_only and d.battle is None:
        return False
    if tile.cant_use_in_battle and d.battle is not None:
        return False
    if not tile.can_use_out_of_battle and d.battle is None:
        return False
    if tile.apply_once_per_battle and tile.used_this_battle:
        return False
    if not tile.can_use:
        return False
    if tile.requires_weapon and not any(t.is_melee_weapon for t in d.belt.active_tiles()):
        return False
    if "DeathblowKatana" in tile.effect_ids and tile.use_counter <= 0:
        return False
    if "LordsHelm" in tile.effect_ids and d.gold <= 0:
        return False
    if "Intimidate" in tile.effect_ids and d.battle is not None:
        m = d.board.tiles[d.battle.monster_slot]
        if m is not None and d.hero.hp.current <= m.hp.current:
            return False
    if "BodySlam" in tile.effect_ids:
        if d.battle is None:
            return False
        armor_amt = sum(get_tile_block_added(t, sim) for t in d.belt.active_tiles() if get_tile_block_added(t, sim) > 0)
        armor_amt += sum(buff_block_added(b) for b in d.hero.buffs.values())
        if d.hero.has_perk("Cautious"):
            armor_amt += sum(2 for t in d.belt.active_tiles() if t.is_weapon)
        if armor_amt <= 0:
            return False
    if "Hamstring" in tile.effect_ids:
        if d.battle is None:
            return False
        m = d.board.tiles[d.battle.monster_slot]
        if m is None or m.current_attack is None or not m.current_attack.has_non_attack_component:
            return False
    if "Retaliate" in tile.effect_ids and tile.retaliate_bonus <= 0:
        return False
    if "Taunt" in tile.effect_ids:
        if not any(t.is_item or t.is_ability for t in d.board.non_null_tiles()):
            return False
    if "BattleSong" in tile.effect_ids:
        if len(d.board.all_weapons()) == 0:
            return False
    if "Shatter" in tile.effect_ids:
        if d.battle is None:
            return False
        m = d.board.tiles[d.battle.monster_slot]
        if m is None or "Frozen" not in m.buffs:
            return False
    if "LightningStorm" in tile.effect_ids or "Blizzard" in tile.effect_ids or "ElementalDestruction" in tile.effect_ids:
        if len(d.board.all_monsters()) == 0:
            return False
    if "Blastwave" in tile.effect_ids:
        if not any(bt is not None and bt.is_monster for bt in d.board.bottom_row()):
            return False
    if "AncientTome" in tile.effect_ids:
        if len(d.acquired_ability_ids) == 0:
            return False
    if tile.requires_target:
        targets = get_valid_targets(tile, sim)
        if d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is None or m not in targets:
                return False
        elif len(targets) == 0:
            return False
    return True


def has_active_confirm_button(tile: Tile, sim: KrumitSimulator) -> bool:
    """True when selecting this tile shows an OK confirmation button."""
    d = sim.dungeon
    if d is None or not d.belt.is_tile_selected(tile):
        return False
    if tile.requires_confirmation or tile.health_cost_confirmation > 0:
        return True
    if d.battle is not None and tile.requires_target:
        return True
    return False


# =============================================================================
# Combat Calculations
# =============================================================================

def get_attack_detail_damage(det: AttackDetail, monster: Tile, sim: KrumitSimulator, is_current_attack: bool = True) -> int:
    if det.type != "Damage":
        return 0
    dmg = det.damage
    d = sim.dungeon
    # Monster specials/effects DamageAmount
    if "Enrage" in monster.effect_ids:
        dmg += monster.enrage_count
    if "PackBonus" in monster.special_ids and monster.pack_bonus_active:
        dmg += 2
    if "Dragon" in monster.effect_ids:
        dmg += _dragon_damage_amount(monster, sim)
    for b in monster.buffs.values():
        if not is_current_attack and b.id == "Frozen":
            continue
        dmg += buff_flat_damage_dealt(b, monster, sim)
    return max(0, dmg)


def get_attack_detail_healing(det: AttackDetail, monster: Tile) -> int:
    if det.type != "Healing":
        return 0
    heal = det.value
    for b in monster.buffs.values():
        heal += buff_flat_healing(b)
    return max(0, heal)


def get_monster_attack_modified_damage(atk: Attack, monster: Tile, sim: KrumitSimulator) -> int:
    return sum(get_attack_detail_damage(det, monster, sim, is_current_attack=True) for det in atk.details)


def get_monster_attack_healing(atk: Attack, monster: Tile) -> int:
    return sum(get_attack_detail_healing(det, monster) for det in atk.details)


def is_monster_attack_piercing(atk: Optional[Attack], monster: Tile) -> bool:
    if atk is None:
        return False
    if atk.is_piercing_raw:
        return "Stunned" not in monster.buffs
    return False


def _dragon_next_threshold(hp_val: int) -> int:
    for thresh in (60, 40, 20):
        if hp_val > thresh:
            return thresh
    return -1


def _dragon_damage_amount(monster: Tile, sim: KrumitSimulator) -> int:
    d = sim.dungeon
    if d is not None and d.battle is not None and d.board.tiles[d.battle.monster_slot] is monster:
        thresh = _dragon_next_threshold(monster.hp.current)
        if not sim._in_attack_execution:
            hero_dmg = calculate_damage_done_by_hero(monster, sim, skip_dragon_preview=True)
            if monster.hp.current - hero_dmg <= thresh:
                return -99
    if "Burn" in monster.buffs:
        return monster.buffs["Burn"].level + 1
    return 0


def calculate_damage_done_by_hero(monster: Optional[Tile], sim: KrumitSimulator, skip_dragon_preview: bool = False) -> int:
    """Exact port of BattleCalculator.CalculateDamageDoneByHero."""
    d = sim.dungeon
    if d is None:
        return 0
    atk = get_hero_base_attack(sim)
    for t in d.belt.tiles:
        if t is None:
            continue
        if d.belt.is_tile_selected(t):
            atk += get_tile_damage_amount(t, sim)
    # BerserkerProcessor + CrusaderProcessor
    for perk in d.hero.perks:
        if perk.id == "Berserker":
            if sum(1 for t in d.belt.active_tiles() if t.is_melee_weapon) >= 2:
                atk += 3
        elif perk.id == "Crusader":
            if d.hero.hp.is_max and not d.hero.is_poisoned:
                if monster is None or monster.current_attack is None or not monster.current_attack.is_quick or "Frozen" in monster.buffs:
                    atk += 1
    # Board passive damage (BlessingOfMight, CurseOfWeakness when adjacent to battle)
    if monster is not None:
        m_idx = d.board.index_of(monster)
        if m_idx != -1:
            for adj in d.board.adjacent_tiles(m_idx):
                if adj is not None and adj.adjacent_passive_damage != 0:
                    atk += adj.adjacent_passive_damage
    # Hero buffs FlatDamageDealt + Monster buffs FlatDamageForOpponent + multipliers
    for b in d.hero.buffs.values():
        atk += buff_flat_damage_dealt(b, d.hero, sim)
    if monster is not None:
        for b in monster.buffs.values():
            atk += buff_flat_damage_for_opponent(b)
    mult = 1.0
    for b in d.hero.buffs.values():
        mult += buff_damage_multiplier(b)
    atk = int(atk * max(0.0, mult))
    # Monster Specials ModifyDamageTakenFunc (Elmer x2 if Stunned)
    if monster is not None and "Elmer" in monster.special_ids and "Stunned" in monster.buffs:
        atk *= 2
    return max(0, atk)


def calculate_damage_received_by_hero(monster: Tile, detail: AttackDetail, sim: KrumitSimulator) -> int:
    dmg = get_attack_detail_damage(detail, monster, sim, is_current_attack=True)
    return max(0, dmg)


def calculate_actual_damage_taken(
    defender_is_hero: bool,
    defender: Any,
    attacker_is_hero: bool,
    attacker: Optional[Any],
    damage: int,
    is_piercing: bool,
    damage_type: str,
    sim: KrumitSimulator,
) -> tuple[int, int]:
    """Returns (actual_hp_loss, post_block_damage)."""
    for b in defender.buffs.values():
        damage += buff_flat_damage_taken(b)
    mult = 1.0
    for b in defender.buffs.values():
        mult += buff_take_damage_multiplier(b)
    damage = int(damage * max(0.0, mult))

    attacker_piercing = False
    if attacker is not None:
        if attacker_is_hero:
            attacker_piercing = has_hero_piercing(sim)
        else:
            attacker_piercing = is_monster_attack_piercing(attacker.current_attack, attacker)

    is_piercing2 = is_piercing or attacker_piercing
    if not is_piercing2 or (attacker is not None and not attacker_piercing and damage_type not in ("Poison", "Thorns")):
        blk = get_hero_block_amount(sim) if defender_is_hero else defender.block
        damage = max(0, damage - int(math.ceil(blk)))
    post_block_damage = damage

    if attacker is not None and not attacker_piercing and damage_type != "Poison":
        arm = 0 if defender_is_hero else defender.armor
        damage = max(0, damage - arm)
    return damage, post_block_damage


def will_parry_trigger(sim: KrumitSimulator) -> bool:
    d = sim.dungeon
    if d is None or d.battle is None:
        return False
    m = d.board.tiles[d.battle.monster_slot]
    if m is None or m.current_attack is None:
        return False
    if d.hero.has_perk("Cautious"):
        return False
    if is_monster_attack_piercing(m.current_attack, m):
        return False
    total = 0
    for det in m.current_attack.details:
        dmg = calculate_damage_received_by_hero(m, det, sim)
        actual, _ = calculate_actual_damage_taken(True, d.hero, False, m, dmg, False, "Physical", sim)
        total += actual
    if total == 0 and get_monster_attack_modified_damage(m.current_attack, m, sim) > 0:
        return get_hero_block_amount(sim) > 0
    return False


def sync_monster_current_attack(sim: KrumitSimulator, monster: Tile) -> None:
    if not monster.attacks:
        monster.current_attack = None
        return
    if "EnemyAttackOverride" in monster.buffs:
        override = monster.buffs["EnemyAttackOverride"].monster_attack
        monster.current_attack = override.clone() if override is not None else monster.attacks[monster.attack_index].clone()
    else:
        monster.current_attack = monster.attacks[monster.attack_index].clone()
    for det in monster.current_attack.details:
        det.is_current_attack = True
    # ToxicVault special effect: Slime attack[0] gains Poison detail
    if sim.dungeon is not None and "ToxicVault" in sim.dungeon.special_effects and monster.id == "Slime":
        if len(monster.attacks[0].details) == 1:
            monster.attacks[0].details.append(
                AttackDetail("Poison", value=2, description="Poison", buff_id="Poison", buff_level=1)
            )
            if monster.attack_index == 0 and len(monster.current_attack.details) == 1:
                monster.current_attack.details.append(
                    AttackDetail("Poison", value=2, description="Poison", buff_id="Poison", buff_level=1, is_current_attack=True)
                )


# =============================================================================
# Healing, Discard, Acquire Bonuses, MaxDeckSize
# =============================================================================

def modify_heal_amount(unit_is_hero: bool, unit: Any, amount: int, sim: KrumitSimulator) -> int:
    if not unit_is_hero:
        return amount
    d = sim.dungeon
    if d is None:
        return amount
    for t in d.belt.non_null_tiles():
        amount += t.modify_hero_healing
    for t in d.board.non_null_tiles():
        if t.is_ability and t.is_curse:
            amount += t.modify_hero_healing
    return amount


def gold_from_discard(tile: Tile, sim: KrumitSimulator) -> int:
    amt = sim.catalog.constants["hero"]["BASE_COINS_FROM_DISCARD"]
    if tile.is_blessing:
        amt += -99
    elif tile.id in ("Tombstone", "RoyalTombstone"):
        amt = 0
    return max(0, amt)


def health_from_discard(tile: Tile, sim: KrumitSimulator) -> int:
    amt = sim.catalog.constants["hero"]["BASE_HP_FROM_DISCARD"]
    d = sim.dungeon
    if d is not None:
        if "BramblesArena" in d.special_effects:
            amt = -9999
        if sim.meta is not None and sim.meta.prestige_level >= 5:
            amt -= 1
        for perk in d.hero.perks:
            if perk.id == "Vampire":
                amt = 0
            elif perk.id == "Scrappy" and tile.id not in ("Tombstone", "RoyalTombstone"):
                amt += 2
    return max(0, amt)


def bonus_health_on_acquire(tile: Tile, sim: KrumitSimulator) -> int:
    d = sim.dungeon
    if d is None:
        return 0
    if tile.is_trap:
        return 0
    amt = 0
    for bt in d.board.non_null_tiles():
        if bt.health_bonus_on_acquire != 0 and bt is tile:
            amt += bt.health_bonus_on_acquire
        if "GatheringStorm" in bt.effect_ids:
            if not tile.is_spawned and not tile.is_drafted and not tile.is_curse and not tile.is_blessing and tile.id not in ("Tombstone", "RoyalTombstone"):
                amt -= 2
        if "CococatSpecial" in bt.effect_ids:
            if (
                not tile.is_spawned
                and not tile.is_drafted
                and not tile.is_curse
                and not tile.is_blessing
                and tile.id not in ("Tombstone", "RoyalTombstone")
                and bt in d.board.tiles_in_row(tile)
                and (tile.is_item or tile.is_ability)
            ):
                amt -= 2
    for perk in d.hero.perks:
        if perk.id == "Sturdy" and tile.is_item and tile.item_type == "Armor":
            amt += 2
    return amt


def bonus_gold_on_acquire(tile: Tile, sim: KrumitSimulator) -> int:
    return max(0, tile.gain_coins_on_acquire)


def max_deck_size(meta: GameState, catalog: Catalog) -> int:
    base = catalog.constants["hero"]["BASE_DECK_SIZE"] + meta.dungeons_completed * 2
    if meta.hero_class == "necromancer" and meta.prestige_level >= 1:
        base -= 1
    if meta.hero_class == "priest" and meta.prestige_level >= 3:
        base -= 1
    for perk in meta.hero.perks:
        if perk.id == "Bandit":
            base -= 1
        elif perk.id == "Intelligent":
            base += 3
    return base
