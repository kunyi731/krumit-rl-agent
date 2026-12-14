"""Data models and Catalog loader for the headless Krumit simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sim.rng import CardPoolManager, DotNetRandom

INFINITE = 2147483647

# Exact reflection order from Dungeons.GetAllSubDungeons() per tier
DUNGEON_TIERS_ORDER: Tuple[Tuple[int, Tuple[str, ...]], ...] = (
    (-1, ("BrunoTutorial",)),
    (0, ("DustyBasement", "GoblinDen", "Anytown")),
    (1, ("CultistHideout", "DankForest", "SlitheringSwamp")),
    (2, ("Boneyard", "Waggu", "BramblesArena")),
    (3, ("AncientDepths", "GlowtechFactory", "PointyPeak")),
    (4, ("MeteorfallTavern", "JackalTown", "ImperialCamp")),
    (5, ("SanguineGrotto", "GhostKingsCrypt", "ThousandYearForest", "GlowtechRetreat")),
    (6, ("ThiefsTower", "ScreamingHills")),
    (7, ("ToxicVault", "SectorZero", "MagmaVents")),
    (8, ("Nukropolis",)),
)


class Stat:
    """Mutable bounded integer stat matching C# Stat class."""

    __slots__ = ("current", "max", "base_max")

    def __init__(self, current: int, max_val: Optional[int] = None, base_max: Optional[int] = None) -> None:
        self.current: int = current
        self.max: int = current if max_val is None else max_val
        self.base_max: int = self.max if base_max is None else base_max

    @property
    def is_max(self) -> bool:
        return self.current >= self.max

    def update(self, delta: int) -> None:
        self.current = max(0, min(self.max, self.current + delta))

    def set(self, val: int) -> None:
        self.current = max(0, min(self.max, val))

    def set_to_max(self) -> None:
        self.current = self.max

    def update_max(self, new_max: int) -> None:
        self.max = max(0, new_max)
        if self.current > self.max:
            self.current = self.max

    def update_bonus_max(self, delta: int) -> None:
        self.max = max(0, self.max + delta)
        if self.current > self.max:
            self.current = self.max

    def clone(self) -> Stat:
        return Stat(self.current, self.max, self.base_max)


class Buff:
    """Unit buff / debuff instance."""

    __slots__ = (
        "id",
        "name",
        "level",
        "is_buff",
        "is_stackable",
        "has_stealth",
        "level_bonus",
        "flat_damage_added",
        "amount",
        "delta",
        "damage_bonus",
        "monster_attack",
        "has_been_attached",
        "is_triggered",
    )

    def __init__(
        self,
        buff_id: str,
        name: str = "",
        level: int = 0,
        is_buff: bool = False,
        is_stackable: bool = True,
        has_stealth: bool = False,
        level_bonus: int = 0,
        flat_damage_added: int = 0,
        amount: int = 0,
        delta: int = 0,
        damage_bonus: int = 0,
        monster_attack: Optional[Attack] = None,
    ) -> None:
        self.id = buff_id
        self.name = name or buff_id
        self.level = level
        self.is_buff = is_buff
        self.is_stackable = is_stackable
        self.has_stealth = has_stealth
        self.level_bonus = level_bonus
        self.flat_damage_added = flat_damage_added
        self.amount = amount
        self.delta = delta
        self.damage_bonus = damage_bonus
        self.monster_attack = monster_attack
        self.has_been_attached = False
        self.is_triggered = False

    def clone(self) -> Buff:
        b = Buff(
            buff_id=self.id,
            name=self.name,
            level=self.level,
            is_buff=self.is_buff,
            is_stackable=self.is_stackable,
            has_stealth=self.has_stealth,
            level_bonus=self.level_bonus,
            flat_damage_added=self.flat_damage_added,
            amount=self.amount,
            delta=self.delta,
            damage_bonus=self.damage_bonus,
            monster_attack=self.monster_attack.clone() if self.monster_attack is not None else None,
        )
        b.has_been_attached = self.has_been_attached
        b.is_triggered = self.is_triggered
        return b


class AttackDetail:
    """Single detail entry inside a monster Attack."""

    __slots__ = (
        "type",
        "value",
        "damage",
        "armor",
        "healing",
        "self_damage",
        "description",
        "buff_id",
        "buff_level",
        "special_id",
        "is_current_attack",
    )

    def __init__(
        self,
        detail_type: str,
        value: int = 0,
        damage: int = 0,
        armor: int = 0,
        healing: int = 0,
        self_damage: int = 0,
        description: str = "",
        buff_id: Optional[str] = None,
        buff_level: int = 0,
        special_id: Optional[str] = None,
        is_current_attack: bool = False,
    ) -> None:
        self.type = detail_type
        self.value = value
        self.damage = damage
        self.armor = armor
        self.healing = healing
        self.self_damage = self_damage
        self.description = description
        self.buff_id = buff_id
        self.buff_level = buff_level
        self.special_id = special_id
        self.is_current_attack = is_current_attack

    def clone(self) -> AttackDetail:
        return AttackDetail(
            detail_type=self.type,
            value=self.value,
            damage=self.damage,
            armor=self.armor,
            healing=self.healing,
            self_damage=self.self_damage,
            description=self.description,
            buff_id=self.buff_id,
            buff_level=self.buff_level,
            special_id=self.special_id,
            is_current_attack=self.is_current_attack,
        )


class Attack:
    """Monster attack pattern step."""

    __slots__ = ("name", "details")

    def __init__(self, name: str = "", details: Optional[List[AttackDetail]] = None) -> None:
        self.name = name
        self.details: List[AttackDetail] = details if details is not None else []

    @property
    def damage(self) -> int:
        return sum(d.damage for d in self.details)

    @property
    def healing_raw(self) -> int:
        return sum(d.value for d in self.details if d.type == "Healing")

    @property
    def armor(self) -> int:
        return sum(d.armor for d in self.details)

    @property
    def self_damage(self) -> int:
        return sum(d.self_damage for d in self.details)

    @property
    def is_noop(self) -> bool:
        return any(d.type == "Noop" for d in self.details)

    @property
    def is_quick(self) -> bool:
        return any(d.type == "Quick" for d in self.details)

    @property
    def is_piercing_raw(self) -> bool:
        return any(d.type == "Piercing" for d in self.details)

    @property
    def is_poisonous(self) -> bool:
        return any(d.type == "Poison" for d in self.details)

    @property
    def is_wounding(self) -> bool:
        return any(d.type == "Debuff" and d.buff_id == "Wounded" for d in self.details)

    @property
    def is_disarm(self) -> bool:
        return any(d.type == "Debuff" and d.buff_id == "Disarm" for d in self.details)

    @property
    def is_special(self) -> bool:
        return any(d.type == "Special" for d in self.details)

    @property
    def has_non_attack_component(self) -> bool:
        return (
            self.is_quick
            or self.is_disarm
            or self.is_piercing_raw
            or self.is_poisonous
            or self.armor > 0
            or self.healing_raw > 0
            or self.is_special
        )

    def clone(self) -> Attack:
        return Attack(self.name, [d.clone() for d in self.details])


class Tile:
    """Base game tile (Item, Ability, Monster, Minion, or generic Tile)."""

    __slots__ = (
        "id",
        "guid",
        "name",
        "tile_type",
        "item_type",
        "primary_attribute",
        "cost",
        "base_damage",
        "base_block",
        "durability",
        "is_piercing",
        "is_curse",
        "is_blessing",
        "is_acquireable",
        "is_discardable",
        "is_replaceable",
        "skip_inventory",
        "can_use_out_of_battle",
        "requires_target",
        "is_trap",
        "is_forbidden_to_initial_spawn",
        "is_spawned",
        "is_drafted",
        "is_fusable",
        "is_passive",
        "hide_gold_cost",
        "is_finished",
        "sprite_color_red",
        "description",
        # Mutable per-tile effect/state fields
        "effect_ids",
        "cost_reduction",
        "great_axe_cost_reduction",
        "bonus_attack",
        "bonus_block",
        "self_damage_after_attacking",
        "gain_coins_on_acquire",
        "heal_amount",
        "recharge_max",
        "recharge_progress",
        "can_use",
        "used_this_battle",
        "use_counter",
        "tentacle_bonus",
        "retaliate_bonus",
        "boast_amount",
        "bottom_row_triggered",
        "storm_processed_bottom",
        "megaton_triggered",
        "apply_once_per_battle",
        "requires_confirmation",
        "health_cost_confirmation",
        "requires_weapon",
        "activate_in_battle_only",
        "cant_use_in_battle",
        "cant_equip_other_type",
        "is_quick_tile",
        "temp_block_amount",
        "target_filter",
        "draft_filter",
        "draft_ids",
        "health_bonus_on_acquire",
        "modify_hero_healing",
        "passive_damage",
        "adjacent_passive_damage",
        "is_armed",
        "trap_pre_gravity_guids",
        "disintegrate_damage",
        "recharge_mode",
        # Monster fields (only used when tile_type == "Monster")
        "hp",
        "block",
        "armor",
        "is_boss",
        "is_elite",
        "is_introduced",
        "is_quick_monster",
        "attack_index",
        "attacks",
        "current_attack",
        "buffs",
        "starting_buffs",
        "special_ids",
        "stealth_active",
        "defended",
        "enrage_count",
        "pack_bonus_active",
        "fly_away_triggered",
        "uberlich_should_doom",
        "special_description",
        "extra_gold_on_kill",
        "is_corrupted_death_replace",
    )

    def __init__(self, tile_id: str, guid: str = "") -> None:
        self.id: str = tile_id
        self.guid: str = guid
        self.name: str = tile_id
        self.tile_type: str = "Tile"
        self.item_type: Optional[str] = None
        self.primary_attribute: str = "None"
        self.cost: int = 0
        self.base_damage: int = 0
        self.base_block: int = 0
        self.durability: Stat = Stat(0)
        self.is_piercing: bool = False
        self.is_curse: bool = False
        self.is_blessing: bool = False
        self.is_acquireable: bool = True
        self.is_discardable: bool = True
        self.is_replaceable: bool = True
        self.skip_inventory: bool = False
        self.can_use_out_of_battle: bool = True
        self.requires_target: bool = False
        self.is_trap: bool = False
        self.is_forbidden_to_initial_spawn: bool = False
        self.is_spawned: bool = False
        self.is_drafted: bool = False
        self.is_fusable: bool = False
        self.is_passive: bool = False
        self.hide_gold_cost: bool = False
        self.is_finished: bool = False
        self.sprite_color_red: bool = False
        self.description: str = ""

        self.effect_ids: List[str] = []
        self.cost_reduction: int = 0
        self.great_axe_cost_reduction: int = 0
        self.bonus_attack: int = 0
        self.bonus_block: int = 0
        self.self_damage_after_attacking: int = 0
        self.gain_coins_on_acquire: int = 0
        self.heal_amount: int = 0
        self.recharge_max: int = 0
        self.recharge_progress: int = 0
        self.can_use: bool = True
        self.used_this_battle: bool = False
        self.use_counter: int = 0
        self.tentacle_bonus: int = 0
        self.retaliate_bonus: int = 0
        self.boast_amount: int = 4
        self.bottom_row_triggered: bool = False
        self.storm_processed_bottom: bool = False
        self.megaton_triggered: bool = False
        self.apply_once_per_battle: bool = False
        self.requires_confirmation: bool = False
        self.health_cost_confirmation: int = 0
        self.requires_weapon: bool = False
        self.activate_in_battle_only: bool = False
        self.cant_use_in_battle: bool = False
        self.cant_equip_other_type: Optional[str] = None
        self.is_quick_tile: bool = False
        self.temp_block_amount: int = 0
        self.target_filter: Optional[str] = None
        self.draft_filter: Optional[str] = None
        self.draft_ids: Optional[List[str]] = None
        self.health_bonus_on_acquire: int = 0
        self.modify_hero_healing: int = 0
        self.passive_damage: int = 0
        self.adjacent_passive_damage: int = 0
        self.is_armed: bool = False
        self.trap_pre_gravity_guids: Optional[List[str]] = None
        self.disintegrate_damage: int = 2
        self.recharge_mode: str = ""

        self.hp: Stat = Stat(0)
        self.block: int = 0
        self.armor: int = 0
        self.is_boss: bool = False
        self.is_elite: bool = False
        self.is_introduced: bool = False
        self.is_quick_monster: bool = False
        self.attack_index: int = 0
        self.attacks: List[Attack] = []
        self.current_attack: Optional[Attack] = None
        self.buffs: Dict[str, Buff] = {}
        self.starting_buffs: List[Buff] = []
        self.special_ids: List[str] = []
        self.stealth_active: bool = False
        self.defended: bool = False
        self.enrage_count: int = 0
        self.pack_bonus_active: bool = False
        self.fly_away_triggered: bool = False
        self.uberlich_should_doom: bool = False
        self.special_description: str = ""
        self.extra_gold_on_kill: int = 0
        self.is_corrupted_death_replace: bool = False

    @property
    def is_monster(self) -> bool:
        return self.tile_type == "Monster"

    @property
    def is_item(self) -> bool:
        return self.tile_type == "Item"

    @property
    def is_ability(self) -> bool:
        return self.tile_type == "Ability"

    @property
    def is_weapon(self) -> bool:
        return self.tile_type == "Item" and self.item_type in ("Attack", "Ranged")

    @property
    def is_melee_weapon(self) -> bool:
        return self.tile_type == "Item" and self.item_type == "Attack"

    @property
    def is_defender(self) -> bool:
        return "Defender" in self.effect_ids or "Defender" in self.special_ids

    @property
    def recharge_count(self) -> int:
        if not self.can_use and self.recharge_max > 0:
            return max(0, self.recharge_max - self.recharge_progress)
        return 0

    def clone(self, new_guid: Optional[str] = None) -> Tile:
        t = Tile(self.id, new_guid if new_guid is not None else self.guid)
        t.name = self.name
        t.tile_type = self.tile_type
        t.item_type = self.item_type
        t.primary_attribute = self.primary_attribute
        t.cost = self.cost
        t.base_damage = self.base_damage
        t.base_block = self.base_block
        t.durability = self.durability.clone()
        t.is_piercing = self.is_piercing
        t.is_curse = self.is_curse
        t.is_blessing = self.is_blessing
        t.is_acquireable = self.is_acquireable
        t.is_discardable = self.is_discardable
        t.is_replaceable = self.is_replaceable
        t.skip_inventory = self.skip_inventory
        t.can_use_out_of_battle = self.can_use_out_of_battle
        t.requires_target = self.requires_target
        t.is_trap = self.is_trap
        t.is_forbidden_to_initial_spawn = self.is_forbidden_to_initial_spawn
        t.is_spawned = self.is_spawned
        t.is_drafted = self.is_drafted
        t.is_fusable = self.is_fusable
        t.is_passive = self.is_passive
        t.hide_gold_cost = self.hide_gold_cost
        t.is_finished = self.is_finished
        t.sprite_color_red = self.sprite_color_red
        t.description = self.description

        t.effect_ids = self.effect_ids[:]
        t.cost_reduction = self.cost_reduction
        t.great_axe_cost_reduction = self.great_axe_cost_reduction
        t.bonus_attack = self.bonus_attack
        t.bonus_block = self.bonus_block
        t.self_damage_after_attacking = self.self_damage_after_attacking
        t.gain_coins_on_acquire = self.gain_coins_on_acquire
        t.heal_amount = self.heal_amount
        t.recharge_max = self.recharge_max
        t.recharge_progress = self.recharge_progress
        t.can_use = self.can_use
        t.used_this_battle = self.used_this_battle
        t.use_counter = self.use_counter
        t.tentacle_bonus = self.tentacle_bonus
        t.retaliate_bonus = self.retaliate_bonus
        t.boast_amount = self.boast_amount
        t.bottom_row_triggered = self.bottom_row_triggered
        t.storm_processed_bottom = self.storm_processed_bottom
        t.megaton_triggered = self.megaton_triggered
        t.apply_once_per_battle = self.apply_once_per_battle
        t.requires_confirmation = self.requires_confirmation
        t.health_cost_confirmation = self.health_cost_confirmation
        t.requires_weapon = self.requires_weapon
        t.activate_in_battle_only = self.activate_in_battle_only
        t.cant_use_in_battle = self.cant_use_in_battle
        t.cant_equip_other_type = self.cant_equip_other_type
        t.is_quick_tile = self.is_quick_tile
        t.temp_block_amount = self.temp_block_amount
        t.target_filter = self.target_filter
        t.draft_filter = self.draft_filter
        t.draft_ids = self.draft_ids[:] if self.draft_ids is not None else None
        t.health_bonus_on_acquire = self.health_bonus_on_acquire
        t.modify_hero_healing = self.modify_hero_healing
        t.passive_damage = self.passive_damage
        t.adjacent_passive_damage = self.adjacent_passive_damage
        t.is_armed = self.is_armed
        t.trap_pre_gravity_guids = self.trap_pre_gravity_guids[:] if self.trap_pre_gravity_guids is not None else None
        t.disintegrate_damage = self.disintegrate_damage
        t.recharge_mode = self.recharge_mode

        t.hp = self.hp.clone()
        t.block = self.block
        t.armor = self.armor
        t.is_boss = self.is_boss
        t.is_elite = self.is_elite
        t.is_introduced = self.is_introduced
        t.is_quick_monster = self.is_quick_monster
        t.attack_index = self.attack_index
        t.attacks = [a.clone() for a in self.attacks]
        t.current_attack = self.current_attack.clone() if self.current_attack is not None else None
        t.buffs = {k: v.clone() for k, v in self.buffs.items()}
        t.starting_buffs = [b.clone() for b in self.starting_buffs]
        t.special_ids = self.special_ids[:]
        t.stealth_active = self.stealth_active
        t.defended = self.defended
        t.enrage_count = self.enrage_count
        t.pack_bonus_active = self.pack_bonus_active
        t.fly_away_triggered = self.fly_away_triggered
        t.uberlich_should_doom = self.uberlich_should_doom
        t.special_description = self.special_description
        t.extra_gold_on_kill = self.extra_gold_on_kill
        t.is_corrupted_death_replace = self.is_corrupted_death_replace
        return t


class PerkInstance:
    """Acquired or template perk with per-dungeon mutable counters."""

    __slots__ = (
        "id",
        "name",
        "description",
        "forester_exhausted",
        "judicator_health_lost",
        "street_rat_acquired",
        "chill_can_use",
        "tinker_discarded",
        "sneaky_used",
        "salamander_used",
    )

    def __init__(self, perk_id: str, name: str = "", description: str = "") -> None:
        self.id = perk_id
        self.name = name or perk_id
        self.description = description
        self.forester_exhausted = False
        self.judicator_health_lost = 0
        self.street_rat_acquired = False
        self.chill_can_use = True
        self.tinker_discarded = 0
        self.sneaky_used = False
        self.salamander_used = False

    def reset_for_dungeon(self) -> None:
        self.forester_exhausted = False
        self.judicator_health_lost = 0
        self.street_rat_acquired = False
        self.chill_can_use = True
        self.tinker_discarded = 0
        self.sneaky_used = False
        self.salamander_used = False

    def clone(self) -> PerkInstance:
        p = PerkInstance(self.id, self.name, self.description)
        p.forester_exhausted = self.forester_exhausted
        p.judicator_health_lost = self.judicator_health_lost
        p.street_rat_acquired = self.street_rat_acquired
        p.chill_can_use = self.chill_can_use
        p.tinker_discarded = self.tinker_discarded
        p.sneaky_used = self.sneaky_used
        p.salamander_used = self.salamander_used
        return p


class Hero:
    """Hero unit inside a dungeon or run."""

    __slots__ = ("hero_class", "name", "hp", "attack", "perks", "buffs")

    def __init__(self, hero_class: str, name: str, base_hp: int = 10, base_attack: int = 2) -> None:
        self.hero_class = hero_class
        self.name = name
        self.hp = Stat(base_hp)
        self.attack = Stat(base_attack)
        self.perks: List[PerkInstance] = []
        self.buffs: Dict[str, Buff] = {}

    @property
    def has_regeneration(self) -> bool:
        return "Regenerate" in self.buffs

    @property
    def is_poisoned(self) -> bool:
        return "Poison" in self.buffs

    def has_perk(self, perk_id: str) -> bool:
        return any(p.id == perk_id for p in self.perks)

    def get_perk(self, perk_id: str) -> Optional[PerkInstance]:
        for p in self.perks:
            if p.id == perk_id:
                return p
        return None

    def clone(self) -> Hero:
        h = Hero(self.hero_class, self.name, self.hp.current, self.attack.current)
        h.hp = self.hp.clone()
        h.attack = self.attack.clone()
        h.perks = [p.clone() for p in self.perks]
        h.buffs = {k: v.clone() for k, v in self.buffs.items()}
        return h


class Board:
    """3x3 dungeon board (indices 0..8, row-major top-left=0, bottom-right=8)."""

    __slots__ = ("tiles", "selected_slot")

    def __init__(self) -> None:
        self.tiles: List[Optional[Tile]] = [None] * 9
        self.selected_slot: Optional[int] = None

    def index_of(self, tile: Tile) -> int:
        for i, t in enumerate(self.tiles):
            if t is tile:
                return i
        return -1

    def non_null_tiles(self) -> List[Tile]:
        return [t for t in self.tiles if t is not None]

    def all_monsters(self) -> List[Tile]:
        return [t for t in self.tiles if t is not None and t.is_monster]

    def all_weapons(self) -> List[Tile]:
        return [t for t in self.tiles if t is not None and t.is_melee_weapon]

    def all_abilities(self) -> List[Tile]:
        return [t for t in self.tiles if t is not None and t.is_ability]

    def all_items(self) -> List[Tile]:
        return [t for t in self.tiles if t is not None and t.is_item]

    def bottom_row(self) -> List[Optional[Tile]]:
        return [self.tiles[6], self.tiles[7], self.tiles[8]]

    def top_row(self) -> List[Optional[Tile]]:
        return [self.tiles[0], self.tiles[1], self.tiles[2]]

    def tiles_in_row(self, tile: Tile) -> List[Tile]:
        idx = self.index_of(tile)
        if idx == -1:
            return []
        row_start = (idx // 3) * 3
        return [self.tiles[row_start + c] for c in range(3) if self.tiles[row_start + c] is not None]

    def tiles_in_column(self, tile: Tile) -> List[Tile]:
        idx = self.index_of(tile)
        if idx == -1:
            return []
        col = idx % 3
        return [self.tiles[col + r * 3] for r in range(3) if self.tiles[col + r * 3] is not None]

    def adjacent_tiles(self, tile_index: int) -> List[Optional[Tile]]:
        if tile_index < 0 or tile_index >= 9:
            return []
        x = tile_index % 3
        y = tile_index // 3
        res: List[Optional[Tile]] = []
        if x - 1 >= 0:
            res.append(self.tiles[y * 3 + (x - 1)])
        if x + 1 < 3:
            res.append(self.tiles[y * 3 + (x + 1)])
        if y - 1 >= 0:
            res.append(self.tiles[(y - 1) * 3 + x])
        if y + 1 < 3:
            res.append(self.tiles[(y + 1) * 3 + x])
        return res

    def empty_indices(self) -> List[int]:
        return [i for i, t in enumerate(self.tiles) if t is None]

    def position_after_gravity(self, tile_index: int) -> int:
        pos = 0 if tile_index == 0 else (tile_index % 3)
        while pos + 3 < 9 and self.tiles[pos + 3] is None:
            pos += 3
        return pos

    def clone(self) -> Board:
        b = Board()
        b.tiles = [t.clone() if t is not None else None for t in self.tiles]
        b.selected_slot = self.selected_slot
        return b


class Belt:
    """4-slot hero belt."""

    __slots__ = ("tiles", "selected_slots")

    def __init__(self) -> None:
        self.tiles: List[Optional[Tile]] = [None, None, None, None]
        self.selected_slots: List[int] = []

    def find_first_empty_slot(self) -> int:
        for i, t in enumerate(self.tiles):
            if t is None:
                return i
        return -1

    def index_of(self, tile: Tile) -> int:
        for i, t in enumerate(self.tiles):
            if t is tile:
                return i
        return -1

    def is_slot_selected(self, slot: int) -> bool:
        return slot in self.selected_slots

    def is_tile_selected(self, tile: Tile) -> bool:
        idx = self.index_of(tile)
        return idx != -1 and idx in self.selected_slots

    def select_slot(self, slot: int, selected: bool = True) -> None:
        if selected:
            if slot not in self.selected_slots and 0 <= slot < 4 and self.tiles[slot] is not None:
                self.selected_slots.append(slot)
        else:
            if slot in self.selected_slots:
                self.selected_slots.remove(slot)

    def select_tile(self, tile: Tile, selected: bool = True) -> None:
        idx = self.index_of(tile)
        if idx != -1:
            self.select_slot(idx, selected)

    def non_null_tiles(self) -> List[Tile]:
        return [t for t in self.tiles if t is not None]

    def active_tiles(self) -> List[Tile]:
        return [self.tiles[s] for s in self.selected_slots if self.tiles[s] is not None]

    def clone(self) -> Belt:
        b = Belt()
        b.tiles = [t.clone() if t is not None else None for t in self.tiles]
        b.selected_slots = self.selected_slots[:]
        return b


class BattleState:
    """Active monster battle state."""

    __slots__ = ("monster_slot", "has_hero_attacked_at_least_once", "should_continue_battle", "is_fleeing")

    def __init__(self, monster_slot: int) -> None:
        self.monster_slot = monster_slot
        self.has_hero_attacked_at_least_once = False
        self.should_continue_battle = True
        self.is_fleeing = False

    def clone(self) -> BattleState:
        b = BattleState(self.monster_slot)
        b.has_hero_attacked_at_least_once = self.has_hero_attacked_at_least_once
        b.should_continue_battle = self.should_continue_battle
        b.is_fleeing = self.is_fleeing
        return b


class DungeonState:
    """Per-dungeon runtime state."""

    __slots__ = (
        "gold",
        "are_initial_tasks_completed",
        "hero",
        "board",
        "belt",
        "dungeon_deck",
        "queued_tiles_to_add",
        "battle",
        "discarded_tile_count",
        "discarded_tile_ids",
        "health_lost",
        "exhausted_tile_ids",
        "special_effects",
        "last_selected_board_slot",
        "acquired_ability_ids",
    )

    def __init__(self, hero: Hero) -> None:
        self.gold = 0
        self.are_initial_tasks_completed = False
        self.hero = hero
        self.board = Board()
        self.belt = Belt()
        self.dungeon_deck: List[Tile] = []
        self.queued_tiles_to_add: List[Tile] = []
        self.battle: Optional[BattleState] = None
        self.discarded_tile_count = 0
        self.discarded_tile_ids: List[str] = []
        self.health_lost = 0
        self.exhausted_tile_ids: List[str] = []
        self.special_effects: List[str] = []
        self.last_selected_board_slot: int = -1
        self.acquired_ability_ids: List[str] = []

    def clone(self) -> DungeonState:
        d = DungeonState(self.hero.clone())
        d.gold = self.gold
        d.are_initial_tasks_completed = self.are_initial_tasks_completed
        d.board = self.board.clone()
        d.belt = self.belt.clone()
        d.dungeon_deck = [t.clone() for t in self.dungeon_deck]
        d.queued_tiles_to_add = [t.clone() for t in self.queued_tiles_to_add]
        d.battle = self.battle.clone() if self.battle is not None else None
        d.discarded_tile_count = self.discarded_tile_count
        d.discarded_tile_ids = self.discarded_tile_ids[:]
        d.health_lost = self.health_lost
        d.exhausted_tile_ids = self.exhausted_tile_ids[:]
        d.special_effects = self.special_effects[:]
        d.last_selected_board_slot = self.last_selected_board_slot
        d.acquired_ability_ids = self.acquired_ability_ids[:]
        return d


class SubDungeonDef:
    """Journey sub-dungeon entry."""

    __slots__ = ("id", "name", "description", "tier", "monsters", "special_effects", "rewards", "is_completed")

    def __init__(
        self,
        dungeon_id: str,
        name: str,
        description: str,
        tier: int,
        monsters: List[Tuple[str, int]],
        special_effects: List[str],
        rewards: Optional[List[str]] = None,
        is_completed: bool = False,
    ) -> None:
        self.id = dungeon_id
        self.name = name
        self.description = description
        self.tier = tier
        self.monsters = monsters
        self.special_effects = special_effects
        self.rewards = rewards if rewards is not None else []
        self.is_completed = is_completed

    def clone(self) -> SubDungeonDef:
        return SubDungeonDef(
            self.id,
            self.name,
            self.description,
            self.tier,
            self.monsters[:],
            self.special_effects[:],
            self.rewards[:],
            self.is_completed,
        )


class GameState:
    """Meta-run state across dungeons."""

    __slots__ = (
        "hero_class",
        "hero_name",
        "seed",
        "prestige_level",
        "gems",
        "total_gems_earned",
        "dungeons_completed",
        "current_dungeon_index",
        "is_victory",
        "is_defeat",
        "shop_rerolls",
        "hero",
        "hero_deck",
        "available_perks",
        "journey",
        "dungeon_complete_unused_item_count",
        "shop_items",
        "treasure_items",
        "perk_choices",
        "draft_items",
        "monsters_defeated",
        "tiles_acquired",
        "damage_dealt",
        "damage_blocked",
        "gold_earned",
        "one_hit_kos",
        "rng",
    )

    def __init__(self, seed: int, hero_class: str, hero_name: str) -> None:
        self.hero_class = hero_class
        self.hero_name = hero_name
        self.seed = seed
        self.prestige_level = 0
        self.gems = 0
        self.total_gems_earned = 0
        self.dungeons_completed = 0
        self.current_dungeon_index = 0
        self.is_victory = False
        self.is_defeat = False
        self.shop_rerolls = 0
        self.hero = Hero(hero_class, hero_name)
        self.hero_deck: List[Tile] = []
        self.available_perks: List[str] = []
        self.journey: List[SubDungeonDef] = []
        self.dungeon_complete_unused_item_count = 0
        self.shop_items: List[Optional[Tile]] = []
        self.treasure_items: List[Tile] = []
        self.perk_choices: List[PerkInstance] = []
        self.draft_items: List[Tile] = []
        self.monsters_defeated = 0
        self.tiles_acquired = 0
        self.damage_dealt = 0
        self.damage_blocked = 0
        self.gold_earned = 0
        self.one_hit_kos = 0
        self.rng = DotNetRandom(seed)

    def update_gems(self, delta: int) -> None:
        if delta > 0:
            self.total_gems_earned += delta
        self.gems += delta

    def clone(self) -> GameState:
        g = GameState(self.seed, self.hero_class, self.hero_name)
        g.prestige_level = self.prestige_level
        g.gems = self.gems
        g.total_gems_earned = self.total_gems_earned
        g.dungeons_completed = self.dungeons_completed
        g.current_dungeon_index = self.current_dungeon_index
        g.is_victory = self.is_victory
        g.is_defeat = self.is_defeat
        g.shop_rerolls = self.shop_rerolls
        g.hero = self.hero.clone()
        g.hero_deck = [t.clone() for t in self.hero_deck]
        g.available_perks = self.available_perks[:]
        g.journey = [d.clone() for d in self.journey]
        g.dungeon_complete_unused_item_count = self.dungeon_complete_unused_item_count
        g.shop_items = [t.clone() if t is not None else None for t in self.shop_items]
        g.treasure_items = [t.clone() for t in self.treasure_items]
        g.perk_choices = [p.clone() for p in self.perk_choices]
        g.draft_items = [t.clone() for t in self.draft_items]
        g.monsters_defeated = self.monsters_defeated
        g.tiles_acquired = self.tiles_acquired
        g.damage_dealt = self.damage_dealt
        g.damage_blocked = self.damage_blocked
        g.gold_earned = self.gold_earned
        g.one_hit_kos = self.one_hit_kos
        g.rng = self.rng.clone()
        return g


class Catalog:
    """Immutable loaded catalog from data/*.json + data/card-pools.csv."""

    def __init__(
        self,
        cards_list: List[Dict[str, Any]],
        monsters_list: List[Dict[str, Any]],
        perks_list: List[Dict[str, Any]],
        dungeons_list: List[Dict[str, Any]],
        heroes_list: List[Dict[str, Any]],
        constants: Dict[str, Any],
        card_pools: CardPoolManager,
    ) -> None:
        self.cards_list = cards_list
        self.cards_by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in cards_list}
        self.monsters_list = monsters_list
        self.monsters_by_id: Dict[str, Dict[str, Any]] = {m["id"]: m for m in monsters_list}
        self.perks_list = perks_list
        self.perks_by_id: Dict[str, Dict[str, Any]] = {p["id"]: p for p in perks_list}
        self.dungeons_list = dungeons_list
        self.dungeons_by_id: Dict[str, Dict[str, Any]] = {d["id"]: d for d in dungeons_list}
        self.heroes_by_class: Dict[str, Dict[str, Any]] = {h["heroClass"]: h for h in heroes_list}
        self.constants = constants
        self.card_pools = card_pools

        # Precompute blessing and curse IDs in exact TileFactory.AllTiles() order
        self.blessing_ids: List[str] = [c["id"] for c in cards_list if c.get("isBlessing")]
        self.curse_ids: List[str] = [c["id"] for c in cards_list if c.get("isCurse")]
        self.all_tile_ids: List[str] = [c["id"] for c in cards_list]

        # Precompute dungeon list per tier in exact C# Dungeons.GetAllSubDungeons() reflection order
        self.dungeons_by_tier: Dict[int, List[Dict[str, Any]]] = {}
        for tier, ids in DUNGEON_TIERS_ORDER:
            self.dungeons_by_tier[tier] = [self.dungeons_by_id[did] for did in ids if did in self.dungeons_by_id]

    @classmethod
    def load(cls, data_dir: Optional[Path] = None) -> Catalog:
        if data_dir is None:
            data_dir = Path(__file__).resolve().parent.parent / "data"
        with open(data_dir / "cards.json", "r", encoding="utf-8") as f:
            cards_list = json.load(f)
        with open(data_dir / "monsters.json", "r", encoding="utf-8") as f:
            monsters_list = json.load(f)
        with open(data_dir / "perks.json", "r", encoding="utf-8") as f:
            perks_list = json.load(f)
        with open(data_dir / "dungeons.json", "r", encoding="utf-8") as f:
            dungeons_list = json.load(f)
        with open(data_dir / "heroes.json", "r", encoding="utf-8") as f:
            heroes_list = json.load(f)
        with open(data_dir / "constants.json", "r", encoding="utf-8") as f:
            constants = json.load(f)
        card_pools = CardPoolManager(data_dir / "card-pools.csv")
        return cls(cards_list, monsters_list, perks_list, dungeons_list, heroes_list, constants, card_pools)

    def perk_ids_for_hero(self, hero_class: str) -> List[str]:
        """Exact port of PerkUtil.PerkListForHero(heroClass) preserving TileFactory.AllTraits() order."""
        res: List[str] = []
        for p in self.perks_list:
            if p.get("isStartingPerk"):
                continue
            inc = p.get("includedClasses")
            if not inc or hero_class in inc:
                res.append(p["id"])
        return res

    def shop_cost_for_tile_id(self, tile_id: str, prestige_level: int = 0) -> int:
        entry = self.card_pools.entry_for_tile_id(tile_id)
        gems = self.constants["gems"]
        if entry.rarity == 0:
            cost = gems["SHOP_COMMON"]
        elif entry.rarity == 1:
            cost = gems["SHOP_RARE"]
        elif entry.rarity == 2:
            cost = gems["SHOP_EPIC"]
        else:
            cost = 5
        if prestige_level >= 2:
            cost += 5
        return cost
