"""100%-faithful pure-Python headless Bruno / Krumit's Tale simulator."""

from __future__ import annotations

import math
import random as _py_random
from typing import Any, Callable, Dict, List, Optional, Tuple

from sim.effects import (
    apply_buff_to_unit,
    bonus_gold_on_acquire,
    bonus_health_on_acquire,
    buff_can_attack,
    can_activate_belt_tile,
    can_tile_be_selected_on_board,
    calculate_actual_damage_taken,
    calculate_damage_done_by_hero,
    calculate_damage_received_by_hero,
    create_buff,
    create_tile,
    get_adjusted_gold_cost,
    get_attack_detail_damage,
    get_hero_base_attack,
    get_hero_block_amount,
    get_hero_self_damage,
    get_hero_thorns,
    get_monster_attack_healing,
    get_monster_attack_modified_damage,
    get_tile_block_added,
    get_tile_damage_amount,
    get_valid_targets,
    gold_from_discard,
    has_active_confirm_button,
    has_hero_piercing,
    health_from_discard,
    is_hero_quick,
    is_monster_attack_piercing,
    max_deck_size,
    modify_heal_amount,
    remove_buff_from_unit,
    sync_monster_current_attack,
    will_parry_trigger,
)
from sim.models import (
    Attack,
    AttackDetail,
    BattleState,
    Catalog,
    DungeonState,
    GameState,
    Hero,
    PerkInstance,
    SubDungeonDef,
    Tile,
)
from sim.rng import DotNetRandom, Gashapon, list_shuffle


class KrumitSimulator:
    """Fast, cloneable, deterministic headless simulator matching KrumitBridge."""

    def __init__(self, catalog: Optional[Catalog] = None, hero_level: int = 5, prestige_level: int = 0) -> None:
        self.catalog: Catalog = catalog if catalog is not None else Catalog.load()
        self.hero_level: int = hero_level
        self.prestige_level: int = max(0, min(9, int(prestige_level)))
        self.meta: Optional[GameState] = None
        self.dungeon: Optional[DungeonState] = None
        self.phase: str = "MainMenu"
        self.modal_stack: List[str] = []
        self._guid_counter: int = 0
        self._in_attack_execution: bool = False
        self._pending_replace_board_slot: Optional[int] = None
        self._pending_replace_tile: Optional[Tile] = None
        self._pending_shop_buy_index: Optional[int] = None
        self._pending_draft_source_slot: Optional[int] = None
        self._after_treasure_open_reward_hub: bool = False
        self._treasure_remaining: int = 0
        self._perk_remaining: int = 0
        self._active_put_back_tiles: set[int] = set()

    def _next_guid(self) -> str:
        self._guid_counter += 1
        return f"t_{self._guid_counter}"

    def _make_tile(self, tile_id: str) -> Tile:
        return create_tile(tile_id, self.catalog, self._next_guid())

    def clone(self) -> KrumitSimulator:
        sim = KrumitSimulator(self.catalog, self.hero_level, self.prestige_level)
        sim.meta = self.meta.clone() if self.meta is not None else None
        sim.dungeon = self.dungeon.clone() if self.dungeon is not None else None
        sim.phase = self.phase
        sim.modal_stack = self.modal_stack[:]
        sim._guid_counter = self._guid_counter
        sim._in_attack_execution = self._in_attack_execution
        sim._pending_replace_board_slot = self._pending_replace_board_slot
        sim._pending_replace_tile = self._pending_replace_tile.clone() if self._pending_replace_tile is not None else None
        sim._pending_shop_buy_index = self._pending_shop_buy_index
        sim._pending_draft_source_slot = self._pending_draft_source_slot
        sim._after_treasure_open_reward_hub = self._after_treasure_open_reward_hub
        sim._treasure_remaining = self._treasure_remaining
        sim._perk_remaining = self._perk_remaining
        return sim

    def export_snapshot(self) -> Dict[str, Any]:
        """Export a compact pickleable snapshot omitting `self.catalog`."""
        return {
            "hero_level": self.hero_level,
            "prestige_level": self.prestige_level,
            "meta": self.meta.clone() if self.meta is not None else None,
            "dungeon": self.dungeon.clone() if self.dungeon is not None else None,
            "phase": self.phase,
            "modal_stack": self.modal_stack[:],
            "_guid_counter": self._guid_counter,
            "_in_attack_execution": self._in_attack_execution,
            "_pending_replace_board_slot": self._pending_replace_board_slot,
            "_pending_replace_tile": self._pending_replace_tile.clone() if self._pending_replace_tile is not None else None,
            "_pending_shop_buy_index": self._pending_shop_buy_index,
            "_pending_draft_source_slot": self._pending_draft_source_slot,
            "_after_treasure_open_reward_hub": self._after_treasure_open_reward_hub,
            "_treasure_remaining": self._treasure_remaining,
            "_perk_remaining": self._perk_remaining,
        }

    @classmethod
    def from_snapshot(cls, snap: Dict[str, Any], catalog: Catalog) -> KrumitSimulator:
        """Reconstruct an independent simulator from `export_snapshot()` + shared `catalog`."""
        sim = cls(
            catalog=catalog,
            hero_level=int(snap["hero_level"]),
            prestige_level=int(snap["prestige_level"]),
        )
        sim.meta = snap["meta"].clone() if snap["meta"] is not None else None
        sim.dungeon = snap["dungeon"].clone() if snap["dungeon"] is not None else None
        sim.phase = str(snap["phase"])
        sim.modal_stack = list(snap["modal_stack"])
        sim._guid_counter = int(snap["_guid_counter"])
        sim._in_attack_execution = bool(snap["_in_attack_execution"])
        sim._pending_replace_board_slot = snap["_pending_replace_board_slot"]
        prt = snap.get("_pending_replace_tile")
        sim._pending_replace_tile = prt.clone() if prt is not None else None
        sim._pending_shop_buy_index = snap["_pending_shop_buy_index"]
        sim._pending_draft_source_slot = snap["_pending_draft_source_slot"]
        sim._after_treasure_open_reward_hub = bool(snap["_after_treasure_open_reward_hub"])
        sim._treasure_remaining = int(snap["_treasure_remaining"])
        sim._perk_remaining = int(snap["_perk_remaining"])
        return sim

    # =========================================================================
    # Run & Dungeon Setup
    # =========================================================================

    def reset(
        self,
        seed: Optional[int] = None,
        hero: str = "warrior",
        hero_level: Optional[int] = None,
        prestige_level: Optional[int] = None,
    ) -> Dict[str, Any]:
        if seed is None:
            seed = _py_random.randint(0, 2147483646)
        if hero_level is not None:
            self.hero_level = int(hero_level)
        if prestige_level is not None:
            self.prestige_level = max(0, min(9, int(prestige_level)))
        hero_class = hero.lower()
        if hero_class not in self.catalog.heroes_by_class:
            raise ValueError(f"Invalid hero class: {hero}")
        hdata = self.catalog.heroes_by_class[hero_class]

        self._guid_counter = 0
        self._in_attack_execution = False
        self._pending_replace_board_slot = None
        self._pending_shop_buy_index = None
        self._pending_draft_source_slot = None
        self._treasure_remaining = 0
        self._perk_remaining = 0
        self.modal_stack = []

        meta = GameState(seed=seed, hero_class=hero_class, hero_name=hdata["name"])
        meta.rng = DotNetRandom(seed)
        meta.prestige_level = self.prestige_level
        meta.hero = Hero(hero_class, hdata["name"], base_hp=hdata["baseHp"], base_attack=hdata["baseAttack"])

        # Nukropolis.GenerateNukropolis(rng)
        for tier in range(9):
            cands = [
                SubDungeonDef(
                    dungeon_id=d["id"],
                    name=d["name"],
                    description=d.get("description", ""),
                    tier=d["tier"],
                    monsters=list(d["monsters"].items()),
                    special_effects=(
                        [d["id"]]
                        if d["id"]
                        in (
                            "Waggu",
                            "BramblesArena",
                            "SanguineGrotto",
                            "GhostKingsCrypt",
                            "GlowtechRetreat",
                            "ToxicVault",
                            "SectorZero",
                        )
                        else []
                    ),
                )
                for d in self.catalog.dungeons_by_tier[tier]
            ]
            list_shuffle(cands, meta.rng)
            meta.journey.append(cands[0])
        for i in range(8):
            meta.journey[i].rewards = ["LocationTreasure", "Academy"]

        # CreateHeroTask: starting deck + perks
        for cid, qty in hdata["startingDeck"].items():
            for _ in range(qty):
                meta.hero_deck.append(self._make_tile(cid))
        for pid in hdata["startingPerks"]:
            pdata = self.catalog.perks_by_id[pid]
            meta.hero.perks.append(PerkInstance(pid, pdata["name"], pdata.get("description", "")))
        meta.available_perks = self.catalog.perk_ids_for_hero(hero_class)

        self.meta = meta
        self._begin_dungeon()
        return self.get_state()

    def load_scenario(self, scenario: Dict[str, Any]) -> Dict[str, Any]:
        """Set up a deterministic scenario matching KrumitBridge POST /test_scenario."""
        seed = int(scenario["seed"]) if scenario.get("seed") is not None else 42
        hero_class = str(scenario.get("hero") or "warrior").lower()
        if hero_class not in self.catalog.heroes_by_class:
            raise ValueError(f"Unknown hero class: {hero_class!r}")
        dungeon_id = str(scenario.get("dungeonId") or "DustyBasement")
        if dungeon_id not in self.catalog.dungeons_by_id:
            raise ValueError(f"Unknown dungeonId: {dungeon_id!r}")

        hero_max_hp = max(1, int(scenario["heroMaxHp"])) if scenario.get("heroMaxHp") is not None else 10
        hero_hp_raw = int(scenario["heroHp"]) if scenario.get("heroHp") is not None else hero_max_hp
        hero_hp = max(1, min(hero_max_hp, hero_hp_raw))
        hero_base_atk = max(0, int(scenario["heroBaseAttack"])) if scenario.get("heroBaseAttack") is not None else 2
        gold = max(0, int(scenario["gold"])) if scenario.get("gold") is not None else 10
        trigger_dungeon_start = bool(scenario.get("triggerDungeonStart", False))

        perks_raw = scenario.get("perks")
        if perks_raw is None:
            perk_ids = ["Sturdy"]
        else:
            perk_ids = [str(p) for p in perks_raw if p]

        board_raw = scenario.get("board")
        board_ids: List[Optional[str]] = [None] * 9
        if board_raw is not None:
            for i in range(min(9, len(board_raw))):
                board_ids[i] = str(board_raw[i]) if board_raw[i] is not None else None

        belt_raw = scenario.get("belt")
        belt_ids: List[Optional[str]] = [None] * 4
        if belt_raw is not None:
            for i in range(min(4, len(belt_raw))):
                belt_ids[i] = str(belt_raw[i]) if belt_raw[i] is not None else None

        deck_raw = scenario.get("deck")
        deck_ids = [str(d) for d in deck_raw if d] if deck_raw is not None else []

        hdata = self.catalog.heroes_by_class[hero_class]
        ddata = self.catalog.dungeons_by_id[dungeon_id]

        self._guid_counter = 0
        self.modal_stack = []

        meta = GameState(seed=seed, hero_class=hero_class, hero_name=hdata["name"])
        meta.rng = DotNetRandom(seed)
        meta.prestige_level = 0
        meta.journey = [
            SubDungeonDef(
                dungeon_id=ddata["id"],
                name=ddata["name"],
                description=ddata.get("description", ""),
                tier=ddata["tier"],
                monsters=list(ddata["monsters"].items()),
                special_effects=(
                    [ddata["id"]]
                    if ddata["id"]
                    in (
                        "Waggu",
                        "BramblesArena",
                        "SanguineGrotto",
                        "GhostKingsCrypt",
                        "GlowtechRetreat",
                        "ToxicVault",
                        "SectorZero",
                    )
                    else []
                ),
            )
        ]

        for cid, qty in hdata["startingDeck"].items():
            for _ in range(qty):
                meta.hero_deck.append(self._make_tile(cid))
        meta.available_perks = self.catalog.perk_ids_for_hero(hero_class)
        for pid in perk_ids:
            pdata = self.catalog.perks_by_id[pid]
            meta.hero.perks.append(PerkInstance(pid, pdata["name"], pdata.get("description", "")))

        meta.hero.hp.update_max(hero_max_hp)
        meta.hero.hp.set(hero_hp)
        meta.hero.attack.update_max(hero_base_atk)
        meta.hero.attack.set(hero_base_atk)

        self.meta = meta

        d_hero = Hero(hero_class, hdata["name"], base_hp=hero_max_hp, base_attack=hero_base_atk)
        d_hero.hp.update_max(hero_max_hp)
        d_hero.hp.set(hero_hp)
        d_hero.attack.update_max(hero_base_atk)
        d_hero.attack.set(hero_base_atk)
        for pid in perk_ids:
            pdata = self.catalog.perks_by_id[pid]
            pinst = PerkInstance(pid, pdata["name"], pdata.get("description", ""))
            pinst.reset_for_dungeon()
            d_hero.perks.append(pinst)

        d = DungeonState(d_hero)
        d.special_effects = list(meta.journey[0].special_effects)
        d.gold = gold
        d.are_initial_tasks_completed = False
        d.dungeon_deck = [self._make_tile(cid) for cid in deck_ids]

        self.dungeon = d
        self.phase = "ActiveDungeonBoard"

        for i, bid in enumerate(belt_ids):
            if not bid:
                continue
            tile = self._make_tile(bid)
            d.belt.tiles[i] = tile

        for i, tid in enumerate(board_ids):
            if not tid:
                continue
            tile = self._make_tile(tid)
            if tile.is_monster and tile.is_boss:
                tile.is_introduced = True
            self._spawn_tile_on_board(tile, i, respect_gravity=False)

        self._sync_pack_bonus()
        self._sync_board_defended_and_specials()

        if trigger_dungeon_start:
            self._run_dungeon_start_effects()
            self._sync_board_defended_and_specials()

        d.are_initial_tasks_completed = True
        return self.get_state()

    def _begin_dungeon(self) -> None:
        assert self.meta is not None
        meta = self.meta
        sub = meta.journey[meta.current_dungeon_index]
        hdata = self.catalog.heroes_by_class[meta.hero_class]

        d_hero = Hero(meta.hero_class, meta.hero_name, base_hp=hdata["baseHp"], base_attack=hdata["baseAttack"])
        d_hero.hp.update_max(meta.hero.hp.max)
        d_hero.hp.set_to_max()
        for p in meta.hero.perks:
            pc = p.clone()
            pc.reset_for_dungeon()
            d_hero.perks.append(pc)

        d = DungeonState(d_hero)
        d.special_effects = list(sub.special_effects)
        self.dungeon = d
        self.phase = "ActiveDungeonBoard"
        self.modal_stack = []

        # SetupDungeonDeckTask -> DungeonDeckBuilder.GenerateDeck
        deck_seed = meta.seed + meta.current_dungeon_index
        meta.rng = DotNetRandom(deck_seed)

        deck: List[Tile] = []
        for mid, qty in sub.monsters:
            for _ in range(qty):
                t = self._make_tile(mid)
                if not t.is_forbidden_to_initial_spawn:
                    deck.append(t)
        for card in meta.hero_deck:
            if not card.is_forbidden_to_initial_spawn:
                deck.append(card.clone(self._next_guid()))

        # deck.Shuffle()
        list_shuffle(deck, meta.rng)

        # EnsureAtLeast4ItemsInStarting9
        monsters = [c for c in deck if c.is_monster]
        items = [c for c in deck if not c.is_monster]
        list_shuffle(monsters, meta.rng)
        list_shuffle(items, meta.rng)
        deck = []
        half = (len(monsters) + len(items)) // 2
        flag = True
        flag2 = False
        while monsters and items:
            min1 = 0 if flag else 1
            min2 = 0 if flag2 else 1
            max2 = 2 if flag2 else 3
            if len(deck) < half:
                min2 = 1
            flag = False
            flag2 = False
            num2 = meta.rng.next_range(min1, 3)
            num3 = meta.rng.next_range(min2, max2)
            if num3 == 2:
                flag2 = True
            for _ in range(num2):
                if not monsters:
                    break
                deck.append(monsters.pop(0))
                flag = True
            for _ in range(num3):
                if not items:
                    break
                deck.append(items.pop(0))
        deck.extend(monsters)
        deck.extend(items)

        # EnsureBossStartsAtLeastHalfwayInDeck
        boss = next((c for c in deck if c.is_monster and c.is_boss), None)
        if boss is not None:
            deck.remove(boss)
            min_v = len(deck) // 2
            idx = meta.rng.next_range(min_v, len(deck) - 1)
            deck.insert(idx, boss)

        # InsertCardsForbiddenInInitialNine
        forbidden = [c.clone(self._next_guid()) for c in meta.hero_deck if c.is_forbidden_to_initial_spawn]
        for c in forbidden:
            idx = meta.rng.next_range(9, len(deck))
            deck.insert(idx, c)

        # BossesInStartingNineDontDoIntro
        for i in range(min(9, len(deck))):
            if deck[i].is_monster and deck[i].is_boss:
                deck[i].is_introduced = True

        d.dungeon_deck = deck

        # PopulateBoardTask: SpawnNextTileTask(-1) drops i=0..8 into cols 0,1,2,0,1,2,0,1,2
        for pos in range(9):
            if not d.dungeon_deck:
                break
            nxt = d.dungeon_deck.pop(0)
            self._spawn_tile_on_board(nxt, pos % 3, respect_gravity=True)

        # ProcessorPipeline.OnDungeonStart() & Effect.NotifyOnDungeonStarted()
        self._run_dungeon_start_effects()
        d.are_initial_tasks_completed = True
        self._sync_board_defended_and_specials()

    def _run_dungeon_start_effects(self) -> None:
        assert self.meta is not None and self.dungeon is not None
        d = self.dungeon
        meta = self.meta

        # ProcessorPipeline.OnDungeonStart(): Acolyte, Rich, Scrappy, Stout
        for perk in d.hero.perks:
            if perk.id == "Acolyte":
                ids = self.catalog.card_pools.random_cards_for_hero(
                    meta.hero_class,
                    2,
                    hero_level=self.hero_level,
                    filter_fn=lambda t: t.is_ability,
                    rng=meta.rng,
                    tile_factory=self._make_tile,
                )
                for tid in ids:
                    d.dungeon_deck.append(self._make_tile(tid))
                    self._shuffle_deck(keep_first_card=True)
            elif perk.id == "Rich":
                self._add_gold(2)
            elif perk.id == "Scrappy":
                d.hero.hp.update_bonus_max(-4)
                d.hero.hp.set_to_max()
            elif perk.id == "Stout":
                d.hero.hp.update_bonus_max(6)
                d.hero.hp.set_to_max()

        # Effect.NotifyOnDungeonStarted() step 1: Hero.Perks
        for perk in d.hero.perks:
            if perk.id == "Devoted":
                for _ in range(3):
                    bid = self.catalog.blessing_ids[meta.rng.next_max(len(self.catalog.blessing_ids))]
                    d.dungeon_deck.append(self._make_tile(bid))
                    self._shuffle_deck(keep_first_card=True)
            elif perk.id == "StreetRat":
                perk.street_rat_acquired = False
                for _ in range(3):
                    d.dungeon_deck.append(self._make_tile("RoyalGuard"))
                    self._shuffle_deck(keep_first_card=True)
            elif perk.id == "Miner":
                d.hero.hp.update_bonus_max(2)
                d.hero.hp.set_to_max()
            elif perk.id == "Privileged":
                self._add_gold(8)
            elif perk.id == "Champion":
                for _ in range(3):
                    d.dungeon_deck.append(self._make_tile("Flex"))
                    self._shuffle_deck(keep_first_card=True)
            elif perk.id == "Alchemist":
                ids = self.catalog.card_pools.random_cards_for_hero(
                    meta.hero_class,
                    3,
                    hero_level=self.hero_level,
                    filter_fn=lambda t: t.is_item and t.item_type == "Potion",
                    rng=meta.rng,
                    tile_factory=self._make_tile,
                )
                for tid in ids:
                    d.dungeon_deck.append(self._make_tile(tid))
                    self._shuffle_deck(keep_first_card=True)
            elif perk.id == "Adventurer":
                for cid in ("ShortSword", "ChainMail", "Matches"):
                    t = self._make_tile(cid)
                    t.is_spawned = True
                    slot = d.belt.find_first_empty_slot()
                    if slot != -1:
                        d.belt.tiles[slot] = t

        # Effect.NotifyOnDungeonStarted() step 2-3: Board & Deck Monsters (Uberlich)
        has_uberlich = any(t.id == "Uberlich" for t in d.dungeon_deck) or any(
            t is not None and t.id == "Uberlich" for t in d.board.tiles
        )
        if has_uberlich:
            for _ in range(6):
                d.dungeon_deck.append(self._make_tile("Megaton"))
            self._shuffle_deck(keep_first_card=True)

        # Effect.NotifyOnDungeonStarted() step 4: Dungeon.GlobalEffects (Prestige P1..P8 in exact order)
        p_lvl = meta.prestige_level
        if p_lvl >= 1 and meta.hero_class != "necromancer":
            d.hero.hp.update_bonus_max(-2)
            d.hero.hp.set_to_max()
        if p_lvl >= 3 and meta.hero_class != "priest" and meta.current_dungeon_index == 1:
            for _ in range(2):
                cid = self.catalog.curse_ids[meta.rng.next_max(len(self.catalog.curse_ids))]
                meta.hero_deck.append(self._make_tile(cid))
                d.dungeon_deck.append(self._make_tile(cid))
                self._shuffle_deck(keep_first_card=True)
        if p_lvl >= 4:
            for m in d.board.all_monsters():
                m.hp.update_bonus_max(1)
                m.hp.set_to_max()
            for m in d.dungeon_deck:
                if m.is_monster:
                    m.hp.update_bonus_max(1)
                    m.hp.set_to_max()
        if p_lvl >= 6:
            d.hero.hp.set(int(d.hero.hp.max / 2))
        if p_lvl >= 7 and meta.current_dungeon_index == 2:
            for _ in range(2):
                cid = self.catalog.curse_ids[meta.rng.next_max(len(self.catalog.curse_ids))]
                meta.hero_deck.append(self._make_tile(cid))
                d.dungeon_deck.append(self._make_tile(cid))
                self._shuffle_deck(keep_first_card=True)
        if p_lvl >= 8:
            for m in d.dungeon_deck:
                if m.is_monster and m.is_boss:
                    m.hp.update_bonus_max(int(m.hp.max * 0.2))
                    m.hp.set_to_max()

        # Effect.NotifyOnDungeonStarted() step 5: CurrentDungeon.SpecialEffects (Waggu, SanguineGrotto, Itchitaw)
        for se in d.special_effects:
            if se == "Waggu":
                for _ in range(3):
                    d.dungeon_deck.append(self._make_tile("Tranquilizer"))
                self._shuffle_deck(keep_first_card=True)
            elif se == "SanguineGrotto":
                for _ in range(4):
                    card = self._make_tile("ToxicBlood")
                    self._insert_randomly_in_deck(card)
            elif se == "Itchitaw":
                ins_idx = min(9, len(d.dungeon_deck))
                d.dungeon_deck.insert(ins_idx, self._make_tile("PerfectStorm"))

    def _shuffle_deck(self, keep_first_card: bool = False) -> None:
        assert self.meta is not None and self.dungeon is not None
        deck = self.dungeon.dungeon_deck
        if keep_first_card and len(deck) > 0:
            first = deck.pop(0)
            list_shuffle(deck, self.meta.rng)
            deck.insert(0, first)
        else:
            list_shuffle(deck, self.meta.rng)

    def _insert_randomly_in_deck(self, card: Tile) -> None:
        assert self.meta is not None and self.dungeon is not None
        deck = self.dungeon.dungeon_deck
        idx = 0
        if len(deck) > 0:
            idx = self.meta.rng.next_range(1, len(deck))
        deck.insert(idx, card)

    # =========================================================================
    # Board, Spawning, Gravity, Gold, Damage, Healing
    # =========================================================================

    def _add_gold(self, amount: int) -> None:
        assert self.dungeon is not None and self.meta is not None
        self.dungeon.gold = max(0, self.dungeon.gold + amount)
        if amount > 0:
            self.meta.gold_earned += amount

    def _spawn_tile_on_board(self, tile: Tile, col_or_pos: int, respect_gravity: bool = True) -> int:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        pos = d.board.position_after_gravity(col_or_pos) if respect_gravity else col_or_pos
        d.board.tiles[pos] = tile
        if tile.is_monster:
            sync_monster_current_attack(self, tile)

        # OnTileSpawned hooks
        if "Waggu" in d.special_effects and tile.id in ("Gobloid", "GobloidKnucklehead", "GobloidKing"):
            apply_buff_to_unit(self, tile, create_buff("WagguBuff"))

        # Board curses: CurseOfRadiation poisons hero when another tile spawns
        for bt in d.board.non_null_tiles():
            if bt is not tile and bt.id == "CurseOfRadiation":
                apply_buff_to_unit(self, d.hero, create_buff("Poison", 0))

        # Hero perks OnTileSpawned: Radioactive poisons monsters on spawn
        for perk in d.hero.perks:
            if perk.id == "Radioactive" and tile.is_monster:
                apply_buff_to_unit(self, tile, create_buff("Poison", 0))

        # Hero buffs OnTileAddedToBoard: Regenerate heals +2 if not full HP
        if "Regenerate" in d.hero.buffs and not d.hero.hp.is_max:
            self._heal_hero(2)

        # NotifyAddedToBoard + OnAddedToDungeon
        self._on_tile_added_to_dungeon(tile)
        self._trap_check_after_movement(exclude_tile=tile, spawned_only=True)
        self._sync_pack_bonus()
        self._sync_board_defended_and_specials()
        return pos

    def _on_tile_added_to_dungeon(self, tile: Tile) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        if "MysticEyepatch" in tile.effect_ids:
            for col_t in d.board.tiles_in_column(tile):
                if col_t.is_ability:
                    col_t.cost_reduction += 2
        # SpawnTilesToRecharge belt listeners (GustOfWind, IceArmor)
        for bt in d.belt.non_null_tiles():
            if bt.recharge_mode == "tiles" and bt.recharge_max > 0 and not bt.can_use:
                bt.recharge_progress += 1
                if bt.recharge_progress >= bt.recharge_max:
                    bt.can_use = True
                    bt.recharge_progress = 0
        if tile.is_monster:
            if "ClericSpecial" in tile.special_ids:
                cands = [t for t in d.board.tiles_in_column(tile) if t is not tile and t.is_monster]
                if cands:
                    target = cands[self.meta.rng.next_max(len(cands))]
                    target.armor += 3
            if "TownGuard" in tile.effect_ids:
                for slot in list(d.belt.selected_slots):
                    bt = d.belt.tiles[slot]
                    if bt is not None and bt.is_melee_weapon:
                        d.belt.select_slot(slot, False)
            if "ToxicVault" in d.special_effects and d.are_initial_tasks_completed:
                apply_buff_to_unit(self, d.hero, create_buff("Poison", 0))

        # Bottom-row checks on spawn (Boast, GatheringStorm)
        if tile in d.board.bottom_row():
            self._check_bottom_row_tile(tile)

    def _sync_pack_bonus(self) -> None:
        if self.dungeon is None:
            return
        # Note PackBonus.cs bug/quirk: OnTileSpawned checks tile.Id.Equals(Id) where Id is Effect.Id (empty string!)
        # Wait: in PackBonus.cs: `if (tile.Id.Equals(Id) && Tile != tile)` -> Effect.Id is "" so PackBonus NEVER sets true!
        # That matches the spec's note: "Nukadog PackBonus=0 quirk"!
        return

    def _sync_board_defended_and_specials(self) -> None:
        if self.dungeon is None:
            return
        d = self.dungeon
        for t in d.board.tiles:
            if t is not None and t.is_monster:
                row = d.board.tiles_in_row(t)
                has_defender = any(rt.is_monster and rt.is_defender for rt in row)
                t.defended = has_defender and not t.is_defender

    def _settle_gravity(self) -> List[Tile]:
        assert self.dungeon is not None
        d = self.dungeon
        self._trap_snapshot_pre_gravity()
        moved: List[Tile] = []
        for pass_num in range(2):
            for idx in range(5, -1, -1):
                if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
                    return moved
                t = d.board.tiles[idx]
                if t is not None and d.board.tiles[idx + 3] is None:
                    d.board.tiles[idx + 3] = t
                    d.board.tiles[idx] = None
                    moved.append(t)
                    if t.is_monster:
                        self._on_monster_moved(t)
                        if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
                            return moved
        # OnPostGravity
        self._trap_check_after_movement()
        self._sync_board_defended_and_specials()
        for t in moved:
            if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
                return moved
            self._check_bottom_row_tile(t)
        return moved

    def _on_monster_moved(self, monster: Tile) -> None:
        if "Burn" in monster.buffs:
            b = monster.buffs["Burn"]
            dmg = b.level + 1
            self._deal_damage_to_monster(monster, None, dmg, is_piercing=True, damage_type="Fire")
            b.level -= 1
            if b.level < 0:
                remove_buff_from_unit(self, monster, "Burn")

    def _check_bottom_row_tile(self, tile: Tile) -> None:
        d = self.dungeon
        if d is None or tile not in d.board.bottom_row():
            return
        if id(tile) in self._active_put_back_tiles:
            return
        if "Harpy" in tile.effect_ids and not tile.bottom_row_triggered:
            tile.bottom_row_triggered = True
            if len(d.dungeon_deck) > 0:
                self._deal_damage_to_hero(None, 2, is_piercing=True, damage_type="Physical")
        elif "Boast" in tile.effect_ids and not tile.bottom_row_triggered:
            tile.bottom_row_triggered = True
            tile.boast_amount += 2
            if len(d.dungeon_deck) > 0:
                self._put_board_tile_back_into_deck(tile)
        elif "GatheringStorm" in tile.effect_ids and not tile.storm_processed_bottom:
            tile.storm_processed_bottom = True
            total_rem = len(d.dungeon_deck) + len(d.board.non_null_tiles()) + len(d.queued_tiles_to_add)
            if total_rem > 9:
                self._put_board_tile_back_into_deck(tile)
            else:
                idx = d.board.index_of(tile)
                if idx != -1:
                    self._remove_tile_from_board_and_spawn(idx)
        elif "Megaton" in tile.effect_ids and not tile.megaton_triggered:
            tile.megaton_triggered = True
            self._deal_damage_to_hero(None, 5, is_piercing=True, damage_type="Fire")
            idx = d.board.index_of(tile)
            if idx != -1 and d.hero.hp.current > 0:
                self._remove_tile_from_board_and_spawn(idx)

    def _put_board_tile_back_into_deck(self, tile: Tile) -> None:
        d = self.dungeon
        if d is None:
            return
        tid_key = id(tile)
        if tid_key in self._active_put_back_tiles:
            return
        idx = d.board.index_of(tile)
        if idx == -1:
            return
        self._active_put_back_tiles.add(tid_key)
        try:
            d.board.tiles[idx] = None
            tile.bottom_row_triggered = False
            tile.storm_processed_bottom = False
            self._settle_gravity()
            d.dungeon_deck.append(tile)
            self._shuffle_deck(keep_first_card=True)
            self._spawn_next_in_col(idx % 3)
        finally:
            self._active_put_back_tiles.discard(tid_key)

    def _trap_snapshot_pre_gravity(self) -> None:
        d = self.dungeon
        if d is None:
            return
        for bt in d.board.non_null_tiles():
            if bt.is_trap:
                bt.trap_pre_gravity_guids = [
                    m.guid for m in d.board.tiles_in_row(bt) if m is not bt and m.is_monster
                ]

    def _trap_check_after_movement(
        self, exclude_tile: Optional[Tile] = None, spawned_only: bool = False
    ) -> None:
        d = self.dungeon
        if d is None:
            return
        for bt in list(d.board.non_null_tiles()):
            if not bt.is_trap or not bt.is_armed or bt is exclude_tile:
                continue
            if bt.trap_pre_gravity_guids is None:
                if spawned_only:
                    continue
                bt.trap_pre_gravity_guids = []
            row_monsters = [m for m in d.board.tiles_in_row(bt) if m is not bt and m.is_monster]
            if any(m.guid not in bt.trap_pre_gravity_guids for m in row_monsters):
                bt.is_armed = False
                bt.is_acquireable = True
                bt.hide_gold_cost = False
                bt.durability.set(0)
                if "FrostTrap" in bt.effect_ids:
                    for m in row_monsters:
                        apply_buff_to_unit(self, m, create_buff("Frozen", 0))
            bt.is_armed = bt.durability.current > 0
            bt.is_acquireable = not bt.is_armed
            bt.hide_gold_cost = bt.is_armed

    def _apply_direct_damage(
        self,
        target: Tile,
        base_dmg: int,
        is_piercing: bool = True,
        damage_type: str = "Physical",
        bypass_modify: bool = False,
    ) -> None:
        """Exact port of DirectDamage.Apply vs raw DealDamageTask.Execute."""
        if not target.is_monster:
            return
        dmg = base_dmg
        had_marked = False
        if not bypass_modify and "Marked" in target.buffs:
            dmg += 1
            had_marked = True
        self._deal_damage_to_monster(
            target, None, dmg, is_piercing=is_piercing, damage_type=damage_type, process_death=True
        )
        if had_marked and target.hp.current > 0 and "Marked" in target.buffs:
            remove_buff_from_unit(self, target, "Marked")

    def _push_up_tile(self, tile: Tile) -> bool:
        """Exact port of PushUp.Apply(tile)."""
        d = self.dungeon
        if d is None:
            return False
        if tile.is_monster and tile.hp.current <= 0:
            return False
        if tile in d.queued_tiles_to_add:
            return False
        pos = d.board.index_of(tile)
        if pos == -1:
            return False
        y = pos // 3
        if y == 0:
            self._put_board_tile_back_into_deck(tile)
            return True
        self._trap_snapshot_pre_gravity()
        above_pos = pos - 3
        tile2 = d.board.tiles[above_pos]
        d.board.tiles[pos] = tile2
        d.board.tiles[above_pos] = tile
        self._trap_check_after_movement()
        self._settle_gravity()
        return True

    def _teleport_board(self) -> None:
        """Exact port of Teleport.StartApply() — flees without attack, appends 0..8 to deck (NO shuffle!), redraws."""
        assert self.dungeon is not None
        d = self.dungeon
        if d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            d.battle.is_fleeing = True
            for perk in d.hero.perks:
                if perk.id == "ScaredyCat":
                    apply_buff_to_unit(self, d.hero, create_buff("ScaredyCat"))
            for t in list(d.belt.active_tiles()):
                if t.is_ability and get_tile_block_added(t, self) > 0:
                    self._exhaust_tile(t)
            self._end_battle(m)
            d.board.selected_slot = None
        for i in range(9):
            bt = d.board.tiles[i]
            if bt is not None:
                bt.bottom_row_triggered = False
                bt.storm_processed_bottom = False
                d.dungeon_deck.append(bt)
                d.board.tiles[i] = None
        for i in range(9):
            if not d.dungeon_deck or self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
                break
            nxt = d.dungeon_deck.pop(0)
            self._spawn_tile_on_board(nxt, i % 3, respect_gravity=True)
        if self.dungeon is not None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            self._sync_board_defended_and_specials()
            self.phase = "ActiveDungeonBoard"

    def _spawn_next_in_col(self, col_or_idx: int) -> None:
        d = self.dungeon
        if d is None or not d.dungeon_deck:
            return
        if self._is_dungeon_completed():
            return
        col = col_or_idx % 3
        if col not in d.board.empty_indices():
            return
        nxt = d.dungeon_deck.pop(0)
        self._spawn_tile_on_board(nxt, col, respect_gravity=True)

    def _remove_tile_from_board_and_spawn(
        self, pos: int, spawn_next: bool = True, check_complete: bool = True
    ) -> None:
        d = self.dungeon
        if d is None or pos < 0 or pos >= 9:
            return
        t = d.board.tiles[pos]
        if t is None:
            return
        if d.board.selected_slot == pos:
            d.board.selected_slot = None
        d.board.tiles[pos] = None
        self._sync_board_defended_and_specials()
        if check_complete and self._check_dungeon_complete():
            return
        if spawn_next:
            self._settle_gravity()
            if self.dungeon is None or self.phase in (
                "RunOverVictory",
                "RunOverDefeat",
                "DungeonCompleteBanner",
            ):
                return
            self._spawn_next_in_col(pos % 3)

    def _heal_hero(self, amount: int) -> int:
        d = self.dungeon
        if d is None or d.hero.hp.current <= 0:
            return 0
        amt = modify_heal_amount(True, d.hero, amount, self)
        amt = max(0, amt)
        d.hero.hp.update(amt)
        if amt > 0:
            for bid in list(d.hero.buffs.keys()):
                if bid == "Poison":
                    remove_buff_from_unit(self, d.hero, "Poison")
                elif bid == "Wounded":
                    remove_buff_from_unit(self, d.hero, "Wounded")
                elif bid == "Regenerate" and d.hero.hp.is_max:
                    remove_buff_from_unit(self, d.hero, "Regenerate")
        return amt

    def _heal_monster(self, monster: Tile, amount: int) -> int:
        if monster.hp.current <= 0:
            return 0
        amt = max(0, amount)
        monster.hp.update(amt)
        if amt > 0:
            if "Poison" in monster.buffs:
                remove_buff_from_unit(self, monster, "Poison")
        return amt

    def _deal_damage_to_hero(
        self,
        attacker_monster: Optional[Tile],
        damage_amount: int,
        is_piercing: bool = False,
        damage_type: str = "Physical",
    ) -> int:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        actual, post_block = calculate_actual_damage_taken(
            True, d.hero, False, attacker_monster, damage_amount, is_piercing, damage_type, self
        )
        blocked = max(0, damage_amount - actual) if attacker_monster is not None else 0
        if blocked > 0:
            self.meta.damage_blocked += blocked

        d.hero.hp.update(-actual)
        if actual > 0:
            d.health_lost += actual

        # Fatal damage -> Salamander perk
        if d.hero.hp.current == 0:
            for perk in d.hero.perks:
                if perk.id == "Salamander" and not perk.salamander_used:
                    perk.salamander_used = True
                    d.hero.hp.set(1)
                    apply_buff_to_unit(self, d.hero, create_buff("Regenerate", 0))
                    break
            # Check Deathwish buff
            if d.hero.hp.current == 0 and "Deathwish" in d.hero.buffs:
                d.hero.hp.update(1)
                remove_buff_from_unit(self, d.hero, "Deathwish")

        # AfterTakeDamage buffs on hero
        if "Berserk" in d.hero.buffs:
            d.hero.buffs["Berserk"].level += 1

        # RageAbility recharge on damage taken
        if actual > 0:
            for t in d.belt.non_null_tiles():
                if "RageAbility" in t.effect_ids:
                    t.recharge_progress += 1
                    if t.recharge_progress >= 2 and not t.can_use:
                        t.can_use = True
                        t.recharge_progress = 0

        # Intimidate sync on damage taken
        if d.battle is not None:
            for slot in list(d.belt.selected_slots):
                t = d.belt.tiles[slot]
                if t is not None and "Intimidate" in t.effect_ids:
                    m = d.board.tiles[d.battle.monster_slot]
                    if m is not None and d.hero.hp.current <= m.hp.current:
                        d.belt.select_slot(slot, False)

        # Ghostly check
        if d.hero.hp.current > 0 and d.hero.has_perk("Ghostly") and d.hero.hp.current <= 2 and "StealthBuff" not in d.hero.buffs:
            apply_buff_to_unit(self, d.hero, create_buff("StealthBuff"))

        # Parry trigger check
        if get_hero_block_amount(self) >= damage_amount and actual == 0:
            if will_parry_trigger(self):
                self._on_parry()

        if d.hero.hp.current <= 0:
            self._on_hero_death()

        return actual

    def _on_parry(self) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        if d.battle is None:
            return
        m = d.board.tiles[d.battle.monster_slot]
        if m is None:
            return
        # OnAttackBlocked / OnParry hooks
        for t in d.belt.active_tiles():
            if "MinersHat" in t.effect_ids:
                self._add_gold(1)
            if "WidowsGrasp" in t.effect_ids:
                slot = d.belt.find_first_empty_slot()
                if slot != -1:
                    d.belt.tiles[slot] = self._make_tile("SpiderBite")
        for t in d.belt.non_null_tiles():
            if "DeathblowKatana" in t.effect_ids:
                t.use_counter = 2
        if d.hero.has_perk("Fencer"):
            self._heal_hero(2)
        apply_buff_to_unit(self, m, create_buff("Stunned", 1))

    def _deal_damage_to_monster(
        self,
        monster: Tile,
        attacker_is_hero: Optional[bool],
        damage_amount: int,
        is_piercing: bool = False,
        damage_type: str = "Physical",
        process_death: bool = True,
    ) -> int:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        attacker = d.hero if attacker_is_hero else None
        actual, post_block = calculate_actual_damage_taken(
            False, monster, bool(attacker_is_hero), attacker, damage_amount, is_piercing, damage_type, self
        )
        # Monster.TakeDamage(post_block, piercing)
        piercing_final = is_piercing or (bool(attacker_is_hero) and has_hero_piercing(self))
        dmg_after_armor = post_block
        if not piercing_final:
            dmg_after_armor = max(0, dmg_after_armor - monster.armor)
            monster.armor = max(0, monster.armor - post_block)
        was_max_hp = monster.hp.is_max
        prev_hp = monster.hp.current
        monster.hp.update(-dmg_after_armor)
        if attacker_is_hero:
            self.meta.damage_dealt += dmg_after_armor
            if was_max_hp and monster.hp.current == 0:
                self.meta.one_hit_kos += 1

        # Dragon flyaway threshold check
        if "Dragon" in monster.effect_ids and not monster.fly_away_triggered:
            old_hp = prev_hp
            new_hp = monster.hp.current
            thresh = -1
            for tv in (60, 40, 20):
                if old_hp > tv:
                    thresh = tv
                    break
            if new_hp <= thresh < old_hp:
                if d.battle is not None:
                    apply_buff_to_unit(self, monster, create_buff("Stunned", 1))
                apply_buff_to_unit(self, monster, create_buff("Burn", 2))
                if new_hp > 0:
                    monster.fly_away_triggered = True
                    if d.battle is not None and d.board.tiles[d.battle.monster_slot] is monster:
                        d.battle.has_hero_attacked_at_least_once = False
                        d.battle.should_continue_battle = False
                        d.battle = None
                        self.phase = "ActiveDungeonBoard"
                    self._put_board_tile_back_into_deck(monster)
                    monster.fly_away_triggered = False

        if process_death and monster.hp.current <= 0:
            self._handle_monster_death(monster)

        return dmg_after_armor

    def _handle_monster_death(self, monster: Tile) -> None:
        if self.dungeon is None or self.meta is None:
            return
        d = self.dungeon
        if monster.is_finished:
            return
        monster.is_finished = True
        pos = d.board.index_of(monster)

        # Corrupted trigger
        if "Corrupted" in monster.buffs:
            cb = monster.buffs["Corrupted"]
            if not cb.is_triggered:
                cb.is_triggered = True
                self._heal_hero(cb.level + 1)

        # Gold reward
        gold_reward = self.catalog.constants["monsterNumbers"]["COINS_PER_MONSTER"]
        if "BramblesArena" in d.special_effects:
            gold_reward += 1
        gold_reward += monster.extra_gold_on_kill
        self._add_gold(gold_reward)

        self.meta.monsters_defeated += 1

        # Leave battle if this was battle monster
        if d.battle is not None and d.battle.monster_slot == pos:
            self._end_battle(monster)
            if self.phase == "ActiveBattle":
                self.phase = "ActiveDungeonBoard"
        if d.board.selected_slot == pos:
            d.board.selected_slot = None

        # OnMonsterDeath listeners BEFORE removing or replacing
        # GreatAxe cost reduction on board
        for bt in d.board.non_null_tiles():
            if "GreatAxe" in bt.effect_ids:
                bt.great_axe_cost_reduction += 2
        # DefeatEnemiesToRecharge (Taunt)
        for bt in d.belt.non_null_tiles():
            if "Taunt" in bt.effect_ids and not bt.can_use:
                bt.recharge_progress += 1
                if bt.recharge_progress >= bt.recharge_max:
                    bt.can_use = True
                    bt.recharge_progress = 0
        # Monster death specials: Elmer (Treant), SkeletonKing (Skeleton/AncientSkeleton), GobloidKnucklehead, Rascal, TrashGolem
        for bt in d.board.non_null_tiles():
            if bt is not monster and not bt.is_finished:
                if "Elmer" in bt.special_ids and monster.id == "Treant":
                    self._deal_damage_to_monster(bt, None, 5, is_piercing=True, damage_type="Fire")
                    if self.dungeon is None or self.phase in (
                        "RunOverVictory",
                        "RunOverDefeat",
                        "DungeonCompleteBanner",
                    ):
                        return
                if "SkeletonKing" in bt.special_ids and monster.id in ("Skeleton", "AncientSkeleton"):
                    bt.armor += 1
        for dt in d.dungeon_deck:
            if dt.is_monster and "SkeletonKing" in dt.special_ids and monster.id in ("Skeleton", "AncientSkeleton"):
                dt.armor += 1

        # Adjacent Blessing/Curse triggers on TriggerDefeatEnemy
        if pos != -1:
            should_spawn = not self._is_dungeon_completed(excluding=monster)
            for adj in d.board.adjacent_tiles(pos):
                if adj is None:
                    continue
                if adj.id == "BlessingOfHealth":
                    self._heal_hero(4)
                    adj_pos = d.board.index_of(adj)
                    if adj_pos != -1:
                        self._remove_tile_from_board_and_spawn(
                            adj_pos, spawn_next=should_spawn, check_complete=False
                        )
                elif adj.id == "BlessingOfPlenty":
                    self._add_gold(1)
                    adj_pos = d.board.index_of(adj)
                    if adj_pos != -1:
                        self._remove_tile_from_board_and_spawn(
                            adj_pos, spawn_next=should_spawn, check_complete=False
                        )
                elif adj.id in ("BlessingOfMight", "CurseOfWeakness"):
                    adj_pos = d.board.index_of(adj)
                    if adj_pos != -1:
                        self._remove_tile_from_board_and_spawn(
                            adj_pos, spawn_next=should_spawn, check_complete=False
                        )

        # Perks on monster death: Vampire, Survivor, Savage
        for perk in d.hero.perks:
            if perk.id == "Vampire":
                self._heal_hero(2)
            elif perk.id == "Survivor":
                if d.hero.hp.current * 2 < d.hero.hp.max:
                    self._heal_hero(2)
            elif perk.id == "Savage" and d.hero.hp.current > 0:
                slot = d.belt.find_first_empty_slot()
                if slot != -1 and not self._is_dungeon_completed(excluding=monster):
                    ft = self._make_tile("Frenzy")
                    ft.is_spawned = True
                    d.belt.tiles[slot] = ft

        if self.dungeon is None or self.phase in (
            "RunOverVictory",
            "RunOverDefeat",
            "DungeonCompleteBanner",
        ):
            return

        # Check dungeon complete BEFORE spawning replacement / new tile
        if pos != -1:
            if monster.is_corrupted_death_replace and not self._is_dungeon_completed(excluding=monster):
                cid = self.catalog.curse_ids[self.meta.rng.next_max(len(self.catalog.curse_ids))]
                curse = self._make_tile(cid)
                d.board.tiles[pos] = curse
                self._sync_board_defended_and_specials()
            else:
                d.board.tiles[pos] = None
                self._sync_board_defended_and_specials()

        if self._check_dungeon_complete():
            return

        # GobloidKnucklehead puts Stupidity in belt if room
        if "GobloidKnucklehead" in monster.special_ids:
            slot = d.belt.find_first_empty_slot()
            if slot != -1:
                st = self._make_tile("Stupidity")
                st.is_spawned = True
                d.belt.tiles[slot] = st
        if "Rascal" in monster.special_ids:
            d.dungeon_deck.append(self._make_tile("PirateLockbox"))
            self._shuffle_deck(keep_first_card=True)
        if "TrashGolem" in monster.special_ids:
            for _ in range(2):
                ids = self.catalog.card_pools.random_cards_for_hero(
                    self.meta.hero_class, 1, hero_level=self.hero_level, rng=self.meta.rng, tile_factory=self._make_tile
                )
                if ids:
                    d.dungeon_deck.append(self._make_tile(ids[0]))
                    self._shuffle_deck(keep_first_card=True)

        if pos != -1 and d.board.tiles[pos] is None:
            self._settle_gravity()
            if self.dungeon is None or self.phase in (
                "RunOverVictory",
                "RunOverDefeat",
                "DungeonCompleteBanner",
            ):
                return
            self._spawn_next_in_col(pos % 3)

    def _on_hero_death(self) -> None:
        assert self.meta is not None
        self.meta.is_defeat = True
        if self.dungeon is not None:
            self.dungeon.battle = None
        self.phase = "RunOverDefeat"

    def _is_dungeon_completed(self, excluding: Optional[Tile] = None) -> bool:
        if self.dungeon is None:
            return True
        d = self.dungeon
        for t in d.dungeon_deck:
            if t is not excluding and t.is_monster and t.hp.current > 0:
                return False
        for t in d.board.tiles:
            if t is not None and t is not excluding and t.is_monster and t.hp.current > 0:
                return False
        for t in d.queued_tiles_to_add:
            if t is not excluding and t.is_monster and t.hp.current > 0:
                return False
        return True

    def _check_dungeon_complete(self) -> bool:
        if self.meta is None or self.dungeon is None:
            return True
        if self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
            return True
        d = self.dungeon
        if d.hero.hp.current <= 0:
            return False
        if not self._is_dungeon_completed():
            return False

        # DungeonEndProcessor
        gems_base = self.catalog.constants["gems"]["GEM_BASE_FOR_DUNGEON_COMPLETION"]
        gem_per_unused = self.catalog.constants["gems"]["GEM_PER_UNUSED_ITEM"]
        unused_count = (
            len(d.board.non_null_tiles())
            + len(d.belt.non_null_tiles())
            + len(d.dungeon_deck)
        )
        self.meta.dungeon_complete_unused_item_count = unused_count
        self.meta.update_gems(gems_base + unused_count * gem_per_unused)
        self.meta.dungeons_completed += 1

        if self.meta.dungeons_completed == len(self.meta.journey):
            self.meta.is_victory = True
            # DungeonEndProcessor runs ClearBeltTask and leaves CurrentRun.Dungeon intact during Victory
            d.belt.tiles = [None, None, None, None]
            d.belt.selected_slots.clear()
            self.phase = "RunOverVictory"
            return True

        self.meta.journey[self.meta.current_dungeon_index].is_completed = True
        self.meta.current_dungeon_index += 1
        self.dungeon = None

        # ShopViewModel.CreateTileShop(0)
        self._generate_shop(seed_offset=0)
        self.phase = "DungeonCompleteBanner"
        return True

    def _generate_shop(self, seed_offset: int = 0) -> None:
        assert self.meta is not None
        rng = DotNetRandom(self.meta.seed + self.meta.current_dungeon_index + 100000 + seed_offset)
        ids = self.catalog.card_pools.random_cards_for_hero(
            self.meta.hero_class,
            6,
            hero_level=self.hero_level,
            rng=rng,
            tile_factory=self._make_tile,
        )
        self.meta.shop_items = [self._make_tile(tid) for tid in ids]

    def _generate_treasure_choices(self) -> None:
        assert self.meta is not None
        rng = DotNetRandom(self.meta.seed + self.meta.dungeons_completed)
        ids = self.catalog.card_pools.random_cards_for_hero(
            self.meta.hero_class,
            3,
            hero_level=self.hero_level,
            rng=rng,
            tile_factory=self._make_tile,
        )
        self.meta.treasure_items = [self._make_tile(tid) for tid in ids]

    def _generate_perk_choices(self) -> None:
        assert self.meta is not None
        g = Gashapon()
        for pid in self.meta.available_perks:
            g.add_ticket(pid, 1)
        rng = DotNetRandom(self.meta.seed + self.meta.dungeons_completed * 100 + len(self.meta.hero.perks))
        choices: List[PerkInstance] = []
        for _ in range(min(4, g.ticket_count)):
            pid = g.draw(rng)
            pdata = self.catalog.perks_by_id[pid]
            choices.append(PerkInstance(pid, pdata["name"], pdata.get("description", "")))
        self.meta.perk_choices = choices

    # =========================================================================
    # Combat Sequence (Exact AttackEnemyTask)
    # =========================================================================

    def _execute_attack(self) -> None:
        assert self.dungeon is not None and self.dungeon.battle is not None
        d = self.dungeon
        m = d.board.tiles[d.battle.monster_slot]
        if m is None or m.hp.current <= 0 or d.hero.hp.current <= 0:
            return

        self._in_attack_execution = True
        selected_belt_tiles = d.belt.active_tiles()

        hero_first = not (
            m.current_attack is not None
            and buff_can_attack_unit(m)
            and m.current_attack.is_quick
            and not is_hero_quick(self)
        )

        if hero_first:
            self._hero_attack_sequence(m)
            if self.dungeon is not None and d.hero.hp.current > 0 and m.hp.current > 0 and d.battle is not None:
                self._monster_attack_sequence(m, selected_belt_tiles)
        else:
            self._monster_attack_sequence(m, selected_belt_tiles)
            if self.dungeon is not None and d.hero.hp.current > 0 and m.hp.current > 0 and d.battle is not None:
                self._hero_attack_sequence(m)

        self._in_attack_execution = False

        if self.dungeon is None:
            return

        # QueueEssentialAfterBattleActions runs even if monster or hero died (as long as dungeon isn't completed!)
        if not self._is_dungeon_completed(excluding=m if (m.hp.current <= 0 and d.hero.hp.current > 0) else None):
            # IceArmor OnBeforeExhaust: freeze Battle.Monster before exhausting selected abilities
            for t in list(selected_belt_tiles):
                if "IceArmor" in t.effect_ids and m is not None and m.hp.current > 0:
                    apply_buff_to_unit(self, m, create_buff("Frozen", 0))
            # Auto-exhaust non-targeted, non-confirmation, non-passive, replaceable Abilities
            for t in list(selected_belt_tiles):
                if t.is_ability and not t.requires_target and not t.requires_confirmation and t.health_cost_confirmation == 0 and not t.is_passive and t.is_replaceable:
                    self._exhaust_tile(t)
            # Snapshot ChillStaff procs BEFORE weapon exhaust (in Unity RemoveTileInBeltTask is queued asynchronously)
            chill_staff_procs = (
                sum(1 for t in selected_belt_tiles if "ChillStaff" in t.effect_ids)
                if (d.hero.hp.current > 0 and m.hp.current <= 0)
                else 0
            )
            # Auto-exhaust Attack weapons
            for t in list(selected_belt_tiles):
                if t.is_melee_weapon:
                    self._exhaust_tile(t)
            # OnAfterAttackPhase on belt tiles
            for t in list(d.belt.non_null_tiles()):
                self._tile_after_attack_phase(t)
            # ChillStaff adds fresh Icebolt into belt on kill
            for _ in range(chill_staff_procs):
                ib = self._make_tile("Icebolt")
                slot = d.belt.find_first_empty_slot()
                if slot != -1:
                    d.belt.tiles[slot] = ib
                    self._on_tile_acquired_in_belt(ib)
                else:
                    self._pending_replace_tile = ib
            # Hero & Monster buffs AfterBattleRound
            self._unit_after_battle_round(d.hero)
            if m.hp.current > 0:
                self._unit_after_battle_round(m)

            # QueuePostAttackAction: only runs if both monster and hero survived and battle still active
            if m.hp.current > 0 and d.hero.hp.current > 0 and d.battle is not None and d.battle.should_continue_battle:
                if "Stealth" in m.special_ids or "Stealth" in m.effect_ids:
                    m.stealth_active = False
                if "Flying" in m.special_ids:
                    m.special_ids.remove("Flying")
                if "Enrage" in m.effect_ids:
                    m.enrage_count += 1
                if "Treant" in m.special_ids and m.armor == 0 and m.hp.current > 0:
                    self._deal_damage_to_monster(m, None, 99, is_piercing=True, damage_type="Physical")
                    if self.dungeon is None or self.phase in (
                        "RunOverVictory",
                        "RunOverDefeat",
                        "DungeonCompleteBanner",
                    ):
                        return

        if d.hero.hp.current <= 0:
            return

        # Note: if Uberlich queued Doom during MonsterAttack
        if m.uberlich_should_doom:
            m.uberlich_should_doom = False
            slot = d.belt.find_first_empty_slot()
            if slot != -1 and not self._is_dungeon_completed(excluding=m if m.hp.current <= 0 else None):
                dt = self._make_tile("Doom")
                dt.is_spawned = True
                d.belt.tiles[slot] = dt
                self._on_tile_acquired_in_belt(dt)
                if self.dungeon is None or self.phase in (
                    "RunOverVictory",
                    "RunOverDefeat",
                    "DungeonCompleteBanner",
                ):
                    return

        if m.hp.current <= 0:
            if not m.is_finished:
                self._handle_monster_death(m)
            if self.dungeon is not None and self._pending_replace_tile is not None and self.phase == "ActiveDungeonBoard":
                self.phase = "ReplaceBeltTile"
            return

    def _hero_attack_sequence(self, monster: Tile) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        # Hero OnBeforeAttack (Poison)
        self._unit_before_attack(d.hero)
        if d.hero.hp.current <= 0:
            return

        dmg = calculate_damage_done_by_hero(monster, self)
        self._deal_damage_to_monster(monster, True, dmg, has_hero_piercing(self), "Physical", process_death=False)

        # SelfDamageAfterAttacking
        self_dmg = get_hero_self_damage(self)
        if self_dmg > 0 and d.hero.hp.current > 0:
            self._deal_damage_to_hero(None, self_dmg, is_piercing=True, damage_type="Physical")

        if d.battle is not None:
            d.battle.has_hero_attacked_at_least_once = True

        # Monster.Block = 0 after hero attack
        monster.block = 0

        # NotifyHeroFinishedAttack: Hornet applies Poison, Sneaky marks used
        for perk in d.hero.perks:
            if perk.id == "Hornet":
                if any(t.is_weapon for t in d.belt.active_tiles()) and monster.hp.current > 0:
                    apply_buff_to_unit(self, monster, create_buff("Poison", 0))
            elif perk.id == "Sneaky":
                perk.sneaky_used = True

        # Smashgud & Shatter AfterAttacking Stunned(0)
        if monster.hp.current > 0:
            for t in d.belt.active_tiles():
                if "Smashgud" in t.effect_ids or "Shatter" in t.effect_ids:
                    apply_buff_to_unit(self, monster, create_buff("Stunned", 0))

        # Hero OnAfterAttack (StealthBuff removed)
        self._unit_after_attack(d.hero)

    def _monster_attack_sequence(self, monster: Tile, selected_belt_tiles: List[Tile]) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        atk = monster.current_attack
        # Monster OnBeforeAttack (Poison)
        self._unit_before_attack(monster)
        if atk is None or monster.hp.current <= 0 or not buff_can_attack_unit(monster):
            self._unit_after_attack(monster)
            if monster.hp.current > 0:
                monster.block = 0
                self._after_monster_attack(monster)
            return

        if "Uberlich" in [det.special_id for det in atk.details if det.special_id]:
            monster.uberlich_should_doom = buff_can_attack_unit(monster)

        mod_damage = get_monster_attack_modified_damage(atk, monster, self)
        does_nonzero_attack = mod_damage > 0

        if atk.damage > 0:
            for det in atk.details:
                det_dmg = get_attack_detail_damage(det, monster, self, is_current_attack=True)
                if det_dmg == 0:
                    continue
                recv = calculate_damage_received_by_hero(monster, det, self)
                self._deal_damage_to_hero(monster, recv, is_piercing=False, damage_type="Physical")
                if d.hero.hp.current <= 0:
                    break

        # Healing
        heal_amt = get_monster_attack_healing(atk, monster)
        if heal_amt > 0:
            self._heal_monster(monster, heal_amt)

        # Block
        monster.block = max(atk.armor, monster.block)

        # SelfDamage
        if monster.hp.current > 0 and abs(atk.self_damage) > 0:
            self._deal_damage_to_monster(
                monster, None, abs(atk.self_damage), is_piercing=True, damage_type="Physical", process_death=False
            )

        # AttackDetail Buffs (Poison, Disarm, Wounded)
        if monster.hp.current > 0 and d.hero.hp.current > 0:
            for det in atk.details:
                if det.buff_id is not None:
                    apply_buff_to_unit(self, d.hero, create_buff(det.buff_id, det.buff_level))

        # In Unity AttackEnemyTask, ExhaustTileTask queues RemoveTileInBeltTask asynchronously,
        # so last-charge armor (SpikedShield, Thorny, OniguardHelm) is still active for
        # OnAfterEnemyAttack and GetThornsAmount() during this attack resolution.
        pre_exhaust_thorns = get_hero_thorns(self)
        pre_exhaust_oniguard = sum(1 for t in d.belt.active_tiles() if "OniguardHelm" in t.effect_ids)

        if does_nonzero_attack:
            for t in list(selected_belt_tiles):
                if t.is_item and t.item_type == "Armor":
                    self._exhaust_tile(t)
            # OnAfterEnemyAttack: OniguardHelm heals BaseAttack, Chill freezes monster
            for _ in range(pre_exhaust_oniguard):
                self._heal_hero(get_hero_base_attack(self))
            for perk in d.hero.perks:
                if perk.id == "Chill" and perk.chill_can_use:
                    if any(det.type == "Damage" for det in atk.details):
                        perk.chill_can_use = False
                        if "Frozen" not in monster.buffs:
                            apply_buff_to_unit(self, monster, create_buff("Frozen", 1))

        # Frozen OnMonsterDidAttack
        if "Frozen" in monster.buffs:
            fb = monster.buffs["Frozen"]
            fb.level -= 1
            if fb.level < 0:
                remove_buff_from_unit(self, monster, "Frozen")
        if "ModifyEnemyAttackOneRound" in monster.buffs:
            remove_buff_from_unit(self, monster, "ModifyEnemyAttackOneRound")

        self._unit_after_attack(monster)

        # Thorns (uses pre_exhaust_thorns since RemoveTileInBeltTask runs after AttackEnemyTask)
        thorns = max(pre_exhaust_thorns, get_hero_thorns(self))
        if thorns > 0 and atk.damage > 0 and monster.hp.current > 0:
            self._deal_damage_to_monster(monster, True, thorns, is_piercing=True, damage_type="Thorns", process_death=False)

        if monster.hp.current > 0:
            self._after_monster_attack(monster)

    def _after_monster_attack(self, monster: Tile) -> None:
        if not monster.attacks:
            return
        monster.attack_index = (monster.attack_index + 1) % len(monster.attacks)
        sync_monster_current_attack(self, monster)

    def _unit_before_attack(self, unit: Any) -> None:
        if "Poison" in unit.buffs:
            pb = unit.buffs["Poison"]
            dmg = pb.level + 1
            if isinstance(unit, Hero):
                self._deal_damage_to_hero(None, dmg, is_piercing=True, damage_type="Poison")
            else:
                self._deal_damage_to_monster(unit, None, dmg, is_piercing=True, damage_type="Poison")
            pb.level -= 1
            if pb.level < 0:
                remove_buff_from_unit(self, unit, "Poison")

    def _unit_after_attack(self, unit: Any) -> None:
        for bid in list(unit.buffs.keys()):
            b = unit.buffs[bid]
            if bid == "Stunned":
                b.level -= 1
                if b.level < 0:
                    remove_buff_from_unit(self, unit, "Stunned")
            elif bid == "Disarm":
                b.level -= 1
                if b.level <= 0:
                    remove_buff_from_unit(self, unit, "Disarm")
            elif bid == "Rage":
                b.flat_damage_added += 1
            elif bid == "StealthBuff":
                remove_buff_from_unit(self, unit, "StealthBuff")

    def _unit_after_battle_round(self, unit: Any) -> None:
        for bid in list(unit.buffs.keys()):
            b = unit.buffs[bid]
            if bid == "Bleed":
                if (unit.hp.current > 0):
                    b.level += 1
            elif bid in ("TempBlockBuff", "IronSkinBuff", "EnemyAttackOverride"):
                remove_buff_from_unit(self, unit, bid)

    def _unit_after_leave_battle(self, unit: Any) -> None:
        for bid in list(unit.buffs.keys()):
            b = unit.buffs[bid]
            if bid in (
                "Stunned",
                "Disarm",
                "Rage",
                "Resilient",
                "TempBlockBuff",
                "IronSkinBuff",
                "BlockBuff",
                "FrenzyBuff",
                "ScaredyCat",
                "ModifyHealing",
                "EnemyAttackOverride",
            ):
                remove_buff_from_unit(self, unit, bid)
            elif bid == "Corrupted" and not isinstance(unit, Hero) and unit.hp.current == 0:
                if not b.is_triggered:
                    b.is_triggered = True
                    self._heal_hero(b.level + 1)

    def _tile_after_attack_phase(self, tile: Tile) -> None:
        assert self.dungeon is not None
        if (
            tile.recharge_max > 0
            and not tile.can_use
            and tile.recharge_mode in ("", "rounds")
            and "Taunt" not in tile.effect_ids
        ):
            tile.recharge_progress += 1
            if tile.recharge_progress >= tile.recharge_max:
                tile.can_use = True
                tile.recharge_progress = 0
        if "Tentacle" in tile.effect_ids:
            tile.tentacle_bonus += 1
        if "Retaliate" in tile.effect_ids:
            tile.retaliate_bonus += 2
        if "DeathblowKatana" in tile.effect_ids:
            tile.use_counter -= 1
            self.dungeon.belt.select_tile(tile, False)
        if tile.apply_once_per_battle and self.dungeon.belt.is_tile_selected(tile):
            tile.used_this_battle = True
            self.dungeon.belt.select_tile(tile, False)
            if self.dungeon.battle is not None:
                self.dungeon.battle.has_hero_attacked_at_least_once = True

    def _exhaust_tile(self, tile: Tile) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        # OnExhausted hooks
        if "LordsHelm" in tile.effect_ids and d.belt.is_tile_selected(tile):
            self._add_gold(-1)
            if d.gold <= 0:
                d.belt.select_tile(tile, False)
        if "RageAbility" in tile.effect_ids:
            tile.can_use = False
            tile.recharge_progress = 0
            d.belt.select_tile(tile, False)
        if "Warmblooded" in tile.effect_ids:
            tile.can_use = False
            d.belt.select_tile(tile, False)
        if tile.recharge_max > 0 and "Taunt" not in tile.effect_ids:
            tile.can_use = False
            tile.recharge_progress = 0
            d.belt.select_tile(tile, False)

        if tile.is_item:
            tile.durability.update(-1)
            if tile.durability.current <= 0:
                self._on_tile_depleted(tile)
                self._remove_tile_from_belt(tile)
        elif tile.is_ability:
            if tile.durability.max > 0:
                tile.durability.update(-1)
                if tile.durability.current <= 0:
                    self._on_tile_depleted(tile)
                    self._remove_tile_from_belt(tile)
            else:
                self._on_tile_depleted(tile)
                self._remove_tile_from_belt(tile)

    def _on_tile_depleted(self, tile: Tile) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        if tile.is_weapon:
            for perk in d.hero.perks:
                if perk.id == "Peaceful":
                    self._heal_hero(4)
        if "Screwdriver" in tile.effect_ids:
            for bt in d.belt.non_null_tiles():
                if bt is not tile and bt.is_item:
                    bt.durability.update(1)

    def _remove_tile_from_belt(self, tile: Tile) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        slot = d.belt.index_of(tile)
        if slot != -1:
            d.belt.select_slot(slot, False)
            d.belt.tiles[slot] = None
            # Cardoso cleanup if ToxicBlood removed
            if d.battle is not None:
                m = d.board.tiles[d.battle.monster_slot]
                if m is not None and "Cardoso" in m.special_ids:
                    if not any(t.id == "ToxicBlood" for t in d.belt.non_null_tiles()):
                        remove_buff_from_unit(self, m, "ModifyHealing")

    # =========================================================================
    # Belt Activation & Targeting & Confirmation
    # =========================================================================

    def _toggle_belt(self, slot: int) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        tile = d.belt.tiles[slot]
        if tile is None:
            return
        is_sel = d.belt.is_slot_selected(slot)
        new_sel = not is_sel
        if new_sel and not can_activate_belt_tile(tile, self):
            return
        d.belt.select_slot(slot, new_sel)
        if new_sel:
            if tile.requires_target and d.battle is None:
                d.board.selected_slot = None
                self.phase = "BoardTargeting"
                return
            if tile.cant_equip_other_type is not None:
                for os in list(d.belt.selected_slots):
                    ot = d.belt.tiles[os]
                    if ot is not None and ot is not tile and ot.is_item and ot.item_type == tile.cant_equip_other_type:
                        d.belt.select_slot(os, False)
        else:
            # Deactivate weapon -> deselect RequiresWeapon abilities
            for os in list(d.belt.selected_slots):
                ot = d.belt.tiles[os]
                if ot is not None and ot.requires_weapon and not any(t.is_melee_weapon for t in d.belt.active_tiles()):
                    d.belt.select_slot(os, False)

        # Update phase if out of battle
        if self.dungeon is not None and d.battle is None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            if any(has_active_confirm_button(t, self) for t in d.belt.active_tiles()):
                self.phase = "BoardBeltConfirm"
            else:
                self.phase = "ActiveDungeonBoard"

    def _confirm_belt(self, slot: int) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        tile = d.belt.tiles[slot]
        if tile is None or not d.belt.is_slot_selected(slot):
            return

        # Health cost confirmation check
        if tile.health_cost_confirmation > 0:
            if d.hero.hp.current <= tile.health_cost_confirmation:
                return
            self._deal_damage_to_hero(None, tile.health_cost_confirmation, is_piercing=True, damage_type="Bleed")
            if self.dungeon is None or d.hero.hp.current <= 0:
                return
            self._apply_tile_effects(tile, target=None)
            if self.dungeon is None:
                return
            self._exhaust_tile(tile)
            d.belt.select_slot(slot, False)
        elif d.battle is not None and tile.requires_target:
            # In-battle targeted effect applies to Battle.Monster (RequiresConfirmation exhausts first)
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and m in get_valid_targets(tile, self):
                self._exhaust_tile(tile)
                d.belt.select_slot(slot, False)
                self._apply_targeted_effect(tile, m)
        else:
            # Standard RequiresConfirmation
            self._exhaust_tile(tile)
            self._apply_tile_effects(tile, target=None)
            if self.dungeon is None:
                return
            d.belt.select_slot(slot, False)

        if self.dungeon is not None and d.battle is None and self.phase not in ("CardDraft", "DungeonCompleteBanner", "RunOverVictory", "RunOverDefeat"):
            if any(has_active_confirm_button(t, self) for t in d.belt.active_tiles()):
                self.phase = "BoardBeltConfirm"
            else:
                self.phase = "ActiveDungeonBoard"

    def _apply_tile_effects(self, tile: Tile, target: Optional[Tile]) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        if tile.heal_amount > 0:
            self._heal_hero(tile.heal_amount)
        if "PotionOfRehydration" in tile.effect_ids:
            pass  # passive OnTileDiscarded
        if "LiquidArmor" in tile.effect_ids:
            apply_buff_to_unit(self, d.hero, create_buff("TempBlockBuff", tile.temp_block_amount))
        if "PotionOfRegeneration" in tile.effect_ids:
            apply_buff_to_unit(self, d.hero, create_buff("Regenerate"))
        if "IronSkin" in tile.effect_ids:
            apply_buff_to_unit(self, d.hero, create_buff("IronSkinBuff"))
        if "DefensiveStance" in tile.effect_ids:
            apply_buff_to_unit(self, d.hero, create_buff("BlockBuff"))
        if "Frenzy" in tile.effect_ids:
            apply_buff_to_unit(self, d.hero, create_buff("FrenzyBuff", damage_bonus=2))
        if "Hamstring" in tile.effect_ids and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None and m.current_attack is not None:
                atk = Attack(m.current_attack.name, [det.clone() for det in m.current_attack.details if det.type == "Damage"])
                if not atk.details:
                    atk.details.append(AttackDetail("Noop", description="Sleep"))
                apply_buff_to_unit(self, m, create_buff("EnemyAttackOverride", monster_attack=atk))
        if "Drum" in tile.effect_ids and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None:
                atk = Attack("", [AttackDetail("Damage", value=2, damage=2, is_current_attack=True)])
                m.current_attack = atk
        if "BodySlam" in tile.effect_ids and d.battle is not None:
            m = d.board.tiles[d.battle.monster_slot]
            if m is not None:
                blk = get_hero_block_amount(self)
                self._deal_damage_to_monster(m, True, blk, is_piercing=False, damage_type="Physical")
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                for bt in list(d.belt.active_tiles()):
                    if bt.is_item and get_tile_block_added(bt, self) > 0:
                        self._exhaust_tile(bt)
        if "ArmorUp" in tile.effect_ids:
            for bt in d.belt.non_null_tiles():
                if bt.is_item and bt.base_block > 0:
                    bt.bonus_block += 2
                    bt.durability.set_to_max()
        if "BattleSong" in tile.effect_ids:
            for wt in d.board.all_weapons():
                wt.bonus_attack += 1
            tile.can_use = False
            tile.recharge_progress = 0
        if "Cleave" in tile.effect_ids:
            for bt in list(d.board.bottom_row()):
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                if bt is not None and bt.is_monster:
                    self._deal_damage_to_monster(bt, None, 5, is_piercing=False, damage_type="Physical")
        if "Taunt" in tile.effect_ids:
            non_m = [bt for bt in d.board.non_null_tiles() if not bt.is_monster]
            for bt in non_m:
                bt.cost_reduction += 1
                idx = d.board.index_of(bt)
                if idx != -1:
                    d.board.tiles[idx] = None
                d.dungeon_deck.append(bt)
            self._settle_gravity()
            self._shuffle_deck(keep_first_card=True)
            for pos in range(9):
                if not d.dungeon_deck:
                    break
                if d.board.tiles[pos] is None:
                    self._spawn_tile_on_board(d.dungeon_deck.pop(0), pos % 3, respect_gravity=True)
            tile.can_use = False
            tile.recharge_progress = 0
        if "DraftCard" in tile.effect_ids:
            if tile.draft_ids is not None:
                self.meta.draft_items = [self._make_tile(tid) for tid in tile.draft_ids]
            elif tile.draft_filter == "AbilitiesCostLt3":
                ids = self.catalog.card_pools.random_cards_for_hero(
                    self.meta.hero_class,
                    3,
                    hero_level=self.hero_level,
                    filter_fn=lambda t: t.is_ability and t.cost < 3 and not t.is_trap,
                    min_rarity=0,
                    rng=self.meta.rng,
                    tile_factory=self._make_tile,
                )
                self.meta.draft_items = [self._make_tile(tid) for tid in ids]
            else:
                ids = self.catalog.card_pools.random_cards_for_hero(
                    self.meta.hero_class,
                    3,
                    hero_level=self.hero_level,
                    filter_fn=lambda t: t.is_item and not t.is_trap,
                    rng=self.meta.rng,
                    tile_factory=self._make_tile,
                )
                self.meta.draft_items = [self._make_tile(tid) for tid in ids]
            self.phase = "CardDraft"
        if "AncientTome" in tile.effect_ids:
            acq_set = set(d.acquired_ability_ids)
            ids = self.catalog.card_pools.random_cards_for_hero(
                self.meta.hero_class,
                3,
                hero_level=self.hero_level,
                filter_fn=lambda t: t.is_ability and t.id in acq_set and not t.is_trap,
                min_rarity=-1,
                rng=self.meta.rng,
                tile_factory=self._make_tile,
            )
            if ids:
                self.meta.draft_items = [self._make_tile(tid) for tid in ids]
                self.phase = "CardDraft"
        if "LightningStorm" in tile.effect_ids:
            for bm in list(d.board.all_monsters()):
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                self._apply_direct_damage(bm, 4, is_piercing=True, damage_type="Electric")
        if "Blizzard" in tile.effect_ids:
            for bm in list(d.board.all_monsters()):
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                if "Frozen" in bm.buffs:
                    self._apply_direct_damage(bm, 4, is_piercing=True, damage_type="Ice")
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                apply_buff_to_unit(self, bm, create_buff("Frozen", 0))
        if "ElementalDestruction" in tile.effect_ids:
            for bm in list(d.board.all_monsters()):
                apply_buff_to_unit(self, bm, create_buff("Burn", 2))
                apply_buff_to_unit(self, bm, create_buff("Frozen", 0))
        if "Blastwave" in tile.effect_ids:
            for bm in list(d.board.bottom_row()):
                if bm is None or not bm.is_monster:
                    continue
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                self._apply_direct_damage(bm, 5, is_piercing=True, damage_type="Fire")
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                if bm.hp.current > 0 and bm in d.board.tiles:
                    apply_buff_to_unit(self, bm, create_buff("Burn", 4))
                    self._put_board_tile_back_into_deck(bm)
        if "Teleport" in tile.effect_ids or "JeweledSlippers" in tile.effect_ids:
            self._teleport_board()
        if tile.apply_once_per_battle:
            tile.used_this_battle = True
            if d.battle is not None:
                d.battle.has_hero_attacked_at_least_once = True

    def _apply_targeted_effect(self, source: Tile, target: Tile) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        if "Charge" in source.effect_ids:
            self._add_gold(1)
            self._deal_damage_to_monster(target, None, get_hero_base_attack(self), is_piercing=False, damage_type="Physical")
        elif "Execute" in source.effect_ids:
            self._deal_damage_to_monster(target, None, 999, is_piercing=True, damage_type="Physical")
        elif "DirectDamage2Piercing" in source.effect_ids:
            self._deal_damage_to_monster(target, None, 2, is_piercing=True, damage_type="Physical")
        elif "DirectDamage10" in source.effect_ids:
            self._deal_damage_to_monster(target, None, 10, is_piercing=False, damage_type="Physical")
        elif "Longbow" in source.effect_ids:
            self._deal_damage_to_monster(target, None, 4, is_piercing=True, damage_type="Physical")
        elif "Crowbar" in source.effect_ids:
            target.armor = 0
            target.block = 0
            pa = self._make_tile("PlateArmor")
            pa.durability.set(1)
            slot = d.belt.find_first_empty_slot()
            if slot != -1:
                d.belt.tiles[slot] = pa
                self._on_tile_acquired_in_belt(pa)
        elif "Salvage" in source.effect_ids:
            pos = d.board.index_of(target)
            for bt in d.belt.non_null_tiles():
                if bt.is_item:
                    bt.durability.set_to_max()
            if pos != -1:
                self._remove_tile_from_board_and_spawn(pos)
        elif "DualWield" in source.effect_ids:
            self._acquire_board_tile(target, ignore_cost=True)
            clone = target.clone(self._next_guid())
            slot = d.belt.find_first_empty_slot()
            if slot != -1:
                d.belt.tiles[slot] = clone
                self._on_tile_acquired_in_belt(clone)
        elif "DragonsGold" in source.effect_ids:
            self._add_gold(5)
            pos = d.board.index_of(target)
            if pos != -1:
                self._remove_tile_from_board_and_spawn(pos)
        elif "Tranquilizer" in source.effect_ids:
            target.current_attack = Attack("", [AttackDetail("Noop", description="Sleep")])
        elif "AmanitaEssence" in source.effect_ids:
            target.cost_reduction += 1
        elif "TransmogPotion" in source.effect_ids:
            pos = d.board.index_of(target)
            ids = self.catalog.card_pools.random_cards_for_hero(
                self.meta.hero_class,
                1,
                hero_level=self.hero_level,
                filter_fn=lambda t: t.is_item,
                rng=self.meta.rng,
                tile_factory=self._make_tile,
            )
            if ids and pos != -1:
                new_t = self._make_tile(ids[0])
                new_t.cost_reduction += 2
                d.board.tiles[pos] = None
                self._spawn_tile_on_board(new_t, pos, respect_gravity=False)
        elif "SpiderBite" in source.effect_ids:
            apply_buff_to_unit(self, target, create_buff("Poison", 2))
        elif "Matches" in source.effect_ids:
            apply_buff_to_unit(self, target, create_buff("Burn", 0))
        # ---- Greybeard (Mage) Targeted Effects ----
        elif "Scorch" in source.effect_ids:
            self._apply_direct_damage(target, 3, is_piercing=True, damage_type="Fire")
            if self.dungeon is not None:
                apply_buff_to_unit(self, target, create_buff("Burn", 0))
        elif "Icebolt" in source.effect_ids:
            self._apply_direct_damage(target, 3, is_piercing=True, damage_type="Ice")
            if self.dungeon is not None:
                apply_buff_to_unit(self, target, create_buff("Frozen", 0))
        elif "Fireball" in source.effect_ids:
            self._apply_direct_damage(target, 6, is_piercing=True, damage_type="Fire")
        elif "Char" in source.effect_ids:
            apply_buff_to_unit(self, target, create_buff("Burn", 2))
        elif "Snowball" in source.effect_ids:
            apply_buff_to_unit(self, target, create_buff("Frozen", 0))
        elif "GustOfWind" in source.effect_ids:
            col_tiles = d.board.tiles_in_column(target)
            if col_tiles:
                top_t = col_tiles[0]
                p_top = d.board.index_of(top_t)
                p_tgt = d.board.index_of(target)
                if p_top != -1 and p_tgt != -1 and p_top != p_tgt:
                    d.board.tiles[p_top] = target
                    d.board.tiles[p_tgt] = top_t
            self._settle_gravity()
        elif "Zap" in source.effect_ids:
            zap_dmg = 2 + sum(1 for c in d.dungeon_deck if c.id == "Zap")
            self._apply_direct_damage(target, zap_dmg, is_piercing=True, damage_type="Electric")
        elif "Pyroclasm" in source.effect_ids:
            self._apply_direct_damage(target, 15, is_piercing=True, damage_type="Fire")
        elif "Incinerate" in source.effect_ids:
            inc_dmg = 4 + (6 if "Burn" in target.buffs else 0)
            self._apply_direct_damage(target, inc_dmg, is_piercing=True, damage_type="Fire")
        elif "SurgingFlame" in source.effect_ids:
            apply_buff_to_unit(self, target, create_buff("Burn", 3))
            for rt in d.board.tiles_in_row(target):
                if rt is not target and rt.is_monster:
                    apply_buff_to_unit(self, rt, create_buff("Burn", 1))
        elif "Disintegrate" in source.effect_ids:
            dmg = source.disintegrate_damage
            source.disintegrate_damage += 1
            self._apply_direct_damage(target, dmg, is_piercing=True, damage_type="Fire", bypass_modify=True)
        elif "SpellbenderBracers" in source.effect_ids:
            if (not target.is_boss) and ("Burn" in target.buffs) and ("Frozen" in target.buffs):
                self._apply_direct_damage(target, 99, is_piercing=True, damage_type="None", bypass_modify=True)
            else:
                apply_buff_to_unit(self, target, create_buff("Burn", 0))
                apply_buff_to_unit(self, target, create_buff("Frozen", 0))
        elif "ArchmagisAmulet" in source.effect_ids:
            self._acquire_board_tile(target, ignore_cost=True)
        elif "FrostbiteCharm" in source.effect_ids:
            pos = d.board.index_of(target)
            if pos != -1:
                skel = self._make_tile("Skeleton")
                target.buffs.clear()
                d.board.tiles[pos] = skel
                sync_monster_current_attack(self, skel)
                if d.battle is not None and d.battle.monster_slot == pos:
                    d.board.selected_slot = pos
                self._sync_board_defended_and_specials()
        elif "LightningStrike" in source.effect_ids:
            pos = d.board.index_of(target)
            t_list = [a for a in d.board.adjacent_tiles(pos) if a is not None and a.is_monster] if pos != -1 else []
            t_list.append(target)
            per_dmg = 12 // max(1, len(t_list))
            for bm in t_list:
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                self._apply_direct_damage(bm, per_dmg, is_piercing=True, damage_type="Electric")
        elif "LeechMana" in source.effect_ids:
            pos = d.board.index_of(target)
            if pos != -1:
                for adj in d.board.adjacent_tiles(pos):
                    if adj is not None and adj.is_ability:
                        adj.cost_reduction += 2
            self._apply_direct_damage(target, 2, is_piercing=True, damage_type="Shadow", bypass_modify=True)
        elif "ExplosiveRunes" in source.effect_ids:
            pos = d.board.index_of(target)
            if pos != -1:
                dmg = get_adjusted_gold_cost(target, self) + 2
                adj_monsters = [a for a in d.board.adjacent_tiles(pos) if a is not None and a.is_monster]
                for bm in adj_monsters:
                    if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                        return
                    self._apply_direct_damage(bm, dmg, is_piercing=True, damage_type="Fire", bypass_modify=True)
                if self.dungeon is not None and self.phase not in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    cur_pos = d.board.index_of(target)
                    if cur_pos != -1:
                        self._remove_tile_from_board_and_spawn(cur_pos)
        elif "WitchesBroom" in source.effect_ids:
            for _ in range(2):
                if self.dungeon is None or self.phase in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                    return
                copy_t = target.clone(self._next_guid())
                copy_t.is_spawned = False
                copy_t.can_use = True
                copy_t.recharge_progress = 0
                d.dungeon_deck.append(copy_t)
                self._shuffle_deck(keep_first_card=True)
                for emp in d.board.empty_indices():
                    if not d.dungeon_deck:
                        break
                    self._spawn_tile_on_board(d.dungeon_deck.pop(0), emp % 3, respect_gravity=True)
        elif "RubyRing" in source.effect_ids:
            self._apply_direct_damage(target, 4, is_piercing=True, damage_type="Fire", bypass_modify=True)
            if self.dungeon is not None and target.hp.current <= 0:
                d.hero.attack.update_bonus_max(1)
                d.hero.attack.set_to_max()

        # Magician perk: targeting a monster out of combat pushes it up (runs AFTER spell effects)
        if (
            self.dungeon is not None
            and d.battle is None
            and target.is_monster
            and target.hp.current > 0
            and d.hero.has_perk("Magician")
            and self.phase not in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner")
        ):
            self._push_up_tile(target)

    # =========================================================================
    # Board Selection, Acquire, Discard, Replace Belt
    # =========================================================================

    def _select_board(self, slot: int) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        tile = d.board.tiles[slot]
        if tile is None or not can_tile_be_selected_on_board(tile, d):
            return
        d.board.selected_slot = slot
        d.last_selected_board_slot = slot
        if tile.is_monster:
            d.battle = BattleState(slot)
            sync_monster_current_attack(self, tile)
            tile.block = 0
            # Monster OnBattleBegin: CantUseInBattle; Flying deselects melee weapons; Cardoso checks ToxicBlood; Sneaky & Chill reset
            for s in list(d.belt.selected_slots):
                bt = d.belt.tiles[s]
                if bt is not None and bt.cant_use_in_battle:
                    d.belt.select_slot(s, False)
            if "Flying" in tile.special_ids or tile.cant_equip_other_type == "Attack":
                for s in list(d.belt.selected_slots):
                    bt = d.belt.tiles[s]
                    if bt is not None and bt.is_melee_weapon:
                        d.belt.select_slot(s, False)
            if tile.cant_equip_other_type == "Armor":
                for s in list(d.belt.selected_slots):
                    bt = d.belt.tiles[s]
                    if bt is not None and bt.is_item and bt.item_type == "Armor":
                        d.belt.select_slot(s, False)
            if "Cardoso" in tile.special_ids:
                if any(t.id == "ToxicBlood" for t in d.belt.non_null_tiles()):
                    apply_buff_to_unit(self, tile, create_buff("ModifyHealing", amount=-99))
            for perk in d.hero.perks:
                if perk.id == "Sneaky":
                    perk.sneaky_used = False
                elif perk.id == "Chill":
                    perk.chill_can_use = True
                elif perk.id == "Ghostly" and d.hero.hp.current <= 2 and "StealthBuff" not in d.hero.buffs:
                    apply_buff_to_unit(self, d.hero, create_buff("StealthBuff"))
            for bt in d.belt.non_null_tiles():
                if bt.apply_once_per_battle:
                    bt.used_this_battle = False
            self.phase = "ActiveBattle"
        else:
            self.phase = "BoardTileAcquireOrDiscard"

    def _can_acquire_board_tile(self, tile: Tile) -> bool:
        assert self.dungeon is not None
        d = self.dungeon
        if not tile.is_acquireable:
            return False
        if d.gold < get_adjusted_gold_cost(tile, self):
            return False
        if d.hero.hp.current + bonus_health_on_acquire(tile, self) <= 0:
            return False
        non_replaceable = sum(1 for t in d.belt.non_null_tiles() if not t.is_replaceable)
        if non_replaceable == 4 and not tile.skip_inventory:
            return False
        return True

    def _acquire_board_tile(self, tile: Tile, ignore_cost: bool = False) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        pos = d.board.index_of(tile)

        # Trap arming: pay gold, replace in-place with armed trap, skip belt & OnOtherTileAcquired
        if tile.is_trap:
            if tile.is_armed or not tile.is_acquireable or pos == -1:
                return
            if d.board.selected_slot == pos:
                d.board.selected_slot = None
            cost = 0 if ignore_cost else tile.cost
            if cost > 0:
                d.gold = max(0, d.gold - cost)
            armed = self._make_tile(tile.id)
            armed.is_armed = True
            armed.is_acquireable = False
            armed.hide_gold_cost = True
            armed.durability.set(1)
            d.board.tiles[pos] = armed
            self._on_tile_added_to_dungeon(armed)
            self._settle_gravity()
            self.meta.tiles_acquired += 1
            self._spawn_next_in_col(pos % 3)
            if self.dungeon is not None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
                self.phase = "ActiveDungeonBoard"
            return

        if not tile.skip_inventory and d.belt.find_first_empty_slot() == -1:
            self._pending_replace_board_slot = pos
            self.phase = "ReplaceBeltTile"
            return

        if d.board.selected_slot == pos:
            d.board.selected_slot = None
        cost = 0 if ignore_cost else get_adjusted_gold_cost(tile, self)

        # GatheringStormCard checks IfDeckNotEmpty BEFORE removal & replacement spawn
        gs_cycle = ("GatheringStormCard" in tile.effect_ids)
        gs_deck_not_empty = len(d.dungeon_deck) > 0 if gs_cycle else False

        row_toxic_bloods: List[Tile] = []
        if (
            pos != -1
            and not tile.skip_inventory
            and tile.id != "ToxicBlood"
            and tile.id not in ("Tombstone", "RoyalTombstone")
            and not tile.is_spawned
        ):
            row_toxic_bloods = [
                bt for bt in d.board.tiles_in_row(tile) if bt is not tile and bt.id == "ToxicBlood"
            ]

        if not tile.skip_inventory:
            slot = d.belt.find_first_empty_slot()
            d.belt.tiles[slot] = tile
            self._on_tile_acquired_in_belt(tile)
        else:
            self._acquire_instant_tile(tile)

        if cost > 0:
            d.gold = max(0, d.gold - cost)

        # Remove from board & settle & spawn
        if pos != -1:
            d.board.tiles[pos] = None
            self._sync_board_defended_and_specials()
        self.meta.tiles_acquired += 1
        if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            return
        self._settle_gravity()
        if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            return
        # MageHat / LuckyAce queue SpawnNextTileTask(-1) BEFORE AddTileToBeltFromBoardTask's SpawnNextTileTask(pos)
        if ("MageHat" in tile.effect_ids or "LuckyAce" in tile.effect_ids) and self.dungeon is not None:
            for emp in list(d.board.empty_indices()):
                if not d.dungeon_deck or self._is_dungeon_completed():
                    break
                self._spawn_tile_on_board(d.dungeon_deck.pop(0), emp % 3, respect_gravity=True)
        if pos != -1:
            self._spawn_next_in_col(pos % 3)
        # GatheringStorm delayed deck conjures: Zap (t=0.2s) then Cycle GatheringStorm (t=0.5s if deck was non-empty)
        if gs_cycle and self.dungeon is not None and not self._is_dungeon_completed():
            zap_t = self._make_tile("Zap")
            d.dungeon_deck.append(zap_t)
            self._shuffle_deck(keep_first_card=True)
            for emp in d.board.empty_indices():
                if not d.dungeon_deck:
                    break
                self._spawn_tile_on_board(d.dungeon_deck.pop(0), emp % 3, respect_gravity=True)
            if gs_deck_not_empty and self.dungeon is not None and not self._is_dungeon_completed():
                gs_t = self._make_tile("GatheringStorm")
                d.dungeon_deck.append(gs_t)
                self._shuffle_deck(keep_first_card=True)
                for emp in d.board.empty_indices():
                    if not d.dungeon_deck:
                        break
                    self._spawn_tile_on_board(d.dungeon_deck.pop(0), emp % 3, respect_gravity=True)
        if self.dungeon is not None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            self.phase = "ActiveDungeonBoard"
            for tb in row_toxic_bloods:
                if self.dungeon is not None and tb in d.board.tiles:
                    self._acquire_board_tile(tb, ignore_cost=True)
                    if self.phase != "ActiveDungeonBoard":
                        break

    def _on_tile_acquired_in_belt(self, tile: Tile) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        self._common_on_tile_acquired(tile, is_instant=False)
        # Doom check (4 Dooms in belt -> 99 shadow dmg)
        if tile.id == "Doom":
            doom_cnt = sum(1 for t in d.belt.non_null_tiles() if t.id == "Doom")
            if doom_cnt == 4:
                self._deal_damage_to_hero(None, 99, is_piercing=True, damage_type="Shadow")

    def _acquire_instant_tile(self, tile: Tile, trigger_other: bool = True) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        if "Sharpen" in tile.effect_ids:
            for wt in d.board.all_weapons():
                wt.bonus_attack += 2
        elif "Flex" in tile.effect_ids:
            d.hero.attack.update_bonus_max(1)
            d.hero.attack.set_to_max()
        elif "Boast" in tile.effect_ids:
            d.hero.hp.update_bonus_max(tile.boast_amount)
            d.hero.hp.update(tile.boast_amount)
        elif "WishHealth" in tile.effect_ids:
            self._heal_hero(3)
        elif "WishGold" in tile.effect_ids:
            self._add_gold(1)
        elif "WishStrength" in tile.effect_ids:
            cands = [
                t for t in d.belt.non_null_tiles()
                if t.is_item and t.id != "WishingLamp" and t.durability.current <= 3 and not t.durability.is_max
            ]
            if cands:
                idx = self.meta.rng.next_max(len(cands))
                cands[idx].durability.update(1)
        elif "Meditate" in tile.effect_ids:
            for bt in d.board.tiles:
                if bt is not None and bt.is_ability and not bt.is_curse and not bt.is_blessing:
                    bt.cost_reduction += 1
        elif "LuckyAce" in tile.effect_ids:
            for bt in list(d.belt.non_null_tiles()):
                if bt.is_ability and bt is not tile and bt.is_replaceable:
                    copy_t = bt.clone(self._next_guid())
                    copy_t.is_spawned = False
                    copy_t.can_use = True
                    copy_t.recharge_progress = 0
                    d.dungeon_deck.append(copy_t)
                    self._shuffle_deck(keep_first_card=True)
        elif "BottledLightning" in tile.effect_ids:
            empty_cnt = sum(1 for s in d.belt.tiles if s is None)
            for _ in range(empty_cnt):
                zt = self._make_tile("Zap")
                zt.is_spawned = True
                slot = d.belt.find_first_empty_slot()
                if slot != -1:
                    d.belt.tiles[slot] = zt
                    self._on_tile_acquired_in_belt(zt)
        elif "Jumpstart" in tile.effect_ids:
            empty_cnt = sum(1 for s in d.belt.tiles if s is None)
            if empty_cnt > 0:
                ids = self.catalog.card_pools.random_cards_for_hero(
                    self.meta.hero_class,
                    empty_cnt,
                    hero_level=self.hero_level,
                    filter_fn=lambda t: t.is_ability and t.cost <= 1 and not t.skip_inventory,
                    min_rarity=0,
                    rng=self.meta.rng,
                    tile_factory=self._make_tile,
                )
                for cid in ids:
                    if self._is_dungeon_completed():
                        break
                    st = self._make_tile(cid)
                    st.is_spawned = True
                    slot = d.belt.find_first_empty_slot()
                    if slot != -1:
                        d.belt.tiles[slot] = st
        elif "GatheringStormCard" in tile.effect_ids:
            # Handled in _acquire_board_tile after removal/spawn; if invoked via draft (not on board), conjure now
            if d.board.index_of(tile) == -1 and not self._is_dungeon_completed():
                deck_ne = len(d.dungeon_deck) > 0
                d.dungeon_deck.append(self._make_tile("Zap"))
                self._shuffle_deck(keep_first_card=True)
                if deck_ne:
                    d.dungeon_deck.append(self._make_tile("GatheringStorm"))
                    self._shuffle_deck(keep_first_card=True)
        if trigger_other:
            self._common_on_tile_acquired(tile, is_instant=True)

    def _common_on_tile_acquired(self, tile: Tile, is_instant: bool) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        # Track acquired abilities for AncientTome (GlobalStatListener.AcquiredTileList)
        if tile.is_ability:
            d.acquired_ability_ids.append(tile.id)

        # CaptainsCutlass: +1 gold per monster in same row or column
        if "CaptainsCutlass" in tile.effect_ids:
            pos = d.board.index_of(tile)
            if pos != -1:
                row_m = [t for t in d.board.tiles_in_row(tile) if t.is_monster]
                col_m = [t for t in d.board.tiles_in_column(tile) if t.is_monster]
                cnt = len(row_m) + len(col_m)
                if cnt > 0:
                    self._add_gold(cnt)

        # Greybeard OnThisTileAcquired board hooks (tile is still on board!)
        if "FirestarterStaff" in tile.effect_ids:
            pos = d.board.index_of(tile)
            if pos != -1:
                for adj in d.board.adjacent_tiles(pos):
                    if adj is not None and adj.is_monster:
                        apply_buff_to_unit(self, adj, create_buff("Burn", 1))
        if "ApprenticeCap" in tile.effect_ids:
            pos = d.board.index_of(tile)
            if pos != -1:
                for adj in d.board.adjacent_tiles(pos):
                    if adj is not None and adj.is_ability and adj.is_replaceable and not adj.is_curse:
                        adj.cost = 2
        if "SnowParka" in tile.effect_ids:
            pos = d.board.index_of(tile)
            if pos != -1:
                seen_ids = set()
                for t_cr in d.board.tiles_in_column(tile) + d.board.tiles_in_row(tile):
                    if t_cr is not tile and t_cr.is_monster and id(t_cr) not in seen_ids:
                        seen_ids.add(id(t_cr))
                        apply_buff_to_unit(self, t_cr, create_buff("Frozen", 0))
        if "MageHat" in tile.effect_ids:
            pos = d.board.index_of(tile)
            if pos != -1:
                for rt in list(d.board.tiles_in_row(tile)):
                    if rt.is_ability:
                        copy_t = rt.clone(self._next_guid())
                        copy_t.is_spawned = False
                        copy_t.can_use = True
                        copy_t.recharge_progress = 0
                        d.dungeon_deck.append(copy_t)
                        self._shuffle_deck(keep_first_card=True)

        # Bonus health & gold on acquire
        hp_delta = bonus_health_on_acquire(tile, self)
        if hp_delta < 0 and not tile.is_spawned:
            self._deal_damage_to_hero(None, abs(hp_delta), is_piercing=True, damage_type="None")
        elif hp_delta > 0:
            self._heal_hero(hp_delta)

        gold_delta = bonus_gold_on_acquire(tile, self)
        if gold_delta > 0:
            self._add_gold(gold_delta)

        # GatheringStorm: 2 electric dmg to monsters adjacent to acquired tile
        for bt in list(d.board.non_null_tiles()):
            if "GatheringStorm" in bt.effect_ids:
                if not tile.is_spawned and not tile.is_drafted and not tile.is_curse and not tile.is_blessing and tile.id not in ("Tombstone", "RoyalTombstone"):
                    if d.last_selected_board_slot != -1:
                        for adj in d.board.adjacent_tiles(d.last_selected_board_slot):
                            if adj is not None and adj.is_monster and not adj.is_finished:
                                self._deal_damage_to_monster(adj, None, 2, is_piercing=True, damage_type="Electric")

        # Belt listeners: BattlewornGauntlets, BattleSong, MageRobes, PipeStaff, Disintegrate
        for bt in list(d.belt.non_null_tiles()):
            if bt is tile:
                continue
            if "BattlewornGauntlet" in bt.effect_ids and tile.is_item and tile.is_weapon:
                bt.durability.update(1)
            if "BattleSong" in bt.effect_ids and tile.is_item and tile.is_weapon and not bt.can_use:
                bt.recharge_progress += 1
                if bt.recharge_progress >= 2:
                    bt.can_use = True
                    bt.recharge_progress = 0
            if "MageRobes" in bt.effect_ids and tile.is_ability and tile.is_replaceable:
                bt.bonus_block += 1
            if "PipeStaff" in bt.effect_ids and tile.is_ability:
                bt.durability.update(1)
            if "Disintegrate" in bt.effect_ids and tile.is_ability and tile.is_replaceable:
                bt.recharge_progress += 1
                if bt.recharge_progress >= 3 and not bt.can_use:
                    bt.can_use = True
                    bt.recharge_progress = 0

        # Perks on acquire: Arcanist, StreetRat, Brewer, Poet, Blessed
        for perk in d.hero.perks:
            if perk.id == "Arcanist":
                if tile.is_ability and not tile.is_curse and tile.is_replaceable:
                    for col_t in d.board.tiles_in_column(tile):
                        if col_t.is_monster and col_t.hp.current > 0:
                            self._apply_direct_damage(
                                col_t, 1, is_piercing=True, damage_type="Electric", bypass_modify=True
                            )
                            break
            elif perk.id == "StreetRat":
                if not tile.is_spawned and tile.tile_type != "Minion" and tile.id not in ("Tombstone", "RoyalTombstone"):
                    perk.street_rat_acquired = True
            elif perk.id == "Brewer":
                if tile.is_item and tile.item_type == "Potion" and not tile.is_spawned:
                    copy_t = self._make_tile(tile.id)
                    copy_t.is_spawned = True
                    slot = d.belt.find_first_empty_slot()
                    if slot != -1:
                        d.belt.tiles[slot] = copy_t
                        self._on_tile_acquired_in_belt(copy_t)
            elif perk.id == "Poet":
                if tile.is_ability and tile.is_replaceable and get_adjusted_gold_cost(tile, self) == 1 and tile in d.board.bottom_row():
                    copy_t = tile.clone(self._next_guid())
                    copy_t.is_spawned = True
                    slot = d.belt.find_first_empty_slot()
                    if slot != -1:
                        d.belt.tiles[slot] = copy_t
            elif perk.id == "Blessed":
                if tile.is_replaceable and tile.id != "HanasProtection" and tile.is_ability:
                    self._heal_hero(1)

        # Board BlessingOfMagic: adjacent Ability acquired -> copy into belt & remove BlessingOfMagic
        if tile.is_ability and not tile.is_spawned and d.last_selected_board_slot != -1:
            for adj in d.board.adjacent_tiles(d.last_selected_board_slot):
                if adj is not None and adj.id == "BlessingOfMagic":
                    slot = d.belt.find_first_empty_slot()
                    if slot != -1:
                        copy_t = tile.clone(self._next_guid())
                        d.belt.tiles[slot] = copy_t
                    adj_pos = d.board.index_of(adj)
                    if adj_pos != -1:
                        self._remove_tile_from_board_and_spawn(adj_pos)

    def _discard_board_tile(self, tile: Tile) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        pos = d.board.index_of(tile)
        if pos == -1:
            return
        tile.is_finished = True
        d.board.selected_slot = None
        d.board.tiles[pos] = None
        self._sync_board_defended_and_specials()

        # AdvanceTimeTask + AfterRest on Hero & Board Monsters
        for unit in [d.hero] + [bt for bt in d.board.all_monsters()]:
            if "Vulnerable" in unit.buffs:
                vb = unit.buffs["Vulnerable"]
                vb.level -= 1
                if vb.level < 0:
                    remove_buff_from_unit(self, unit, "Vulnerable")

        # NotifyTileDiscarded: PotionOfRehydration, Jester, Tinker, GhostKingProcessor
        d.discarded_tile_count += 1
        d.discarded_tile_ids.append(tile.id)

        for bt in d.belt.non_null_tiles():
            if "PotionOfRehydration" in bt.effect_ids and tile is not bt and tile.id not in ("Tombstone", "RoyalTombstone"):
                bt.durability.update(1)

        for perk in d.hero.perks:
            if perk.id == "Jester":
                for bt in d.board.tiles:
                    if bt is None or bt.is_monster or bt.is_curse:
                        continue
                    if (bt.is_ability and not bt.sprite_color_red) or bt.is_item:
                        bt.cost = self.meta.rng.next_range(0, 5)
            elif perk.id == "Tinker":
                if not tile.is_ability and tile.id not in ("Tombstone", "RoyalTombstone"):
                    perk.tinker_discarded += 1
                    if perk.tinker_discarded == 2:
                        perk.tinker_discarded = 0
                        cands = [
                            it for it in d.belt.non_null_tiles()
                            if it.is_item and it.durability.current <= 3 and not it.durability.is_max
                        ]
                        if cands:
                            cands[self.meta.rng.next_max(len(cands))].durability.update(1)

        if "GhostKingsCrypt" in d.special_effects and tile.id not in ("Tombstone", "RoyalTombstone"):
            if d.dungeon_deck and d.dungeon_deck[0].id != "GhostKing":
                d.dungeon_deck.pop(0)

        # Gold & Health from discard
        self._add_gold(gold_from_discard(tile, self))
        self._heal_hero(health_from_discard(tile, self))

        if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            return
        if self._check_dungeon_complete():
            return

        self._settle_gravity()
        if self.dungeon is None or self.phase in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            return
        self._spawn_next_in_col(pos % 3)
        if self.dungeon is not None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            self.phase = "ActiveDungeonBoard"

    def _replace_belt_tile(self, belt_slot: int) -> None:
        assert self.dungeon is not None and self.meta is not None
        d = self.dungeon
        old = d.belt.tiles[belt_slot]
        if old is None or not old.is_replaceable:
            return
        d.belt.select_slot(belt_slot, False)
        d.belt.tiles[belt_slot] = None

        # Forester perk: OnReplaceTileInInventory
        for perk in d.hero.perks:
            if perk.id == "Forester" and not perk.forester_exhausted and (old.is_item or old.is_ability):
                perk.forester_exhausted = True
                for _ in range(2):
                    c = old.clone(self._next_guid())
                    if c.durability.max > 0:
                        c.durability.update(3)
                    c.cost_reduction += 99
                    d.dungeon_deck.append(c)
                    self._shuffle_deck(keep_first_card=True)

        board_slot = self._pending_replace_board_slot
        self._pending_replace_board_slot = None
        pending_tile = self._pending_replace_tile
        self._pending_replace_tile = None
        if board_slot is not None and d.board.tiles[board_slot] is not None:
            self._acquire_board_tile(d.board.tiles[board_slot])
        elif pending_tile is not None:
            slot = d.belt.find_first_empty_slot()
            if slot != -1:
                d.belt.tiles[slot] = pending_tile
                self._on_tile_acquired_in_belt(pending_tile)
            if self.dungeon is not None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
                self.phase = "ActiveBattle" if d.battle is not None else "ActiveDungeonBoard"
        elif self.dungeon is not None and self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            self.phase = "ActiveDungeonBoard"

    # =========================================================================
    # Public Gym / Agent API
    # =========================================================================

    def legal_actions(self) -> List[Dict[str, Any]]:
        actions: List[Dict[str, Any]] = []
        p = self.phase

        if p in ("IntroAnimation", "TutorialPrompt", "VictoryCutsceneDialog", "NotesPopup", "BossIntro", "PrestigeUnlocked", "InspectTile"):
            actions.append({"type": "dismiss_modal"})
        elif p == "ConfirmDialog":
            actions.append({"type": "confirm_dialog"})
            actions.append({"type": "cancel_dialog"})
        elif p == "ActiveDungeonBoard":
            d = self.dungeon
            if d is not None:
                if not self._is_dungeon_completed():
                    for i, tile in enumerate(d.board.tiles):
                        if tile is not None and can_tile_be_selected_on_board(tile, d):
                            actions.append({"type": "select_board", "slot": i})
                self._add_belt_toggle_actions(actions)
        elif p == "BoardTileAcquireOrDiscard":
            d = self.dungeon
            if d is not None and d.board.selected_slot is not None:
                tile = d.board.tiles[d.board.selected_slot]
                if tile is not None:
                    if self._can_acquire_board_tile(tile):
                        actions.append({"type": "acquire_tile"})
                    if tile.is_discardable:
                        actions.append({"type": "discard_tile"})
                    actions.append({"type": "cancel_tile"})
        elif p == "ReplaceBeltTile":
            d = self.dungeon
            if d is not None:
                for i, t in enumerate(d.belt.tiles):
                    if t is not None and t.is_replaceable:
                        actions.append({"type": "replace_belt", "slot": i})
                bt = d.board.tiles[self._pending_replace_board_slot] if self._pending_replace_board_slot is not None else None
                if bt is None or bt.is_replaceable:
                    actions.append({"type": "cancel_replace"})
        elif p == "BoardTargeting":
            d = self.dungeon
            if d is not None:
                src = next((t for t in d.belt.active_tiles() if t.requires_target), None)
                if src is not None:
                    src_slot = d.belt.index_of(src)
                    for target in get_valid_targets(src, self):
                        bi = d.board.index_of(target)
                        if bi >= 0:
                            actions.append({"type": "target_board", "slot": bi})
                        li = d.belt.index_of(target)
                        if li >= 0:
                            actions.append({"type": "target_belt", "slot": li})
                    if src_slot >= 0:
                        actions.append({"type": "cancel_target", "slot": src_slot})
        elif p == "BoardBeltConfirm":
            d = self.dungeon
            if d is not None:
                for i, t in enumerate(d.belt.tiles):
                    if t is not None and d.belt.is_slot_selected(i) and has_active_confirm_button(t, self):
                        can_confirm = True
                        if t.health_cost_confirmation > 0 and d.hero.hp.current <= t.health_cost_confirmation:
                            can_confirm = False
                        elif d.battle is not None and t.requires_target:
                            bm = d.board.tiles[d.battle.monster_slot]
                            if bm is None or bm not in get_valid_targets(t, self):
                                can_confirm = False
                        if can_confirm:
                            actions.append({"type": "confirm_belt", "slot": i})
                        actions.append({"type": "cancel_belt_confirm", "slot": i})
        elif p == "ActiveBattle":
            d = self.dungeon
            if d is not None and d.battle is not None:
                actions.append({"type": "attack"})
                if not d.battle.has_hero_attacked_at_least_once:
                    actions.append({"type": "cancel_battle"})
                else:
                    actions.append({"type": "flee_battle"})
                self._add_belt_toggle_actions(actions)
                for i, t in enumerate(d.belt.tiles):
                    if t is not None and d.belt.is_slot_selected(i) and has_active_confirm_button(t, self):
                        can_confirm = True
                        if t.health_cost_confirmation > 0 and d.hero.hp.current <= t.health_cost_confirmation:
                            can_confirm = False
                        elif t.requires_target:
                            bm = d.board.tiles[d.battle.monster_slot]
                            if bm is None or bm not in get_valid_targets(t, self):
                                can_confirm = False
                        if can_confirm:
                            actions.append({"type": "confirm_belt", "slot": i})
        elif p == "DungeonCompleteBanner":
            actions.append({"type": "confirm_dungeon_complete"})
        elif p == "PostDungeonRewardHub":
            if self._treasure_remaining > 0:
                actions.append({"type": "open_treasure"})
            if self._perk_remaining > 0:
                actions.append({"type": "open_perk"})
        elif p == "MintBoxReward":
            assert self.meta is not None
            max_sel = 2 if self.meta.prestige_level >= 9 else 3
            for i in range(min(len(self.meta.treasure_items), max_sel)):
                actions.append({"type": "pick_treasure", "index": i})
            actions.append({"type": "skip_treasure"})
        elif p == "CardDraft":
            assert self.meta is not None
            for i in range(len(self.meta.draft_items)):
                actions.append({"type": "pick_draft", "index": i})
            actions.append({"type": "skip_draft"})
        elif p == "PerkSelection":
            assert self.meta is not None
            max_sel = 3 if self.meta.prestige_level >= 9 else 4
            for i in range(min(len(self.meta.perk_choices), max_sel)):
                actions.append({"type": "pick_perk", "index": i})
            actions.append({"type": "skip_perk"})
        elif p == "BetweenDungeonHub":
            assert self.meta is not None
            if self._is_deck_valid():
                actions.append({"type": "continue_journey"})
            actions.append({"type": "open_shop"})
            actions.append({"type": "open_deck"})
        elif p == "Shop":
            assert self.meta is not None
            for i, it in enumerate(self.meta.shop_items):
                if it is not None and self.meta.gems >= self.catalog.shop_cost_for_tile_id(it.id, self.meta.prestige_level):
                    actions.append({"type": "shop_buy", "index": i})
            if self.meta.gems >= self._reroll_cost():
                actions.append({"type": "shop_reroll"})
            actions.append({"type": "close_shop"})
        elif p == "ShopBuyConfirm":
            assert self.meta is not None and self._pending_shop_buy_index is not None
            it = self.meta.shop_items[self._pending_shop_buy_index]
            if it is not None and self.meta.gems >= self.catalog.shop_cost_for_tile_id(it.id, self.meta.prestige_level):
                actions.append({"type": "confirm_shop_buy"})
            actions.append({"type": "cancel_shop_buy"})
        elif p == "DeckView":
            assert self.meta is not None
            curse_cost = 30
            for i, c in enumerate(self.meta.hero_deck):
                if not c.is_curse or self.meta.gems >= curse_cost:
                    actions.append({"type": "deck_trash", "index": i})
            actions.append({"type": "close_deck"})
        elif p == "JourneyMap":
            actions.append({"type": "enter_dungeon"})
        elif p in ("RunOverDefeat", "RunOverVictory"):
            actions.append({"type": "continue_run_over"})

        return actions

    def _add_belt_toggle_actions(self, actions: List[Dict[str, Any]]) -> None:
        d = self.dungeon
        if d is None:
            return
        for i, t in enumerate(d.belt.tiles):
            if t is not None and (d.belt.is_slot_selected(i) or can_activate_belt_tile(t, self)):
                actions.append({"type": "toggle_belt", "slot": i})

    def _reroll_cost(self) -> int:
        assert self.meta is not None
        return min(15, 5 + self.meta.shop_rerolls * 5)

    def _deck_count(self) -> int:
        assert self.meta is not None
        return sum(1 for c in self.meta.hero_deck if not c.is_curse)

    def _is_deck_valid(self) -> bool:
        assert self.meta is not None
        return self._deck_count() <= max_deck_size(self.meta, self.catalog)

    def step(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        assert self.meta is not None
        atype = action["type"]
        p = self.phase
        prev_dc = self.meta.dungeons_completed

        if p == "ActiveDungeonBoard":
            if atype == "select_board":
                self._select_board(action["slot"])
            elif atype == "toggle_belt":
                self._toggle_belt(action["slot"])
        elif p == "BoardTileAcquireOrDiscard":
            d = self.dungeon
            assert d is not None and d.board.selected_slot is not None
            tile = d.board.tiles[d.board.selected_slot]
            if atype == "acquire_tile" and tile is not None and self._can_acquire_board_tile(tile):
                self._acquire_board_tile(tile)
            elif atype == "discard_tile" and tile is not None and tile.is_discardable:
                self._discard_board_tile(tile)
            elif atype == "cancel_tile":
                d.board.selected_slot = None
                self.phase = "ActiveDungeonBoard"
        elif p == "ReplaceBeltTile":
            if atype == "replace_belt":
                self._replace_belt_tile(action["slot"])
            elif atype == "cancel_replace":
                self._pending_replace_board_slot = None
                self._pending_replace_tile = None
                if self.dungeon is not None:
                    self.dungeon.board.selected_slot = None
                    self.phase = "ActiveBattle" if self.dungeon.battle is not None else "ActiveDungeonBoard"
                else:
                    self.phase = "ActiveDungeonBoard"
        elif p == "BoardTargeting":
            d = self.dungeon
            assert d is not None
            src = next((t for t in d.belt.active_tiles() if t.requires_target), None)
            if atype == "target_board" and src is not None:
                target = d.board.tiles[action["slot"]]
                if target is not None and target in get_valid_targets(src, self):
                    self._exhaust_tile(src)
                    d.belt.select_tile(src, False)
                    self._apply_targeted_effect(src, target)
                    if self.dungeon is not None and self.phase == "BoardTargeting":
                        self.phase = "ActiveDungeonBoard"
            elif atype == "cancel_target":
                if src is not None:
                    d.belt.select_tile(src, False)
                self.phase = "ActiveDungeonBoard"
        elif p == "BoardBeltConfirm":
            if atype == "confirm_belt":
                self._confirm_belt(action["slot"])
            elif atype == "cancel_belt_confirm":
                if self.dungeon is not None:
                    self.dungeon.belt.select_slot(action["slot"], False)
                    if not any(has_active_confirm_button(t, self) for t in self.dungeon.belt.active_tiles()):
                        self.phase = "ActiveDungeonBoard"
        elif p == "ActiveBattle":
            d = self.dungeon
            assert d is not None and d.battle is not None
            if atype == "attack":
                self._execute_attack()
            elif atype == "cancel_battle" and not d.battle.has_hero_attacked_at_least_once:
                m = d.board.tiles[d.battle.monster_slot]
                self._end_battle(m)
                d.board.selected_slot = None
                self.phase = "ActiveDungeonBoard"
            elif atype == "flee_battle" and d.battle.has_hero_attacked_at_least_once:
                self._flee_battle()
            elif atype == "toggle_belt":
                self._toggle_belt(action["slot"])
            elif atype == "confirm_belt":
                self._confirm_belt(action["slot"])
        elif p == "DungeonCompleteBanner" and atype == "confirm_dungeon_complete":
            prev_sub = self.meta.journey[self.meta.current_dungeon_index - 1]
            self._treasure_remaining = sum(1 for r in prev_sub.rewards if r == "LocationTreasure")
            self._perk_remaining = sum(1 for r in prev_sub.rewards if r == "Academy")
            if self._treasure_remaining > 0 or self._perk_remaining > 0:
                self.phase = "PostDungeonRewardHub"
            else:
                self.phase = "BetweenDungeonHub"
        elif p == "PostDungeonRewardHub":
            if atype == "open_treasure" and self._treasure_remaining > 0:
                self._generate_treasure_choices()
                self.phase = "MintBoxReward"
            elif atype == "open_perk" and self._perk_remaining > 0:
                self._generate_perk_choices()
                self.phase = "PerkSelection"
        elif p == "MintBoxReward":
            if atype == "pick_treasure":
                idx = action["index"]
                max_sel = 2 if self.meta.prestige_level >= 9 else 3
                if 0 <= idx < min(len(self.meta.treasure_items), max_sel):
                    chosen = self.meta.treasure_items[idx].clone(self._next_guid())
                    self.meta.hero_deck.append(chosen)
            self._treasure_remaining = max(0, self._treasure_remaining - 1)
            self.meta.treasure_items = []
            self.phase = "PostDungeonRewardHub" if (self._treasure_remaining > 0 or self._perk_remaining > 0) else "BetweenDungeonHub"
        elif p == "CardDraft":
            if atype == "pick_draft" and self.dungeon is not None:
                chosen = self.meta.draft_items[action["index"]].clone(self._next_guid())
                chosen.is_drafted = True
                if chosen.skip_inventory:
                    self._acquire_instant_tile(chosen, trigger_other=False)
                    self.meta.draft_items = []
                    if self.dungeon is not None and self.phase not in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                        self.phase = "ActiveBattle" if self.dungeon.battle is not None else "ActiveDungeonBoard"
                else:
                    slot = self.dungeon.belt.find_first_empty_slot()
                    if slot != -1:
                        self.dungeon.belt.tiles[slot] = chosen
                        self._on_tile_acquired_in_belt(chosen)
                        self.meta.draft_items = []
                        if self.dungeon is not None and self.phase not in ("RunOverVictory", "RunOverDefeat", "DungeonCompleteBanner"):
                            self.phase = "ActiveBattle" if self.dungeon.battle is not None else "ActiveDungeonBoard"
                    else:
                        self.meta.draft_items = []
                        self._pending_replace_tile = chosen
                        self.phase = "ReplaceBeltTile"
            else:
                self.meta.draft_items = []
                if self.dungeon is not None:
                    self.phase = "ActiveBattle" if self.dungeon.battle is not None else "ActiveDungeonBoard"
        elif p == "PerkSelection":
            if atype == "pick_perk":
                idx = action["index"]
                max_sel = 3 if self.meta.prestige_level >= 9 else 4
                if 0 <= idx < min(len(self.meta.perk_choices), max_sel):
                    chosen = self.meta.perk_choices[idx].clone()
                    self.meta.hero.perks.append(chosen)
                    if chosen.id == "Miner":
                        self.meta.update_gems(100)
                    if chosen.id in self.meta.available_perks:
                        self.meta.available_perks.remove(chosen.id)
            self._perk_remaining = max(0, self._perk_remaining - 1)
            self.meta.perk_choices = []
            self.phase = "PostDungeonRewardHub" if (self._treasure_remaining > 0 or self._perk_remaining > 0) else "BetweenDungeonHub"
        elif p == "BetweenDungeonHub":
            if atype == "open_shop":
                self.phase = "Shop"
            elif atype == "open_deck":
                self.phase = "DeckView"
            elif atype == "continue_journey" and self._is_deck_valid():
                self.phase = "JourneyMap"
        elif p == "Shop":
            if atype == "shop_buy":
                self._pending_shop_buy_index = action["index"]
                self.phase = "ShopBuyConfirm"
            elif atype == "shop_reroll":
                rc = self._reroll_cost()
                if self.meta.gems >= rc:
                    self.meta.shop_rerolls += 1
                    self._generate_shop(seed_offset=self.meta.shop_rerolls + 101000)
                    self.meta.update_gems(-rc)
            elif atype == "close_shop":
                self.phase = "BetweenDungeonHub"
        elif p == "ShopBuyConfirm":
            if atype == "confirm_shop_buy" and self._pending_shop_buy_index is not None:
                idx = self._pending_shop_buy_index
                it = self.meta.shop_items[idx]
                if it is not None:
                    cost = self.catalog.shop_cost_for_tile_id(it.id, self.meta.prestige_level)
                    if self.meta.gems >= cost:
                        self.meta.hero_deck.append(it)
                        self.meta.shop_items[idx] = None
                        self.meta.update_gems(-cost)
                self._pending_shop_buy_index = None
                self.phase = "Shop"
            elif atype == "cancel_shop_buy":
                self._pending_shop_buy_index = None
                self.phase = "Shop"
        elif p == "DeckView":
            if atype == "deck_trash":
                idx = action["index"]
                if 0 <= idx < len(self.meta.hero_deck):
                    c = self.meta.hero_deck[idx]
                    if c.is_curse:
                        if self.meta.gems >= 30:
                            self.meta.update_gems(-30)
                            self.meta.hero_deck.pop(idx)
                    else:
                        self.meta.update_gems(5)
                        self.meta.hero_deck.pop(idx)
            elif atype == "close_deck":
                self.phase = "BetweenDungeonHub"
        elif p == "JourneyMap" and atype == "enter_dungeon":
            self._begin_dungeon()

        done = self.phase in ("RunOverDefeat", "RunOverVictory")
        reward = float(self.meta.dungeons_completed - prev_dc)
        if self.phase == "RunOverVictory":
            reward += 10.0
        elif self.phase == "RunOverDefeat":
            reward -= 1.0
        return self.get_state(), reward, done, {}

    def _end_battle(self, monster: Optional[Tile]) -> None:
        if self.dungeon is None:
            return
        d = self.dungeon
        if monster is not None:
            monster.block = 0
            monster.current_attack = None
            self._unit_after_leave_battle(monster)
        self._unit_after_leave_battle(d.hero)
        for t in d.belt.non_null_tiles():
            if "Tentacle" in t.effect_ids:
                t.tentacle_bonus = 0
            if "Retaliate" in t.effect_ids:
                t.retaliate_bonus = 0
            if "DeathblowKatana" in t.effect_ids:
                t.use_counter = 0
            if t.apply_once_per_battle:
                t.used_this_battle = False
        d.battle = None

    def _flee_battle(self) -> None:
        assert self.dungeon is not None
        d = self.dungeon
        assert d.battle is not None
        m = d.board.tiles[d.battle.monster_slot]
        d.battle.is_fleeing = True
        selected_belt_tiles = d.belt.active_tiles()
        # NotifyFlee (ScaredyCat)
        for perk in d.hero.perks:
            if perk.id == "ScaredyCat":
                apply_buff_to_unit(self, d.hero, create_buff("ScaredyCat"))
        if m is not None and m.hp.current > 0:
            self._monster_attack_sequence(m, selected_belt_tiles)
            if d.hero.hp.current <= 0:
                return
            if m.hp.current <= 0:
                self._handle_monster_death(m)
                return
        # Exhaust selected block abilities
        for t in list(d.belt.active_tiles()):
            if t.is_ability and get_tile_block_added(t, self) > 0:
                self._exhaust_tile(t)
        self._end_battle(m)
        d.board.selected_slot = None
        if self.phase not in ("RunOverDefeat", "RunOverVictory", "DungeonCompleteBanner"):
            self.phase = "ActiveDungeonBoard"

    # =========================================================================
    # State Serialization matching KrumitBridge StateSerializer.cs
    # =========================================================================

    def get_state(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "phase": self.phase,
            "isBusy": False,
            "queuedEvents": 0,
            "meta": self._build_meta(),
            "dungeon": self._build_dungeon(),
            "screenData": self._build_screen_data(),
            "legalActions": self.legal_actions(),
        }

    def _build_meta(self) -> Optional[Dict[str, Any]]:
        m = self.meta
        if m is None:
            return None
        cur_d = m.journey[m.current_dungeon_index] if 0 <= m.current_dungeon_index < len(m.journey) else None
        return {
            "heroClass": m.hero_class,
            "heroName": m.hero_name,
            "seed": m.seed,
            "prestigeLevel": m.prestige_level,
            "gems": m.gems,
            "totalGemsEarned": m.total_gems_earned,
            "dungeonsCompleted": m.dungeons_completed,
            "currentDungeonIndex": m.current_dungeon_index,
            "totalDungeons": len(m.journey),
            "currentDungeonId": cur_d.id if cur_d else None,
            "currentDungeonName": cur_d.name if cur_d else None,
            "isVictory": m.is_victory,
            "shopRerolls": m.shop_rerolls,
            "rerollCost": self._reroll_cost(),
            "maxDeckSize": max_deck_size(m, self.catalog),
            "deckCount": self._deck_count(),
            "isDeckValid": self._is_deck_valid(),
            "perks": [{"id": p.id, "name": p.name, "description": p.description} for p in m.hero.perks],
            "heroDeck": [
                {
                    "index": idx,
                    "id": c.id,
                    "name": c.name,
                    "tileType": c.tile_type,
                    "isCurse": c.is_curse,
                    "goldCost": get_adjusted_gold_cost(c, self),
                    "description": c.description,
                }
                for idx, c in enumerate(m.hero_deck)
            ],
            "journey": [
                {
                    "index": idx,
                    "id": d.id,
                    "name": d.name,
                    "tier": d.tier,
                    "isCompleted": d.is_completed,
                }
                for idx, d in enumerate(m.journey)
            ],
            "stats": {
                "monstersDefeated": m.monsters_defeated,
                "tilesAcquired": m.tiles_acquired,
                "damageDealt": m.damage_dealt,
                "damageBlocked": m.damage_blocked,
                "goldEarned": m.gold_earned,
                "oneHitKos": m.one_hit_kos,
            },
        }

    def _serialize_buffs(self, buffs: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            {"id": b.id, "name": b.name, "level": b.level, "isBuff": b.is_buff}
            for b in buffs.values()
        ]

    def _serialize_attack(self, atk: Optional[Attack], monster: Tile) -> Optional[Dict[str, Any]]:
        if atk is None:
            return None
        from sim.effects import get_attack_detail_damage, get_attack_detail_healing

        return {
            "name": atk.name,
            "damage": atk.damage,
            "modifiedDamage": get_monster_attack_modified_damage(atk, monster, self),
            "healing": get_monster_attack_healing(atk, monster),
            "armor": atk.armor,
            "selfDamage": atk.self_damage,
            "isPiercing": is_monster_attack_piercing(atk, monster),
            "isQuick": atk.is_quick,
            "isNoop": atk.is_noop,
            "isPoisonous": atk.is_poisonous,
            "isWounding": atk.is_wounding,
            "isDisarm": atk.is_disarm,
            "details": [
                {
                    "type": det.type,
                    "value": (
                        get_attack_detail_damage(det, monster, self, True)
                        if det.type == "Damage"
                        else (get_attack_detail_healing(det, monster) if det.type == "Healing" else det.value)
                    ),
                    "description": det.description,
                }
                for det in atk.details
            ],
        }

    def _serialize_tile_core(self, tile: Tile) -> Dict[str, Any]:
        monster_summary = None
        if tile.is_monster:
            monster_summary = {
                "id": tile.id,
                "guid": tile.guid,
                "name": tile.name,
                "hp": tile.hp.current,
                "maxHp": tile.hp.max,
                "block": tile.block,
                "armor": tile.armor,
                "isBoss": tile.is_boss,
                "isElite": tile.is_elite,
                "isStunned": "Stunned" in tile.buffs,
                "isFrozen": "Frozen" in tile.buffs,
                "isPoisoned": "Poison" in tile.buffs,
                "isBurned": "Burn" in tile.buffs,
                "isCorrupted": "Corrupted" in tile.buffs,
                "isQuick": tile.is_quick_monster,
                "canBeTargeted": self.dungeon is not None and not tile.stealth_active,
                "canAttack": buff_can_attack_unit(tile),
                "buffs": self._serialize_buffs(tile.buffs),
                "currentAttack": self._serialize_attack(tile.current_attack, tile),
                "specialDescription": tile.special_description,
            }
        return {
            "id": tile.id,
            "guid": tile.guid,
            "name": tile.name,
            "tileType": tile.tile_type,
            "itemType": tile.item_type,
            "isCurse": tile.is_curse,
            "isBlessing": tile.is_blessing,
            "isSelectable": can_tile_be_selected_on_board(tile, self.dungeon) if self.dungeon else True,
            "isDefended": tile.defended,
            "isFinished": tile.is_finished,
            "isAcquireable": tile.is_acquireable,
            "isDiscardable": tile.is_discardable,
            "isReplaceable": tile.is_replaceable,
            "skipInventory": tile.skip_inventory,
            "requiresTarget": tile.requires_target,
            "goldCost": get_adjusted_gold_cost(tile, self),
            "blockAdded": get_tile_block_added(tile, self),
            "damageAmount": get_tile_damage_amount(tile, self) if tile.is_item else 0,
            "durability": tile.durability.current,
            "maxDurability": tile.durability.max,
            "rechargeCount": tile.recharge_count,
            "canUseOutOfBattle": tile.can_use_out_of_battle,
            "isPiercing": tile.is_piercing,
            "description": tile.description,
            "monster": monster_summary,
            "minion": None,
        }

    def _build_dungeon(self) -> Optional[Dict[str, Any]]:
        d = self.dungeon
        if d is None:
            return None
        board_list = [
            {"slot": i, "tile": self._serialize_tile_core(t)} if t is not None else None
            for i, t in enumerate(d.board.tiles)
        ]
        belt_list = [
            {
                "slot": i,
                "isSelected": d.belt.is_slot_selected(i),
                "canActivate": can_activate_belt_tile(t, self),
                "hasConfirmButton": has_active_confirm_button(t, self),
                "tile": self._serialize_tile_core(t),
            }
            if t is not None
            else None
            for i, t in enumerate(d.belt.tiles)
        ]
        m = d.board.tiles[d.battle.monster_slot] if d.battle is not None else None
        hero_summary = {
            "hp": d.hero.hp.current,
            "maxHp": d.hero.hp.max,
            "baseMaxHp": d.hero.hp.max,
            "attack": get_hero_base_attack(self),
            "block": get_hero_block_amount(self),
            "thorns": get_hero_thorns(self),
            "selfDamageAfterAttacking": get_hero_self_damage(self),
            "hasPiercingAttack": has_hero_piercing(self),
            "isQuick": is_hero_quick(self),
            "buffs": self._serialize_buffs(d.hero.buffs),
            "activeUnitType": "hero",
            "activeUnitHp": d.hero.hp.current,
            "activeUnitMaxHp": d.hero.hp.max,
            "activeUnitBlock": get_hero_block_amount(self),
        }
        return {
            "gold": d.gold,
            "areInitialTasksCompleted": d.are_initial_tasks_completed,
            "dungeonDeckCount": len(d.dungeon_deck),
            "queuedTilesCount": len(d.queued_tiles_to_add),
            "hero": hero_summary,
            "board": board_list,
            "belt": {"isCompanionBelt": False, "slots": belt_list},
            "battle": (
                {
                    "monsterSlot": d.battle.monster_slot,
                    "monsterId": m.id if m is not None else None,
                    "hasHeroAttackedAtLeastOnce": d.battle.has_hero_attacked_at_least_once,
                    "shouldContinueBattle": d.battle.should_continue_battle,
                    "isFleeing": d.battle.is_fleeing,
                    "monster": self._serialize_tile_core(m)["monster"] if m is not None else None,
                }
                if d.battle is not None
                else None
            ),
        }

    def _build_screen_data(self) -> Optional[Dict[str, Any]]:
        assert self.meta is not None
        p = self.phase
        cur_d = self.meta.journey[self.meta.current_dungeon_index] if 0 <= self.meta.current_dungeon_index < len(self.meta.journey) else None

        if p == "BoardTileAcquireOrDiscard" and self.dungeon is not None and self.dungeon.board.selected_slot is not None:
            t = self.dungeon.board.tiles[self.dungeon.board.selected_slot]
            if t is None:
                return None
            return {
                "tile": self._serialize_tile_core(t),
                "goldCost": get_adjusted_gold_cost(t, self),
                "canAcquire": self._can_acquire_board_tile(t),
                "acquireProhibited": not self._can_acquire_board_tile(t),
                "isDiscardable": t.is_discardable,
                "discardHealthReward": health_from_discard(t, self),
                "discardGoldReward": gold_from_discard(t, self),
                "acquireHealthDelta": bonus_health_on_acquire(t, self),
                "acquireGoldDelta": bonus_gold_on_acquire(t, self),
                "beltFull": len(self.dungeon.belt.non_null_tiles()) == 4,
            }
        if p == "ReplaceBeltTile" and self.dungeon is not None:
            acq = self.dungeon.board.tiles[self._pending_replace_board_slot] if self._pending_replace_board_slot is not None else None
            return {
                "acquiredTile": self._serialize_tile_core(acq) if acq is not None else None,
                "beltSlots": [
                    {"slot": i, "isReplaceable": t.is_replaceable, "tile": self._serialize_tile_core(t)}
                    if t is not None
                    else None
                    for i, t in enumerate(self.dungeon.belt.tiles)
                ],
            }
        if p == "PostDungeonRewardHub":
            return {
                "treasureRemaining": self._treasure_remaining,
                "perkRemaining": self._perk_remaining,
                "nextDungeonId": cur_d.id if cur_d else None,
                "nextDungeonName": cur_d.name if cur_d else None,
            }
        if p == "MintBoxReward":
            num_sel = 2 if self.meta.prestige_level >= 9 else 3
            return {
                "numSelections": num_sel,
                "items": [
                    {"index": idx, "prohibited": idx >= num_sel, "tile": self._serialize_tile_core(t)}
                    for idx, t in enumerate(self.meta.treasure_items)
                ],
            }
        if p == "CardDraft":
            return {
                "tiles": [
                    {"index": idx, "tile": self._serialize_tile_core(t)}
                    for idx, t in enumerate(self.meta.draft_items)
                ]
            }
        if p == "PerkSelection":
            num_sel = 3 if self.meta.prestige_level >= 9 else 4
            return {
                "numSelections": num_sel,
                "perks": [
                    {"index": idx, "id": pk.id, "name": pk.name, "description": pk.description, "prohibited": idx >= num_sel}
                    for idx, pk in enumerate(self.meta.perk_choices)
                ],
            }
        if p == "BetweenDungeonHub":
            return {
                "nextDungeonId": cur_d.id if cur_d else None,
                "nextDungeonName": cur_d.name if cur_d else None,
                "gems": self.meta.gems,
                "rerollCost": self._reroll_cost(),
                "deckCount": self._deck_count(),
                "maxDeckSize": max_deck_size(self.meta, self.catalog),
                "isDeckValid": self._is_deck_valid(),
            }
        if p == "Shop":
            return {
                "gems": self.meta.gems,
                "rerollCost": self._reroll_cost(),
                "canReroll": self.meta.gems >= self._reroll_cost(),
                "items": [
                    {
                        "index": idx,
                        "gemCost": self.catalog.shop_cost_for_tile_id(it.id, self.meta.prestige_level),
                        "affordable": self.meta.gems >= self.catalog.shop_cost_for_tile_id(it.id, self.meta.prestige_level),
                        "tile": self._serialize_tile_core(it),
                        "name": it.name,
                        "description": it.description,
                    }
                    if it is not None
                    else None
                    for idx, it in enumerate(self.meta.shop_items)
                ],
            }
        if p == "ShopBuyConfirm" and self._pending_shop_buy_index is not None:
            it = self.meta.shop_items[self._pending_shop_buy_index]
            cost = self.catalog.shop_cost_for_tile_id(it.id, self.meta.prestige_level) if it is not None else 0
            return {
                "index": self._pending_shop_buy_index,
                "gemCost": cost,
                "gems": self.meta.gems,
                "affordable": it is not None and self.meta.gems >= cost,
                "name": it.name if it is not None else None,
                "description": it.description if it is not None else None,
                "tile": self._serialize_tile_core(it) if it is not None else None,
            }
        if p == "JourneyMap":
            return {
                "currentDungeonIndex": self.meta.current_dungeon_index,
                "currentDungeonId": cur_d.id if cur_d else None,
                "currentDungeonName": cur_d.name if cur_d else None,
            }
        return None


def buff_can_attack_unit(monster: Tile) -> bool:
    return all(buff_can_attack(b) for b in monster.buffs.values())
