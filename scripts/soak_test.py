"""Live verification (Stages 2-3) and multi-run soak test (Stage 4) for KrumitBridge."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client import DEFAULT_BASE_URL, KrumitBridgeError, KrumitClient, launch_headless_game

TERMINAL_PHASES: frozenset[str] = frozenset(
    {"RunOverVictory", "RunOverDefeat", "RunSummary", "Victory", "Defeat", "RunOver", "MainMenu"}
)
TERMINAL_ACTION_TYPES: frozenset[str] = frozenset(
    {"continue_run_over", "retry_run", "return_to_menu"}
)
PROGRESS_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "acquire_tile",
        "discard_tile",
        "attack",
        "replace_belt",
        "confirm_belt",
        "target_board",
        "target_belt",
        "flee_battle",
        "enter_dungeon",
        "continue_journey",
        "confirm_dungeon_complete",
    }
)
CANCEL_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "cancel_tile",
        "cancel_battle",
        "cancel_replace",
        "cancel_belt_confirm",
        "cancel_target",
        "cancel_shop_buy",
        "cancel_dialog",
        "return_to_menu",
    }
)


def _get_meta(state: dict[str, Any]) -> dict[str, Any]:
    """Extract the run meta dict safely."""
    meta = state.get("meta")
    return meta if isinstance(meta, dict) else {}


def _get_dungeon(state: dict[str, Any]) -> dict[str, Any]:
    """Extract the active dungeon dict safely."""
    dungeon = state.get("dungeon")
    return dungeon if isinstance(dungeon, dict) else {}


def _get_hero(state: dict[str, Any]) -> dict[str, Any]:
    """Extract the dungeon hero dict safely."""
    hero = _get_dungeon(state).get("hero")
    return hero if isinstance(hero, dict) else {}


def _get_board(state: dict[str, Any]) -> list[Any]:
    """Extract the dungeon 3x3 board list safely."""
    board = _get_dungeon(state).get("board")
    return board if isinstance(board, list) else []


def _get_belt_slots(state: dict[str, Any]) -> list[Any]:
    """Extract the dungeon belt slots list safely (StateSerializer emits dungeon.belt.slots)."""
    belt = _get_dungeon(state).get("belt")
    if isinstance(belt, dict) and isinstance(belt.get("slots"), list):
        return belt["slots"]
    if isinstance(belt, list):
        return belt
    return []


def _unwrap_board_tile(entry: Any) -> dict[str, Any] | None:
    """Unwrap a board slot entry ({slot, tile}) into its SerializeTileCore dict."""
    if not isinstance(entry, dict):
        return None
    inner = entry.get("tile")
    if isinstance(inner, dict):
        return inner
    return entry


def _extract_deck_counts(state: dict[str, Any]) -> tuple[int | None, int | None]:
    """Extract (deck_count, max_deck_size) from meta/screenData per StateSerializer."""
    meta = _get_meta(state)
    screen = state.get("screenData") if isinstance(state.get("screenData"), dict) else {}

    deck_count: int | None = None
    max_deck_size: int | None = None

    for container in (meta, screen):
        if deck_count is None:
            val = container.get("deckCount")
            if isinstance(val, int) and not isinstance(val, bool):
                deck_count = val
        if max_deck_size is None:
            val = container.get("maxDeckSize")
            if isinstance(val, int) and not isinstance(val, bool):
                max_deck_size = val

    if deck_count is None and isinstance(meta.get("heroDeck"), list):
        deck_count = len(meta["heroDeck"])

    return deck_count, max_deck_size


def _extract_dungeon_index(state: dict[str, Any]) -> int:
    """Extract currentDungeonIndex (or current dungeon tier) from meta."""
    meta = _get_meta(state)
    idx = meta.get("currentDungeonIndex")
    if isinstance(idx, int) and not isinstance(idx, bool):
        return idx
    dungeons_completed = meta.get("dungeonsCompleted")
    if isinstance(dungeons_completed, int) and not isinstance(dungeons_completed, bool):
        return dungeons_completed
    return 0


def _format_tile_cell(slot: int, entry: Any) -> str:
    """Format a single StateSerializer board slot ({slot, tile} or null) for display."""
    tile = _unwrap_board_tile(entry)
    if tile is None:
        return f"[{slot}] <empty>"

    name = tile.get("name") or tile.get("id") or "Unknown"
    ttype = tile.get("tileType") or "?"
    item_type = tile.get("itemType")
    type_label = f"{ttype}/{item_type}" if item_type else ttype
    parts = [f"[{slot}] {name} ({type_label})"]

    stats: list[str] = []
    monster = tile.get("monster")
    minion = tile.get("minion")
    if isinstance(monster, dict):
        hp = monster.get("hp")
        max_hp = monster.get("maxHp")
        atk_obj = monster.get("currentAttack")
        dmg = atk_obj.get("damage") if isinstance(atk_obj, dict) else None
        if hp is not None:
            stats.append(f"HP:{hp}/{max_hp}" if max_hp is not None else f"HP:{hp}")
        if dmg is not None:
            stats.append(f"ATK:{dmg}")
        if monster.get("isBoss"):
            stats.append("BOSS")
        elif monster.get("isElite"):
            stats.append("ELITE")
    elif isinstance(minion, dict):
        hp = minion.get("hp")
        atk = minion.get("attack")
        if hp is not None:
            stats.append(f"HP:{hp}")
        if atk is not None:
            stats.append(f"ATK:{atk}")
    else:
        cost = tile.get("goldCost")
        dmg = tile.get("damageAmount")
        blk = tile.get("blockAdded")
        if cost is not None and cost > 0:
            stats.append(f"${cost}")
        if dmg:
            stats.append(f"DMG:{dmg}")
        if blk:
            stats.append(f"BLK:{blk}")

    if tile.get("isDefended"):
        stats.append("DEF")
    if stats:
        parts.append(" ".join(stats))
    return " | ".join(parts)


def print_board_snapshot(state: dict[str, Any]) -> None:
    """Print a 3x3 human-readable snapshot of the dungeon board and hero stats."""
    hero = _get_hero(state)
    meta = _get_meta(state)
    dungeon = _get_dungeon(state)
    board = _get_board(state)
    print(
        f"Hero={meta.get('heroClass')} ({meta.get('heroName')}) "
        f"HP={hero.get('hp')}/{hero.get('maxHp')} "
        f"ATK={hero.get('attack', 0)} Block={hero.get('block', 0)} "
        f"Gold={dungeon.get('gold', '?')} Gems={meta.get('gems', '?')} "
        f"Seed={meta.get('seed')} Phase={state.get('phase')}"
    )
    print("Board (3x3):")
    for row in range(3):
        cells = [
            _format_tile_cell(row * 3 + col, board[row * 3 + col] if row * 3 + col < len(board) else None)
            for col in range(3)
        ]
        print("  " + "  ||  ".join(f"{c:<38}" for c in cells))


def is_terminal_state(state: dict[str, Any]) -> bool:
    """Return True if the run has reached RunOverVictory/RunOverDefeat/RunSummary."""
    phase = state.get("phase")
    if phase in TERMINAL_PHASES:
        return True
    legal_actions = state.get("legalActions") or []
    action_types = {a.get("type") for a in legal_actions if isinstance(a, dict)}
    return bool(action_types & TERMINAL_ACTION_TYPES)


def classify_run_outcome(state: dict[str, Any]) -> str:
    """Classify a terminal run state as 'victory' or 'defeat'."""
    phase = str(state.get("phase") or "")
    if phase in {"RunOverVictory", "Victory"}:
        return "victory"
    if phase in {"RunOverDefeat", "Defeat"}:
        return "defeat"

    screen = state.get("screenData") if isinstance(state.get("screenData"), dict) else {}
    meta = _get_meta(state)

    for container in (screen, meta):
        if isinstance(container.get("isVictory"), bool):
            return "victory" if container["isVictory"] else "defeat"

    hero = _get_hero(state)
    hp = hero.get("hp")
    if isinstance(hp, (int, float)) and hp <= 0:
        return "defeat"

    dungeons_done = meta.get("dungeonsCompleted")
    total_dungeons = meta.get("totalDungeons")
    if (
        isinstance(dungeons_done, int)
        and isinstance(total_dungeons, int)
        and total_dungeons > 0
        and dungeons_done >= total_dungeons
        and (not isinstance(hp, (int, float)) or hp > 0)
    ):
        return "victory"
    return "defeat"


def run_stage_2(client: KrumitClient, seed: int) -> dict[str, Any]:
    """Stage 2: State parity sanity check on a seeded Bruno run."""
    print(f"\n=== Stage 2: State Parity Sanity (seed={seed}) ===")
    client.new_run(hero="warrior", seed=seed, skip_map=True)
    state = client.wait_until_ready()

    meta = _get_meta(state)
    hero = _get_hero(state)
    board = _get_board(state)
    legal_actions = state.get("legalActions") or []

    assert meta.get("seed") == seed, f"Expected meta.seed=={seed}, got {meta.get('seed')!r}"
    assert meta.get("heroClass") == "warrior", (
        f"Expected meta.heroClass=='warrior', got {meta.get('heroClass')!r}"
    )
    assert hero.get("hp") == 10, f"Expected dungeon.hero.hp==10, got {hero.get('hp')!r}"
    assert len(board) == 9, f"Expected len(dungeon.board)==9, got {len(board)}"
    assert len(legal_actions) > 0, "Expected non-empty legalActions"

    print_board_snapshot(state)
    print(f"Stage 2 PASSED (legalActions={len(legal_actions)})")
    return state


def _pick_illegal_action(legal_actions: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose a definitively illegal action given the current legalActions list."""
    legal_serialized = {json.dumps(a, sort_keys=True) for a in legal_actions}
    candidates = [
        {"type": "attack"},
        {"type": "acquire_tile"},
        {"type": "confirm_dungeon_complete"},
        {"type": "continue_run_over"},
        {"type": "select_board", "slot": 99},
    ]
    for candidate in candidates:
        if json.dumps(candidate, sort_keys=True) not in legal_serialized:
            return candidate
    return {"type": "nonexistent_illegal_action"}


def run_stage_3(client: KrumitClient, initial_state: dict[str, Any]) -> None:
    """Stage 3: Legal action dispatch and illegal action rejection."""
    print("\n=== Stage 3: Action Dispatch & Rejection ===")
    legal_actions = initial_state.get("legalActions") or []
    assert legal_actions, "Stage 3 requires at least 1 legal action"

    select_actions = [a for a in legal_actions if a.get("type") == "select_board"]
    chosen_action = select_actions[0] if select_actions else legal_actions[0]

    print(f"Dispatching legal action: {chosen_action}")
    act_resp = client.act(chosen_action)
    assert act_resp.get("ok") is True, f"Expected ok=True for legal action, got {act_resp!r}"

    post_state = client.wait_until_ready(initial_phase=initial_state.get("phase"))
    state_changed = (
        post_state.get("phase") != initial_state.get("phase")
        or post_state.get("legalActions") != initial_state.get("legalActions")
        or post_state.get("dungeon") != initial_state.get("dungeon")
        or post_state.get("screenData") != initial_state.get("screenData")
    )
    assert state_changed, "Expected game state to change after dispatching legal action"
    print(f"Post-action phase: {post_state.get('phase')!r}, legalActions={len(post_state.get('legalActions') or [])}")

    illegal_action = _pick_illegal_action(post_state.get("legalActions") or [])
    print(f"Dispatching intentionally illegal action: {illegal_action}")
    illegal_resp = client.act(illegal_action)
    assert illegal_resp.get("ok") is False, (
        f"Expected ok=False for illegal action {illegal_action!r}, got {illegal_resp!r}"
    )

    after_illegal = client.get_state()
    assert after_illegal.get("ok") is True, f"State corrupted after illegal action: {after_illegal!r}"
    assert after_illegal.get("phase") == post_state.get("phase"), (
        f"Phase mutated by illegal action: {post_state.get('phase')!r} -> {after_illegal.get('phase')!r}"
    )
    assert after_illegal.get("legalActions") == post_state.get("legalActions"), (
        "legalActions mutated by illegal action"
    )
    assert _get_hero(after_illegal).get("hp") == _get_hero(post_state).get("hp"), (
        "Hero HP mutated by illegal action"
    )
    print(f"Stage 3 PASSED (rejection error: {illegal_resp.get('error')!r})")


@dataclass
class SmartRandomPolicy:
    """Loop-free smart-random Bruno policy aligned with StateSerializer.cs fields."""

    rng: random.Random
    toggled_slots: set[int] = field(default_factory=set)
    visited_shop_this_stop: bool = False
    visited_deck_this_stop: bool = False
    shop_rerolls_this_visit: int = 0
    last_dungeon_idx: int = -1
    last_phase: str | None = None

    def _sync_context(self, state: dict[str, Any]) -> None:
        """Reset per-dungeon and per-phase anti-loop trackers when state advances."""
        dungeon_idx = _extract_dungeon_index(state)
        if dungeon_idx != self.last_dungeon_idx:
            self.last_dungeon_idx = dungeon_idx
            self.visited_shop_this_stop = False
            self.visited_deck_this_stop = False
            self.shop_rerolls_this_visit = 0
            self.toggled_slots.clear()

        phase = state.get("phase")
        if phase == "ActiveDungeonBoard":
            self.visited_shop_this_stop = False
            self.visited_deck_this_stop = False
            if self.last_phase == "ActiveBattle":
                self.toggled_slots.clear()
        self.last_phase = phase if isinstance(phase, str) else None

    def _record_action_side_effects(self, action: dict[str, Any]) -> None:
        """Update internal loop guards for the selected action."""
        atype = action.get("type")
        if atype == "toggle_belt" and isinstance(action.get("slot"), int):
            self.toggled_slots.add(action["slot"])
        elif atype in PROGRESS_ACTION_TYPES:
            self.toggled_slots.clear()
        elif atype == "open_shop":
            self.visited_shop_this_stop = True
            self.shop_rerolls_this_visit = 0
        elif atype == "shop_reroll":
            self.shop_rerolls_this_visit += 1
        elif atype == "open_deck":
            self.visited_deck_this_stop = True

    def _useful_belt_toggle(
        self,
        state: dict[str, Any],
        toggle_actions: list[dict[str, Any]],
        *,
        in_battle: bool,
    ) -> dict[str, Any] | None:
        """Return an un-toggled belt equipment/item action if helpful before attacking."""
        belt_slots = _get_belt_slots(state)
        hero = _get_hero(state)
        candidates: list[dict[str, Any]] = []
        priority_equip: list[dict[str, Any]] = []

        for action in toggle_actions:
            slot = action.get("slot")
            if not isinstance(slot, int) or slot in self.toggled_slots:
                continue
            entry = (
                belt_slots[slot]
                if 0 <= slot < len(belt_slots) and isinstance(belt_slots[slot], dict)
                else {}
            )
            if entry.get("isSelected") or not entry.get("canActivate", True):
                continue

            tile = entry.get("tile") if isinstance(entry.get("tile"), dict) else {}
            item_type = str(tile.get("itemType") or "").lower()
            tile_type = str(tile.get("tileType") or "").lower()
            is_equip = item_type in {"weapon", "armor", "shield", "equipment"} or (
                tile_type == "item" and (tile.get("damageAmount", 0) > 0 or tile.get("blockAdded", 0) > 0)
            )

            if is_equip:
                priority_equip.append(action)
            elif in_battle:
                candidates.append(action)
            elif (hero.get("attack", 0) == 0) and tile.get("canUseOutOfBattle", True):
                candidates.append(action)

        if priority_equip:
            return self.rng.choice(priority_equip)
        if candidates:
            return self.rng.choice(candidates)
        return None

    def _choose_board_action(
        self,
        state: dict[str, Any],
        select_actions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Select a board slot prioritizing affordable items or non-monsters at low HP."""
        board = _get_board(state)
        hero = _get_hero(state)
        dungeon = _get_dungeon(state)
        hp = hero.get("hp")
        max_hp = hero.get("maxHp")
        gold = dungeon.get("gold")
        low_hp = (
            isinstance(hp, (int, float))
            and isinstance(max_hp, (int, float))
            and max_hp > 0
            and (hp <= 4 or hp <= 0.4 * max_hp)
        )

        affordable_items: list[dict[str, Any]] = []
        other_items: list[dict[str, Any]] = []
        non_boss_monsters: list[dict[str, Any]] = []
        boss_monsters: list[dict[str, Any]] = []

        for action in select_actions:
            slot = action.get("slot")
            entry = board[slot] if isinstance(slot, int) and 0 <= slot < len(board) else None
            tile = _unwrap_board_tile(entry)
            if tile is None:
                other_items.append(action)
                continue

            monster = tile.get("monster")
            is_monster = tile.get("tileType") == "Monster" or isinstance(monster, dict)
            if is_monster:
                if isinstance(monster, dict) and monster.get("isBoss"):
                    boss_monsters.append(action)
                else:
                    non_boss_monsters.append(action)
            else:
                cost = tile.get("goldCost", 0)
                if tile.get("isAcquireable", True) and (
                    cost is None or (isinstance(gold, (int, float)) and cost <= gold)
                ):
                    affordable_items.append(action)
                else:
                    other_items.append(action)

        if low_hp and (affordable_items or other_items):
            return self.rng.choice(affordable_items or other_items)
        if affordable_items and self.rng.random() < 0.7:
            return self.rng.choice(affordable_items)
        non_boss_pool = affordable_items + non_boss_monsters + other_items
        if non_boss_pool:
            return self.rng.choice(non_boss_pool)
        return self.rng.choice(boss_monsters or select_actions)

    def _choose_tile_action(
        self,
        state: dict[str, Any],
        by_type: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        """Acquire affordable items or discard when low HP (never looping cancel_tile)."""
        hero = _get_hero(state)
        hp = hero.get("hp")
        max_hp = hero.get("maxHp")
        low_hp = (
            isinstance(hp, (int, float))
            and isinstance(max_hp, (int, float))
            and max_hp > 0
            and (hp <= 4 or hp <= 0.4 * max_hp)
        )
        screen = state.get("screenData") if isinstance(state.get("screenData"), dict) else {}
        tile = screen.get("tile") if isinstance(screen.get("tile"), dict) else {}
        acquire_heal = screen.get("acquireHealthDelta", 0) or 0
        discard_heal = screen.get("discardHealthReward", 0) or 0
        item_type = str(tile.get("itemType") or "").lower()
        tile_desc = str(tile.get("description") or "").lower()
        is_defensive_or_heal = (
            acquire_heal > 0
            or (tile.get("blockAdded", 0) or 0) > 0
            or item_type in {"armor", "shield", "potion"}
            or any(k in tile_desc for k in ("heal", "armor", "block"))
        )

        acquire = by_type.get("acquire_tile", [])
        discard = by_type.get("discard_tile", [])

        if acquire and discard:
            if low_hp and (discard_heal > 0 or not is_defensive_or_heal):
                return discard[0]
            if self.rng.random() < 0.85:
                return acquire[0]
            return discard[0]
        if acquire:
            return acquire[0]
        if discard:
            return discard[0]
        return by_type["cancel_tile"][0]

    def choose_action(self, state: dict[str, Any]) -> dict[str, Any]:
        """Choose the next legal action to progress the run without looping."""
        self._sync_context(state)
        legal_actions: list[dict[str, Any]] = [
            a for a in (state.get("legalActions") or []) if isinstance(a, dict)
        ]
        if not legal_actions:
            raise ValueError("choose_action called with empty legalActions")

        by_type: dict[str, list[dict[str, Any]]] = {}
        for action in legal_actions:
            by_type.setdefault(str(action.get("type")), []).append(action)

        chosen = self._select_action_impl(state, legal_actions, by_type)
        self._record_action_side_effects(chosen)
        return chosen

    def _select_action_impl(
        self,
        state: dict[str, Any],
        legal_actions: list[dict[str, Any]],
        by_type: dict[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        for immediate_type in (
            "dismiss_modal",
            "confirm_dialog",
            "confirm_dungeon_complete",
            "enter_dungeon",
            "confirm_shop_buy",
        ):
            if immediate_type in by_type:
                return by_type[immediate_type][0]

        if "confirm_belt" in by_type:
            return self.rng.choice(by_type["confirm_belt"])
        if "target_board" in by_type:
            return self.rng.choice(by_type["target_board"])
        if "target_belt" in by_type:
            return self.rng.choice(by_type["target_belt"])
        if "replace_belt" in by_type:
            return self.rng.choice(by_type["replace_belt"])

        if "attack" in by_type:
            if "toggle_belt" in by_type:
                toggle = self._useful_belt_toggle(state, by_type["toggle_belt"], in_battle=True)
                if toggle is not None:
                    return toggle
            return by_type["attack"][0]

        if "acquire_tile" in by_type or "discard_tile" in by_type:
            return self._choose_tile_action(state, by_type)

        if "select_board" in by_type:
            if "toggle_belt" in by_type:
                toggle = self._useful_belt_toggle(state, by_type["toggle_belt"], in_battle=False)
                if toggle is not None:
                    return toggle
            return self._choose_board_action(state, by_type["select_board"])

        meta = _get_meta(state)
        deck_size, max_deck_size = _extract_deck_counts(state)
        deck_over_limit = (
            deck_size is not None and max_deck_size is not None and deck_size > max_deck_size
        )
        deck_at_or_over = (
            deck_size is not None and max_deck_size is not None and deck_size >= max_deck_size
        )
        deck_invalid = meta.get("isDeckValid") is False or deck_over_limit

        if "pick_treasure" in by_type:
            return self.rng.choice(by_type["pick_treasure"])
        if "pick_perk" in by_type:
            return self.rng.choice(by_type["pick_perk"])
        if "pick_draft" in by_type:
            if deck_at_or_over and "skip_draft" in by_type:
                return by_type["skip_draft"][0]
            return self.rng.choice(by_type["pick_draft"])

        if "shop_buy" in by_type or "close_shop" in by_type:
            if "shop_buy" in by_type and not deck_at_or_over and self.rng.random() < 0.75:
                return self.rng.choice(by_type["shop_buy"])
            if "shop_reroll" in by_type and self.shop_rerolls_this_visit < 1:
                return by_type["shop_reroll"][0]
            if "close_shop" in by_type:
                return by_type["close_shop"][0]

        if "deck_trash" in by_type or "close_deck" in by_type:
            if "deck_trash" in by_type and deck_over_limit:
                return self.rng.choice(by_type["deck_trash"])
            if "close_deck" in by_type:
                return by_type["close_deck"][0]

        if "open_treasure" in by_type:
            return by_type["open_treasure"][0]
        if "open_perk" in by_type:
            return by_type["open_perk"][0]
        if "open_deck" in by_type and (deck_invalid or (not self.visited_deck_this_stop and deck_over_limit)):
            return by_type["open_deck"][0]
        if "open_shop" in by_type and not self.visited_shop_this_stop:
            return by_type["open_shop"][0]
        if "continue_journey" in by_type:
            return by_type["continue_journey"][0]

        non_cancel = [a for a in legal_actions if a.get("type") not in CANCEL_ACTION_TYPES]
        pool = non_cancel if non_cancel else legal_actions
        return self.rng.choice(pool)


_MAX_CONSECUTIVE_ACT_RETRIES = 5


def _is_transient_act_error(error: Any) -> bool:
    """Return True if an /act error indicates a transient busy or phase-transition race."""
    low = str(error or "").lower()
    return "busy" in low or "invalid action" in low


def _states_match(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Return True if two serialized states have identical gameplay fields."""
    return (
        a.get("phase") == b.get("phase")
        and a.get("legalActions") == b.get("legalActions")
        and a.get("dungeon") == b.get("dungeon")
        and a.get("screenData") == b.get("screenData")
        and a.get("meta") == b.get("meta")
    )


def _write_replay_step(
    replay_fp: Any,
    *,
    step_idx: int,
    pre_state: dict[str, Any],
    action: dict[str, Any],
    act_response: dict[str, Any],
    post_state: dict[str, Any],
) -> None:
    """Append one step record to a JSONL replay file."""
    replay_fp.write(
        json.dumps(
            {
                "step_idx": step_idx,
                "pre_state": pre_state,
                "action": action,
                "act_response": act_response,
                "post_state": post_state,
            },
            ensure_ascii=False,
        )
        + "\n"
    )


def run_single_soak_game(
    client: KrumitClient,
    seed: int,
    max_steps: int,
    replay_dir: Path,
) -> dict[str, Any]:
    """Execute one full Bruno run from start to Victory/Defeat and write JSONL replay."""
    replay_dir.mkdir(parents=True, exist_ok=True)
    replay_path = replay_dir / f"bruno_seed_{seed}.jsonl"

    client.new_run(hero="warrior", seed=seed, skip_map=True)
    state = client.wait_until_ready()

    policy = SmartRandomPolicy(rng=random.Random(seed))
    max_dungeon = _extract_dungeon_index(state)
    steps = 0
    consecutive_retries = 0
    error: str | None = None
    outcome = "incomplete"

    with open(replay_path, "w", encoding="utf-8") as replay_fp:
        while steps < max_steps:
            max_dungeon = max(max_dungeon, _extract_dungeon_index(state))
            if is_terminal_state(state):
                outcome = classify_run_outcome(state)
                break

            action = policy.choose_action(state)
            act_resp = client.act(action)
            if not act_resp.get("ok"):
                err_msg = act_resp.get("error")
                if _is_transient_act_error(err_msg) and consecutive_retries < _MAX_CONSECUTIVE_ACT_RETRIES:
                    consecutive_retries += 1
                    time.sleep(0.05)
                    state = client.wait_until_ready()
                    continue

                error = f"step {steps}: action {action!r} failed: {err_msg!r}"
                post_state = client.get_state()
                _write_replay_step(
                    replay_fp,
                    step_idx=steps,
                    pre_state=state,
                    action=action,
                    act_response=act_resp,
                    post_state=post_state,
                )
                break

            consecutive_retries = 0
            post_state = client.wait_until_ready(initial_phase=state.get("phase"))
            if _states_match(state, post_state):
                time.sleep(0.05)
                post_state = client.wait_until_ready(initial_phase=state.get("phase"))

            _write_replay_step(
                replay_fp,
                step_idx=steps,
                pre_state=state,
                action=action,
                act_response=act_resp,
                post_state=post_state,
            )
            steps += 1
            state = post_state
            max_dungeon = max(max_dungeon, _extract_dungeon_index(state))

            if is_terminal_state(state):
                outcome = classify_run_outcome(state)
                break
        else:
            error = f"reached max_steps_per_run ({max_steps}) without terminal state"

    return {
        "seed": seed,
        "outcome": outcome,
        "steps": steps,
        "max_dungeon": max_dungeon,
        "error": error,
        "replay_path": str(replay_path),
    }


def run_stage_4(
    client: KrumitClient,
    *,
    runs: int,
    seed_start: int,
    max_steps_per_run: int,
    replay_dir: Path,
) -> tuple[bool, list[dict[str, Any]]]:
    """Stage 4: Automated multi-run Bruno soak test."""
    print(f"\n=== Stage 4: Multi-Run Soak Test (runs={runs}, seed_start={seed_start}) ===")
    results: list[dict[str, Any]] = []
    start_t = time.monotonic()

    for i in range(runs):
        seed = seed_start + i
        try:
            res = run_single_soak_game(
                client=client,
                seed=seed,
                max_steps=max_steps_per_run,
                replay_dir=replay_dir,
            )
        except (TimeoutError, KrumitBridgeError, AssertionError, ValueError) as exc:
            res = {
                "seed": seed,
                "outcome": "error",
                "steps": 0,
                "max_dungeon": 0,
                "error": str(exc),
                "replay_path": str(replay_dir / f"bruno_seed_{seed}.jsonl"),
            }

        results.append(res)
        status = res["outcome"].upper()
        err_suffix = f" error={res['error']}" if res["error"] else ""
        print(
            f"  Run {i + 1}/{runs} seed={seed}: {status} "
            f"(steps={res['steps']}, max_dungeon={res['max_dungeon']}){err_suffix}"
        )

    elapsed = max(time.monotonic() - start_t, 1e-6)
    completed = sum(1 for r in results if r["outcome"] in {"victory", "defeat"} and not r["error"])
    victories = sum(1 for r in results if r["outcome"] == "victory")
    defeats = sum(1 for r in results if r["outcome"] == "defeat")
    max_dungeon = max((r["max_dungeon"] for r in results), default=0)
    total_steps = sum(r["steps"] for r in results)
    errors = [r for r in results if r["error"] or r["outcome"] not in {"victory", "defeat"}]

    print("\n=== Soak Test Summary ===")
    print(f"Runs completed:   {completed}/{runs}")
    print(f"Victories:        {victories}")
    print(f"Defeats:          {defeats}")
    print(f"Max dungeon:      {max_dungeon}")
    print(f"Total steps:      {total_steps}")
    print(f"Average steps/s:  {total_steps / elapsed:.2f}")
    print(f"Timeouts/Errors:  {len(errors)}")
    for e in errors:
        print(f"  - seed={e['seed']} outcome={e['outcome']}: {e['error']}")

    all_clean = completed == runs and len(errors) == 0
    return all_clean, results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Stages 2-4 verification and soak testing."""
    parser = argparse.ArgumentParser(
        description="Run Stages 2-4 live verification and Bruno soak tests against KrumitBridge."
    )
    parser.add_argument("--runs", type=int, default=10, help="Number of soak test runs (default: 10).")
    parser.add_argument("--seed-start", type=int, default=1000, help="Starting seed (default: 1000).")
    parser.add_argument(
        "--time-scale", type=float, default=8.0, help="Unity Time.timeScale (default: 8.0)."
    )
    parser.add_argument(
        "--animation-speed",
        type=float,
        default=10.0,
        help="Game animation speed multiplier (default: 10.0).",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch the game headlessly before testing and stop it afterward.",
    )
    parser.add_argument(
        "--max-steps-per-run",
        type=int,
        default=600,
        help="Maximum steps allowed per soak run (default: 600).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"KrumitBridge base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=PROJECT_ROOT / "logs" / "replays",
        help="Directory to write JSONL replays (default: logs/replays/).",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=PROJECT_ROOT / "logs" / "krumit_soak_headless.log",
        help="Unity -logFile path when --launch is used.",
    )
    parser.add_argument(
        "--server-timeout",
        type=float,
        default=45.0,
        help="Seconds to wait for bridge startup (default: 45.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Execute Stages 2, 3, and 4 sequentially and return 0 only if all pass."""
    args = parse_args(argv)
    ctx = launch_headless_game(log_path=args.log_path) if args.launch else nullcontext()

    with ctx, KrumitClient(base_url=args.base_url) as client:
        health = client.wait_for_server(timeout=args.server_timeout)
        print(
            f"Connected to KrumitBridge: plugin={health.get('plugin')} "
            f"version={health.get('version')} scene={health.get('scene')}"
        )
        client.set_speed(
            time_scale=args.time_scale,
            animation_speed=args.animation_speed,
            skip_tutorials=True,
        )

        stage2_state = run_stage_2(client, seed=args.seed_start)
        run_stage_3(client, stage2_state)
        all_clean, _ = run_stage_4(
            client,
            runs=args.runs,
            seed_start=args.seed_start,
            max_steps_per_run=args.max_steps_per_run,
            replay_dir=args.replay_dir,
        )

    return 0 if all_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
