"""Unit invariant and optional live-bridge parity tests for Prestige 0..9 (Bruno P9, Hero Level 5)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.engine import KrumitSimulator
from sim.models import Catalog


def test_prestige9_unit_invariants() -> None:
    catalog = Catalog.load()
    sim = KrumitSimulator(catalog=catalog, hero_level=5, prestige_level=9)
    state = sim.reset(seed=1000, hero="warrior", hero_level=5, prestige_level=9)

    # P1 (10 - 2 = 8 Max HP) + P6 (StartDungeonDamaged: 8 // 2 = 4 HP)
    assert state["meta"]["prestigeLevel"] == 9
    d = state["dungeon"]
    assert d is not None
    assert d["hero"]["maxHp"] == 8, f"Expected P1 maxHp=8, got {d['hero']['maxHp']}"
    assert d["hero"]["hp"] == 4, f"Expected P6 start hp=4, got {d['hero']['hp']}"

    # Clone preserves prestige_level and hero_level
    cloned = sim.clone()
    assert cloned.prestige_level == 9
    assert cloned.hero_level == 5
    assert cloned.get_state() == state

    # P4 (MonsterMaxHpBooster: +1 HP on board & deck monsters) + P8 (BossMaxHpBooster: +20% on deck boss)
    assert sim.dungeon is not None and sim.meta is not None
    for bt in sim.dungeon.board.all_monsters():
        base_hp = catalog.monsters_by_id[bt.id]["maxHp"]
        assert bt.hp.max == base_hp + 1 and bt.hp.current == base_hp + 1, (
            f"Board monster {bt.id} expected {base_hp + 1}, got {bt.hp.current}/{bt.hp.max}"
        )
    boss_count = 0
    for dt in sim.dungeon.dungeon_deck:
        if not dt.is_monster:
            continue
        base_hp = catalog.monsters_by_id[dt.id]["maxHp"]
        after_p4 = base_hp + 1
        if dt.is_boss:
            boss_count += 1
            expected = after_p4 + int(after_p4 * 0.2)
        else:
            expected = after_p4
        assert dt.hp.max == expected and dt.hp.current == expected, (
            f"Deck monster {dt.id} (boss={dt.is_boss}) expected {expected}, got {dt.hp.current}/{dt.hp.max}"
        )

    # P5 (ModifyHealthFromDiscarding(-1): base +2 -> +1 HP when discarding a non-monster/non-blessing tile)
    discard_slot = next(
        i
        for i, t in enumerate(sim.dungeon.board.tiles)
        if t is not None and t.is_discardable and not t.is_monster and not t.is_blessing
    )
    sim.step({"type": "select_board", "slot": discard_slot})
    post_discard, _, _, _ = sim.step({"type": "discard_tile"})
    assert post_discard["dungeon"]["hero"]["hp"] == 5, (
        f"Expected P5 discard heal 4 -> 5 (+1 HP), got {post_discard['dungeon']['hero']['hp']}"
    )

    # P2 (ModifyShopCost(+5): Common=20, Rare=30, Epic=45)
    for tid in catalog.all_tile_ids:
        entry = catalog.card_pools.entry_for_tile_id(tid)
        if entry.rarity in (0, 1, 2):
            expected_p0 = {0: 15, 1: 25, 2: 40}[entry.rarity]
            assert catalog.shop_cost_for_tile_id(tid, prestige_level=0) == expected_p0
            assert catalog.shop_cost_for_tile_id(tid, prestige_level=9) == expected_p0 + 5

    # Verify Shop, MintBoxReward (P9: 2 of 3), and PerkSelection (P9: 3 of 4)
    # Complete Dungeon 0 synthetically on a cloned sim to enter rewards & shop
    rs = sim.clone()
    assert rs.dungeon is not None
    rs.dungeon.dungeon_deck = [t for t in rs.dungeon.dungeon_deck if not t.is_monster]
    rs.dungeon.board.tiles = [None] * 9
    rs.dungeon.board.tiles[6] = rs._make_tile("Skeleton")
    rs.dungeon.board.tiles[6].hp.set(1)
    rs.step({"type": "select_board", "slot": 6})
    rs.step({"type": "attack"})
    assert rs.phase == "DungeonCompleteBanner"
    rs.step({"type": "confirm_dungeon_complete"})
    assert rs.phase == "PostDungeonRewardHub"

    # MintBoxReward (P9: 3 rolled, 2 selectable)
    s_mint, _, _, _ = rs.step({"type": "open_treasure"})
    assert s_mint["phase"] == "MintBoxReward"
    assert s_mint["screenData"]["numSelections"] == 2
    assert len(s_mint["screenData"]["items"]) == 3
    assert [it["prohibited"] for it in s_mint["screenData"]["items"]] == [False, False, True]
    pick_indices = [a["index"] for a in rs.legal_actions() if a["type"] == "pick_treasure"]
    assert pick_indices == [0, 1], f"Expected pick_treasure [0, 1], got {pick_indices}"
    # Prohibited index 2 must not add card
    deck_before = len(rs.meta.hero_deck)
    rs_bad = rs.clone()
    rs_bad.step({"type": "pick_treasure", "index": 2})
    assert len(rs_bad.meta.hero_deck) == deck_before
    rs.step({"type": "pick_treasure", "index": 0})
    assert len(rs.meta.hero_deck) == deck_before + 1

    # PerkSelection (P9: 4 rolled, 3 selectable)
    s_perk, _, _, _ = rs.step({"type": "open_perk"})
    assert s_perk["phase"] == "PerkSelection"
    assert s_perk["screenData"]["numSelections"] == 3
    assert len(s_perk["screenData"]["perks"]) == 4
    assert [pk["prohibited"] for pk in s_perk["screenData"]["perks"]] == [False, False, False, True]
    perk_indices = [a["index"] for a in rs.legal_actions() if a["type"] == "pick_perk"]
    assert perk_indices == [0, 1, 2], f"Expected pick_perk [0, 1, 2], got {perk_indices}"
    # Prohibited index 3 must not add perk
    perks_before = len(rs.meta.hero.perks)
    rs_bad_p = rs.clone()
    rs_bad_p.step({"type": "pick_perk", "index": 3})
    assert len(rs_bad_p.meta.hero.perks) == perks_before
    rs.step({"type": "pick_perk", "index": 0})
    assert len(rs.meta.hero.perks) == perks_before + 1

    # Shop prices include +5 (P2)
    assert rs.phase == "BetweenDungeonHub"
    s_shop, _, _, _ = rs.step({"type": "open_shop"})
    for item in s_shop["screenData"]["items"]:
        if item is not None:
            expected_cost = catalog.shop_cost_for_tile_id(item["tile"]["id"], prestige_level=9)
            assert item["gemCost"] == expected_cost
            assert expected_cost in (20, 30, 45)
    rs.step({"type": "close_shop"})

    # P3 (Dungeon 1 adds 2 curses to hero_deck & dungeon_deck)
    hero_deck_before_d1 = len(rs.meta.hero_deck)
    rs.step({"type": "continue_journey"})
    assert rs.phase == "JourneyMap"
    s_d1, _, _, _ = rs.step({"type": "enter_dungeon"})
    assert rs.meta.current_dungeon_index == 1
    assert len(rs.meta.hero_deck) == hero_deck_before_d1 + 2
    assert all(t.is_curse for t in rs.meta.hero_deck[-2:])
    assert s_d1["dungeon"]["hero"]["maxHp"] == 8
    assert s_d1["dungeon"]["hero"]["hp"] == 4

    # P7 (Dungeon 2 adds 2 more curses)
    rs.dungeon.dungeon_deck = [t for t in rs.dungeon.dungeon_deck if not t.is_monster]
    rs.dungeon.board.tiles = [None] * 9
    rs.dungeon.board.tiles[6] = rs._make_tile("Skeleton")
    rs.dungeon.board.tiles[6].hp.set(1)
    rs.step({"type": "select_board", "slot": 6})
    rs.step({"type": "attack"})
    rs.step({"type": "confirm_dungeon_complete"})
    rs.step({"type": "open_treasure"})
    rs.step({"type": "skip_treasure"})
    rs.step({"type": "open_perk"})
    rs.step({"type": "skip_perk"})
    hero_deck_before_d2 = len(rs.meta.hero_deck)
    rs.step({"type": "continue_journey"})
    s_d2, _, _, _ = rs.step({"type": "enter_dungeon"})
    assert rs.meta.current_dungeon_index == 2
    assert len(rs.meta.hero_deck) == hero_deck_before_d2 + 2
    assert all(t.is_curse for t in rs.meta.hero_deck[-2:])
    assert s_d2["dungeon"]["hero"]["maxHp"] == 8
    assert s_d2["dungeon"]["hero"]["hp"] == 4

    # Tier 2 always has a boss: verify P4 (+1) then P8 (+20%) on Dungeon 2 boss
    boss_found = 0
    for dt in rs.dungeon.dungeon_deck:
        if dt.is_monster and dt.is_boss:
            boss_found += 1
            base_hp = catalog.monsters_by_id[dt.id]["maxHp"]
            after_p4 = base_hp + 1
            expected = after_p4 + int(after_p4 * 0.2)
            assert dt.hp.max == expected and dt.hp.current == expected, (
                f"Dungeon 2 boss {dt.id} expected {expected}, got {dt.hp.current}/{dt.hp.max}"
            )
    assert boss_found == 1, f"Expected 1 boss in Tier 2 deck, found {boss_found}"

    # Reset back to prestige 0 restores P0 invariants
    s_p0 = sim.reset(seed=1000, hero="warrior", hero_level=3, prestige_level=0)
    assert s_p0["meta"]["prestigeLevel"] == 0
    assert s_p0["dungeon"]["hero"]["maxHp"] == 10
    assert s_p0["dungeon"]["hero"]["hp"] == 10

    print("[PASS] Prestige 0..9 unit invariants verified (P1-P9 all exact)")


def run_live_prestige9_parity(seed: int = 2000) -> None:
    """Compare Prestige 9 Bruno (hero_level=5) live against headless krumit.app."""
    from client.krumit_client import KrumitClient, launch_headless_game
    from tests.test_oracle_coverage import diff_states

    catalog = Catalog.load()
    sim = KrumitSimulator(catalog=catalog, hero_level=5, prestige_level=9)
    sim_state = sim.reset(seed=seed, hero="warrior", hero_level=5, prestige_level=9)

    with launch_headless_game(log_path=ROOT_DIR / "logs" / "prestige9_headless.log") as _proc:
        with KrumitClient(timeout=15.0) as client:
            client.wait_for_server(timeout=45.0)
            client.set_speed(time_scale=8.0, animation_speed=10.0, skip_tutorials=True)

            resp = client._request(
                "POST",
                "/new_run",
                json_body={
                    "hero": "warrior",
                    "seed": seed,
                    "prestige": 9,
                    "heroLevel": 5,
                    "skipMap": True,
                },
            )
            assert resp.get("ok"), f"/new_run failed: {resp}"
            time.sleep(0.15)
            rec_state = client.wait_until_ready(timeout=20.0)

            assert rec_state["meta"]["prestigeLevel"] == 9, (
                f"Bridge did not launch Prestige 9: meta.prestigeLevel={rec_state['meta']['prestigeLevel']}"
            )
            assert sim_state["meta"]["currentDungeonId"] == rec_state["meta"]["currentDungeonId"]
            diffs = diff_states(sim_state, rec_state)
            assert not diffs, f"Initial P9 mismatch (seed={seed}): {diffs}"

            # Exercise P5 discard + P4 monster battle parity
            discard_slot = next(
                i
                for i, t in enumerate(sim.dungeon.board.tiles)
                if t is not None and t.is_discardable and not t.is_monster and not t.is_blessing
            )
            monster_slot = next(
                i for i, t in enumerate(sim.dungeon.board.tiles) if t is not None and t.is_monster
            )
            actions = [
                {"type": "select_board", "slot": discard_slot},
                {"type": "discard_tile"},
                {"type": "select_board", "slot": monster_slot},
                {"type": "attack"},
            ]
            for i, act in enumerate(actions):
                if act["type"] in ("discard_tile", "acquire_tile", "confirm_belt"):
                    time.sleep(1.05)
                act_resp = client.act(act)
                assert act_resp.get("ok", True), f"Step {i} {act} rejected: {act_resp}"
                time.sleep(0.12)
                rec_state = client.wait_until_ready(timeout=15.0)
                sim_state, _, _, _ = sim.step(act)
                diffs = diff_states(sim_state, rec_state)
                assert not diffs, f"Step {i} {act} mismatch: {diffs}"

            print(f"[PASS] Live Prestige 9 parity matched on seed={seed} (init + {len(actions)} steps)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prestige 9 parity verification")
    parser.add_argument("--live", action="store_true", help="Also run live comparison against headless krumit.app")
    parser.add_argument("--seed", type=int, default=2000, help="Seed for --live run")
    args = parser.parse_args()

    test_prestige9_unit_invariants()
    if args.live:
        run_live_prestige9_parity(seed=args.seed)
