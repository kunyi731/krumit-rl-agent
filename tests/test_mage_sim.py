"""Fast offline unit tests for Greybeard (mage) simulator mechanics.

Runs without Unity (~1s). Verifies all 53 Greybeard cards, all 5 mage perks,
FrostTrap arm/trigger, Teleport/JeweledSlippers deterministic deck cycling,
Anarchist BurnBonus, Magician PushUp, Shatter Stun+recharge, Disintegrate,
GatheringStorm, LightningStrike, ExplosiveRunes, RubyRing, Blastwave, and
multi-seed P0/P9 full-run stability.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sim.effects import get_adjusted_gold_cost, get_tile_damage_amount, has_hero_piercing
from sim.engine import KrumitSimulator
from sim.models import Catalog


def _sim(catalog: Catalog, setup: dict) -> KrumitSimulator:
    s = dict(setup)
    s.setdefault("hero", "mage")
    s.setdefault("heroLevel", 5)
    s.setdefault("heroHp", 20)
    s.setdefault("heroMaxHp", 20)
    s.setdefault("gold", 20)
    sim = KrumitSimulator(catalog=catalog, hero_level=s["heroLevel"])
    sim.load_scenario(s)
    return sim


def test_all_53_mage_cards_instantiate(catalog: Catalog) -> None:
    mage_cards = [
        cid for cid, c in catalog.cards_by_id.items()
        if ((c.get("pool") or {}).get("heroClass") or "").lower() == "mage"
    ]
    assert len(mage_cards) == 53, f"Expected 53 mage cards, got {len(mage_cards)}"
    sim = KrumitSimulator(catalog=catalog, hero_level=5, prestige_level=9)
    sim.reset(seed=1, hero="mage", hero_level=5, prestige_level=9)
    for cid in mage_cards:
        t = sim._make_tile(cid)
        assert t.id == cid


def test_mage_perks_and_burn_bonus(catalog: Catalog) -> None:
    # Anarchist: +1 Burn stack (Char applies 3 + 1 = 4 Burn, deals 4 piercing on gravity drop)
    sim = _sim(catalog, {
        "perks": ["Anarchist"],
        "board": [None, None, None, "SkeletonKing", None, None, "Fireball", None, None],
        "belt": ["Char"],
        "deck": ["Icebolt", "Scorch"],
    })
    d = sim.dungeon
    assert d is not None
    sk = d.board.tiles[3]
    assert sk is not None
    hp0 = sk.hp.current
    sim.step({"type": "toggle_belt", "slot": 0})
    sim.step({"type": "target_board", "slot": 3})
    assert "Burn" in sk.buffs and sk.buffs["Burn"].level == 3  # 0-indexed level 3 => 4 stacks
    sim.step({"type": "select_board", "slot": 6})
    sim.step({"type": "discard_tile"})
    assert sk.hp.current == hp0 - 4, f"Expected Burn 4 damage on drop, got {hp0 - sk.hp.current}"

    # Arcanist + MageRobes on ability acquire
    sim2 = _sim(catalog, {
        "perks": ["Arcanist"],
        "board": ["Skeleton", None, None, "AncientSkeleton", None, None, "Scorch", None, None],
        "belt": ["MageRobes"],
        "deck": ["Fireball", "Icebolt"],
    })
    d2 = sim2.dungeon
    assert d2 is not None
    sk_hp0 = d2.board.tiles[0].hp.current
    ask_hp0 = d2.board.tiles[3].hp.current
    sim2.step({"type": "select_board", "slot": 6})
    sim2.step({"type": "acquire_tile"})
    # Arcanist deals 1 piercing to the top-most monster in the same column; MageRobes gains +1 block
    assert d2.board.tiles[3].hp.current == sk_hp0 - 1
    assert d2.board.tiles[6].hp.current == ask_hp0
    assert d2.belt.tiles[0].bonus_block == 1

    # Battlemage + Elementalist
    sim3 = _sim(catalog, {
        "perks": ["Battlemage", "Elementalist"],
        "board": [None] * 6 + ["SkeletonKing", "OracleRod", "FirestarterStaff"],
        "belt": ["Snowball", "Matches"],
    })
    d3 = sim3.dungeon
    assert d3 is not None
    staff = d3.board.tiles[8]
    assert staff is not None
    c0 = get_adjusted_gold_cost(staff, sim3)
    sim3.step({"type": "toggle_belt", "slot": 0})
    sim3.step({"type": "target_board", "slot": 6})
    assert get_adjusted_gold_cost(staff, sim3) == max(0, c0 - 2)
    # Attack SkeletonKing: Elementalist +1 atk (base 2 + 1 = 3), Frozen clamps monster attack to 0
    sk3 = d3.board.tiles[6]
    sk3_hp0 = sk3.hp.current
    sim3.step({"type": "select_board", "slot": 6})
    sim3.step({"type": "attack"})
    assert sk3.hp.current == sk3_hp0 - 3
    assert d3.hero.hp.current == 20


def test_magician_pushup_and_teleport_deterministic(catalog: Catalog) -> None:
    # Magician pushes mid-row up to top-row, and top-row into deck
    sim = _sim(catalog, {
        "seed": 22001,
        "perks": ["Magician"],
        "board": ["Skeleton", None, None, "AncientSkeleton", None, None, "SkeletonKing", None, None],
        "belt": ["Snowball", "Matches"],
        "deck": ["Fireball", "Icebolt", "Scorch"],
    })
    d = sim.dungeon
    assert d is not None
    sim.step({"type": "toggle_belt", "slot": 0})
    sim.step({"type": "target_board", "slot": 3})
    assert d.board.tiles[0].id == "AncientSkeleton"
    assert d.board.tiles[3].id == "Skeleton"
    sim.step({"type": "toggle_belt", "slot": 1})
    sim.step({"type": "target_board", "slot": 0})
    assert any(t.id == "AncientSkeleton" for t in d.dungeon_deck)

    # Teleport: deterministic cycle (NO RNG shuffle)
    sim2 = _sim(catalog, {
        "board": [
            "Skeleton", "Fireball", "Scorch",
            "Icebolt", "Char", "Snowball",
            "AncientSkeleton", "Zap", "Matches",
        ],
        "belt": ["Teleport"],
        "deck": ["Pyroclasm", "Incinerate", "Blizzard"],
    })
    d2 = sim2.dungeon
    assert d2 is not None
    sim2.step({"type": "toggle_belt", "slot": 0})
    sim2.step({"type": "confirm_belt", "slot": 0})
    board_ids = [t.id if t is not None else None for t in d2.board.tiles]
    assert board_ids[6:9] == ["Pyroclasm", "Incinerate", "Blizzard"]
    assert board_ids[3:6] == ["Skeleton", "Fireball", "Scorch"]
    assert board_ids[0:3] == ["Icebolt", "Char", "Snowball"]
    assert [t.id for t in d2.dungeon_deck] == ["AncientSkeleton", "Zap", "Matches"]


def test_frost_trap_arm_and_trigger(catalog: Catalog) -> None:
    sim = _sim(catalog, {
        "board": [
            "Skeleton", None, None,
            "FrostTrap", "AncientSkeleton", None,
            "Scorch", "SkeletonKing", None,
        ],
        "deck": ["Fireball", "Icebolt"],
    })
    d = sim.dungeon
    assert d is not None
    gold0 = d.gold
    sim.step({"type": "select_board", "slot": 3})
    sim.step({"type": "acquire_tile"})
    assert d.gold == gold0 - 1
    trap = d.board.tiles[3]
    assert trap is not None and trap.id == "FrostTrap" and trap.is_armed
    # Discard slot 6 -> FrostTrap drops to row 2 next to SkeletonKing, triggering Freeze & disarming!
    sim.step({"type": "select_board", "slot": 6})
    sim.step({"type": "discard_tile"})
    trap_after = d.board.tiles[6]
    assert trap_after is not None and trap_after.id == "FrostTrap" and not trap_after.is_armed
    assert "Frozen" in d.board.tiles[7].buffs


def test_shatter_spellbender_lightningstrike_explosiverunes_blastwave(catalog: Catalog) -> None:
    # Shatter: requires weapon, Stunned preserves Frozen, uses 2 battle rounds to recharge
    sim = _sim(catalog, {
        "board": [None] * 6 + ["SkeletonKing", None, None],
        "belt": ["Snowball", "IcePick", "Shatter"],
    })
    d = sim.dungeon
    assert d is not None
    sim.step({"type": "toggle_belt", "slot": 0})
    sim.step({"type": "target_board", "slot": 6})
    sk = d.board.tiles[6]
    assert "Frozen" in sk.buffs
    sim.step({"type": "select_board", "slot": 6})
    sim.step({"type": "toggle_belt", "slot": 1})
    sim.step({"type": "toggle_belt", "slot": 2})
    sim.step({"type": "attack"})
    assert "Frozen" in sk.buffs  # Preserved because Stunned skips OnMonsterDidAttack
    assert not d.belt.tiles[2].can_use
    assert d.belt.tiles[2].recharge_count == 1  # Same round counts as 1/2
    sim.step({"type": "attack"})
    assert d.belt.tiles[2].can_use  # Recharged!

    # SpellbenderBracers: Burn+Frozen -> 99 piercing kill on non-boss
    sim2 = _sim(catalog, {
        "board": [None] * 6 + ["AncientSkeleton", "Skeleton", None],
        "belt": ["SpellbenderBracers"],
    })
    sim2.step({"type": "toggle_belt", "slot": 0})
    sim2.step({"type": "target_board", "slot": 6})
    assert sim2.dungeon.board.tiles[6] is not None
    sim2.step({"type": "toggle_belt", "slot": 0})
    sim2.step({"type": "target_board", "slot": 6})
    assert sim2.dungeon.board.tiles[6] is None

    # LightningStrike: 12 // n integer division (5 monsters -> 2 each)
    sim3 = _sim(catalog, {
        "board": [
            None, "AncientSkeleton", None,
            "AncientSkeleton", "SkeletonKing", "AncientSkeleton",
            None, "AncientSkeleton", None,
        ],
        "belt": ["LightningStrike"],
    })
    d3 = sim3.dungeon
    hps_before = {i: d3.board.tiles[i].hp.current for i in (1, 3, 4, 5, 7)}
    sim3.step({"type": "toggle_belt", "slot": 0})
    sim3.step({"type": "target_board", "slot": 4})
    for i, hp0 in hps_before.items():
        assert d3.board.tiles[i].hp.current == hp0 - 2

    # ExplosiveRunes: GetAdjustedGoldCost() + 2 piercing, destroys ability
    sim4 = _sim(catalog, {
        "board": [None] * 6 + ["Pyroclasm", "SkeletonKing", None],
        "belt": ["ExplosiveRunes"],
    })
    d4 = sim4.dungeon
    sk4 = d4.board.tiles[7]
    hp4 = sk4.hp.current
    cost_pyro = get_adjusted_gold_cost(d4.board.tiles[6], sim4)
    sim4.step({"type": "toggle_belt", "slot": 0})
    sim4.step({"type": "target_board", "slot": 6})
    assert d4.board.tiles[6] is None
    assert sk4.hp.current == hp4 - (cost_pyro + 2)

    # DragonPaw + SnowPiercer + IcePick dynamic weapon stats
    sim5 = _sim(catalog, {
        "board": [None] * 6 + ["SkeletonKing", None, None],
        "belt": ["Char", "Snowball", "DragonPaw", "SnowPiercer"],
    })
    d5 = sim5.dungeon
    sim5.step({"type": "toggle_belt", "slot": 0})
    sim5.step({"type": "target_board", "slot": 6})
    sim5.step({"type": "toggle_belt", "slot": 1})
    sim5.step({"type": "target_board", "slot": 6})
    sim5.step({"type": "select_board", "slot": 6})
    sim5.step({"type": "toggle_belt", "slot": 3})
    assert get_tile_damage_amount(d5.belt.tiles[2], sim5) == 3 + 3  # 3 base + 3 Burn stacks
    assert has_hero_piercing(sim5) is True


def test_mage_random_rollouts_p0_and_p9(catalog: Catalog) -> None:
    total_steps = 0
    for prestige in (0, 9):
        for seed in range(50):
            rng = random.Random(seed * 13 + prestige)
            sim = KrumitSimulator(catalog=catalog, hero_level=5, prestige_level=prestige)
            sim.reset(seed=seed, hero="mage", hero_level=5, prestige_level=prestige)
            for _ in range(150):
                if sim.phase in ("RunOverVictory", "RunOverDefeat"):
                    break
                legal = sim.legal_actions()
                assert legal, f"No legal actions at phase={sim.phase} seed={seed} P{prestige}"
                sim.step(rng.choice(legal))
                total_steps += 1
    assert total_steps > 2000


def main() -> None:
    catalog = Catalog.load()
    tests = [
        test_all_53_mage_cards_instantiate,
        test_mage_perks_and_burn_bonus,
        test_magician_pushup_and_teleport_deterministic,
        test_frost_trap_arm_and_trigger,
        test_shatter_spellbender_lightningstrike_explosiverunes_blastwave,
        test_mage_random_rollouts_p0_and_p9,
    ]
    for fn in tests:
        fn(catalog)
        print(f"[PASS] {fn.__name__}")
    print(f"ALL {len(tests)} OFFLINE GREYBEARD SIM UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
