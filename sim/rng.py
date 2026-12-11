"""Exact .NET System.Random, ListExt.Shuffle, Gashapon, and CardPoolManager ports."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, TypeVar

T = TypeVar("T")

ALL_HERO_CLASSES = (
    "warrior",
    "mage",
    "rogue",
    "necromancer",
    "priest",
    "hunter",
)

MBIG = 2147483647
MSEED = 161803398
MZ = 0


def _i32(x: int) -> int:
    """Wrap to signed 32-bit like C# unchecked int arithmetic."""
    return ((x + 2147483648) & 0xFFFFFFFF) - 2147483648


class DotNetRandom:
    """Exact port of .NET Framework / .NET Core / Mono Knuth subtractive System.Random."""

    __slots__ = ("seed_array", "inext", "inextp")

    def __init__(self, seed: int = 0, *, _empty: bool = False) -> None:
        if _empty:
            self.seed_array: List[int] = []
            self.inext = 0
            self.inextp = 21
            return

        # Coerce 32-bit signed int semantics
        seed = int(seed)
        if seed > 2147483647 or seed < -2147483648:
            seed = ((seed + 2147483648) % 4294967296) - 2147483648

        seed_array = [0] * 56
        subtraction = MBIG if seed == -2147483648 else abs(seed)
        mj = MSEED - subtraction
        seed_array[55] = mj
        mk = 1
        for i in range(1, 55):
            ii = (21 * i) % 55
            seed_array[ii] = mk
            mk = _i32(mj - mk)
            if mk < 0:
                mk += MBIG
            mj = seed_array[ii]

        for _ in range(1, 5):
            for i in range(1, 56):
                seed_array[i] = _i32(seed_array[i] - seed_array[1 + (i + 30) % 55])
                if seed_array[i] < 0:
                    seed_array[i] += MBIG

        self.seed_array = seed_array
        self.inext = 0
        self.inextp = 21

    def clone(self) -> DotNetRandom:
        """Return an independent fast copy of the RNG state."""
        copy_rng = DotNetRandom(0, _empty=True)
        copy_rng.seed_array = self.seed_array[:]
        copy_rng.inext = self.inext
        copy_rng.inextp = self.inextp
        return copy_rng

    def internal_sample(self) -> int:
        loc_inext = self.inext + 1
        loc_inextp = self.inextp + 1
        if loc_inext >= 56:
            loc_inext = 1
        if loc_inextp >= 56:
            loc_inextp = 1

        ret_val = _i32(self.seed_array[loc_inext] - self.seed_array[loc_inextp])
        if ret_val == MBIG:
            ret_val -= 1
        if ret_val < 0:
            ret_val += MBIG

        self.seed_array[loc_inext] = ret_val
        self.inext = loc_inext
        self.inextp = loc_inextp
        return ret_val

    def sample(self) -> float:
        return self.internal_sample() * (1.0 / MBIG)

    def _get_sample_for_large_range(self) -> float:
        result = self.internal_sample()
        negative = self.internal_sample() % 2 == 0
        if negative:
            result = -result
        d = float(result)
        d += MBIG - 1
        d /= 2.0 * MBIG - 1.0
        return d

    def next(self) -> int:
        """Return a non-negative random integer in [0, 2147483647)."""
        return self.internal_sample()

    def next_max(self, max_val: int) -> int:
        """Return a random integer in [0, max_val)."""
        if max_val < 0:
            raise ValueError("max_val must be non-negative")
        return int(self.sample() * max_val)

    def next_range(self, min_val: int, max_val: int) -> int:
        """Return a random integer in [min_val, max_val)."""
        if min_val > max_val:
            raise ValueError("min_val must be <= max_val")
        diff = max_val - min_val
        if diff <= MBIG:
            return int(self.sample() * diff) + min_val
        return int(self._get_sample_for_large_range() * diff) + min_val


def list_shuffle(items: List[T], rng: DotNetRandom) -> None:
    """Exact port of ListExt.Shuffle(IList<T>, Random): backwards Fisher-Yates."""
    num = len(items)
    while num > 1:
        num -= 1
        idx = rng.next_max(num + 1)
        items[idx], items[num] = items[num], items[idx]


class Ticket:
    """Unique ticket object matching C# Gashapon Ticket reference-equality semantics."""

    __slots__ = ("id",)

    def __init__(self, tile_id: str) -> None:
        self.id = tile_id


class Gashapon:
    """Exact port of Gashapon.cs (including the Next(0, count - 1) quirk)."""

    __slots__ = ("_tickets",)

    def __init__(self) -> None:
        self._tickets: List[Ticket] = []

    @property
    def ticket_count(self) -> int:
        return len(self._tickets)

    @property
    def all_tickets(self) -> List[Ticket]:
        return self._tickets

    def add_ticket(self, tile_id: str, quantity: int = 1) -> None:
        for _ in range(quantity):
            self._tickets.append(Ticket(tile_id))

    def draw(self, rng: DotNetRandom) -> str:
        list_shuffle(self._tickets, rng)
        count = len(self._tickets)
        idx = 0 if count <= 1 else rng.next_range(0, count - 1)
        ticket = self._tickets.pop(idx)
        return ticket.id

    def draw_unique(self, rng: DotNetRandom) -> str:
        tile_id = self.draw(rng)
        self.remove_ticket_by_id(tile_id)
        return tile_id

    def remove_ticket_by_id(self, tile_id: str) -> None:
        self._tickets = [t for t in self._tickets if t.id != tile_id]


@dataclass(frozen=True)
class CardPoolEntry:
    tile_id: str
    hero_class: str
    unlock_level: int
    rarity: int


class CardPoolManager:
    """Loads data/card-pools.csv in exact C# CardPools.Load() order."""

    def __init__(self, csv_path: Optional[Path] = None) -> None:
        if csv_path is None:
            csv_path = Path(__file__).resolve().parent.parent / "data" / "card-pools.csv"
        self.hero_to_pool: dict[str, List[CardPoolEntry]] = {h: [] for h in ALL_HERO_CLASSES}
        self.hero_to_pool["neutral"] = []
        self.tile_id_to_entry: dict[str, CardPoolEntry] = {}
        self._load(csv_path)

    def _load(self, csv_path: Path) -> None:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            for row_idx, row in enumerate(reader):
                if row_idx == 0 or not row or len(row) < 4:
                    continue
                tile_id = row[0].strip()
                hero_class = row[1].strip()
                unlock_level = int(row[2].strip())
                rarity = int(row[3].strip())
                entry = CardPoolEntry(tile_id, hero_class, unlock_level, rarity)
                if tile_id not in self.tile_id_to_entry:
                    self.tile_id_to_entry[tile_id] = entry
                if hero_class not in self.hero_to_pool:
                    self.hero_to_pool[hero_class] = []
                if hero_class != "neutral":
                    self.hero_to_pool[hero_class].append(entry)
                else:
                    for h in ALL_HERO_CLASSES:
                        self.hero_to_pool[h].append(entry)

    def entry_for_tile_id(self, tile_id: str) -> CardPoolEntry:
        return self.tile_id_to_entry.get(tile_id, CardPoolEntry(tile_id, "warrior", 0, 0))

    def entries_for_hero(self, hero_class: str) -> List[CardPoolEntry]:
        return self.hero_to_pool.get(hero_class, self.hero_to_pool["warrior"])

    def create_gashapon(
        self,
        hero_class: str,
        hero_level: int = 0,
        filter_fn: Optional[Callable[[Any], bool]] = None,
        min_rarity: int = 0,
        tile_factory: Optional[Callable[[str], Any]] = None,
    ) -> Gashapon:
        entries = [
            e
            for e in self.entries_for_hero(hero_class)
            if e.rarity >= min_rarity and hero_level >= e.unlock_level
        ]
        gashapon = Gashapon()
        first_by_id: dict[str, CardPoolEntry] = {}
        for e in entries:
            if e.tile_id not in first_by_id:
                first_by_id[e.tile_id] = e

        if filter_fn is not None:
            if tile_factory is None:
                raise ValueError("tile_factory is required when filter_fn is provided")
            for e in entries:
                tile = tile_factory(e.tile_id)
                if filter_fn(tile):
                    first_e = first_by_id[e.tile_id]
                    gashapon.add_ticket(e.tile_id, 3 - first_e.rarity)
        else:
            for e in entries:
                first_e = first_by_id[e.tile_id]
                gashapon.add_ticket(e.tile_id, 3 - first_e.rarity)
        return gashapon

    def random_cards_for_hero(
        self,
        hero_class: str,
        quantity: int,
        hero_level: int = 0,
        filter_fn: Optional[Callable[[Any], bool]] = None,
        min_rarity: int = 0,
        rng: Optional[DotNetRandom] = None,
        tile_factory: Optional[Callable[[str], Any]] = None,
    ) -> List[str]:
        if rng is None:
            raise ValueError("rng must be provided")
        gashapon = self.create_gashapon(
            hero_class=hero_class,
            hero_level=hero_level,
            filter_fn=filter_fn,
            min_rarity=min_rarity,
            tile_factory=tile_factory,
        )
        count = min(quantity, gashapon.ticket_count)
        result: List[str] = []
        for _ in range(count):
            if gashapon.ticket_count <= 0:
                break
            result.append(gashapon.draw_unique(rng))
        return result
