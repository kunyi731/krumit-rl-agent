"""Deterministic vocabulary mappings built from sim.Catalog."""

from __future__ import annotations

from typing import Dict, Optional

from sim.models import Catalog

EMPTY_TOKEN = "<EMPTY>"
UNK_TOKEN = "<UNK>"
EMPTY_ID = 0
UNK_ID = 1


class Vocab:
    """Deterministic ID mappings for tiles (cards + monsters), perks, and dungeons."""

    def __init__(self, catalog: Optional[Catalog] = None) -> None:
        if catalog is None:
            catalog = Catalog.load()

        tile_ids = sorted(
            {c["id"] for c in catalog.cards_list} | {m["id"] for m in catalog.monsters_list}
        )
        perk_ids = sorted({p["id"] for p in catalog.perks_list})
        dungeon_ids = sorted({d["id"] for d in catalog.dungeons_list})

        self.tile_to_id: Dict[str, int] = {EMPTY_TOKEN: EMPTY_ID, UNK_TOKEN: UNK_ID}
        for idx, tid in enumerate(tile_ids, start=2):
            self.tile_to_id[tid] = idx

        self.perk_to_id: Dict[str, int] = {EMPTY_TOKEN: EMPTY_ID, UNK_TOKEN: UNK_ID}
        for idx, pid in enumerate(perk_ids, start=2):
            self.perk_to_id[pid] = idx

        self.dungeon_to_id: Dict[str, int] = {EMPTY_TOKEN: EMPTY_ID, UNK_TOKEN: UNK_ID}
        for idx, did in enumerate(dungeon_ids, start=2):
            self.dungeon_to_id[did] = idx

        self.id_to_tile: Dict[int, str] = {v: k for k, v in self.tile_to_id.items()}
        self.id_to_perk: Dict[int, str] = {v: k for k, v in self.perk_to_id.items()}
        self.id_to_dungeon: Dict[int, str] = {v: k for k, v in self.dungeon_to_id.items()}

        self.TILE_VOCAB_SIZE: int = len(self.tile_to_id)
        self.PERK_VOCAB_SIZE: int = len(self.perk_to_id)
        self.DUNGEON_VOCAB_SIZE: int = len(self.dungeon_to_id)

    def encode_tile(self, tile_id: Optional[str]) -> int:
        if not tile_id:
            return EMPTY_ID
        return self.tile_to_id.get(tile_id, UNK_ID)

    def encode_perk(self, perk_id: Optional[str]) -> int:
        if not perk_id:
            return EMPTY_ID
        return self.perk_to_id.get(perk_id, UNK_ID)

    def encode_dungeon(self, dungeon_id: Optional[str]) -> int:
        if not dungeon_id:
            return EMPTY_ID
        return self.dungeon_to_id.get(dungeon_id, UNK_ID)


_DEFAULT_VOCAB: Optional[Vocab] = None


def get_default_vocab() -> Vocab:
    global _DEFAULT_VOCAB
    if _DEFAULT_VOCAB is None:
        _DEFAULT_VOCAB = Vocab()
    return _DEFAULT_VOCAB


_v = get_default_vocab()
TILE_VOCAB_SIZE: int = _v.TILE_VOCAB_SIZE
PERK_VOCAB_SIZE: int = _v.PERK_VOCAB_SIZE
DUNGEON_VOCAB_SIZE: int = _v.DUNGEON_VOCAB_SIZE
