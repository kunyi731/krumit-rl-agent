"""Dump and validate static Meteorfall: Krumit's Tale game data via KrumitBridge."""

from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from client import DEFAULT_BASE_URL, KrumitClient, launch_headless_game

_RICHTEXT_TAG_RE = re.compile(
    r"</?(?:"
    r"color|b|i|u|s|size|sprite|material|align|alpha|br|nobr|link|mark|"
    r"indent|line-height|margin|mspace|noparse|page|pos|space|style|sub|sup|"
    r"voffset|width|cspace|font|gradient|rotate|allcaps|smallcaps|lowercase|"
    r"uppercase|quad"
    r")(?:=[^<>]*|\s+[^<>]*)?/?>",
    re.IGNORECASE,
)
_HEX_COLOR_TAG_RE = re.compile(r"</?#[0-9a-fA-F]{3,8}>")


def strip_richtext_str(text: str) -> str:
    """Remove Unity/TMP RichText tags from a string while preserving mathematical `<`."""
    cleaned = _RICHTEXT_TAG_RE.sub("", text)
    cleaned = _HEX_COLOR_TAG_RE.sub("", cleaned)
    return cleaned


def strip_richtext(value: Any) -> Any:
    """Recursively strip Unity/TMP RichText tags from strings in JSON-like structures."""
    if isinstance(value, str):
        return strip_richtext_str(value)
    if isinstance(value, list):
        return [strip_richtext(item) for item in value]
    if isinstance(value, dict):
        return {
            (strip_richtext_str(k) if isinstance(k, str) else k): strip_richtext(v)
            for k, v in value.items()
        }
    return value


def _as_items(collection: Any) -> list[Any]:
    """Normalize a list or dict catalog section into a list of entries."""
    if isinstance(collection, list):
        return collection
    if isinstance(collection, dict):
        return list(collection.values())
    return []


def _find_bruno(heroes: Any) -> dict[str, Any] | None:
    """Locate Bruno ('warrior') in heroes list or dict."""
    if isinstance(heroes, dict):
        for key, val in heroes.items():
            if isinstance(val, dict):
                merged = {"_key": key, **val}
                if _is_bruno_entry(merged):
                    return merged
    for item in _as_items(heroes):
        if isinstance(item, dict) and _is_bruno_entry(item):
            return item
    return None


def _is_bruno_entry(hero: dict[str, Any]) -> bool:
    """Check whether a hero entry represents Bruno (warrior)."""
    for field in ("heroClass", "class", "id", "heroId", "key", "_key"):
        val = hero.get(field)
        if isinstance(val, str) and val.strip().lower() in {"warrior", "bruno"}:
            return True
    name = hero.get("name") or hero.get("displayName")
    if isinstance(name, str) and "bruno" in name.lower():
        return True
    return False


def _extract_starting_deck(hero: dict[str, Any]) -> list[Any] | dict[str, Any] | None:
    """Extract starting deck (list or card->count dict) from a hero entry."""
    for field in ("startingDeck", "startingCards", "starterDeck", "deck", "defaultDeck"):
        val = hero.get(field)
        if isinstance(val, (list, dict)):
            return val
    return None


def _deck_card_count(deck: list[Any] | dict[str, Any] | None) -> int:
    """Count total cards in a list- or dict-formatted starting deck."""
    if isinstance(deck, list):
        return len(deck)
    if isinstance(deck, dict):
        return sum(
            int(v)
            for v in deck.values()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
    return 0


def _format_deck_preview(deck: list[Any] | dict[str, Any] | None) -> Any:
    """Format a starting deck summary for console reporting."""
    if isinstance(deck, dict):
        return dict(deck)
    if isinstance(deck, list):
        return [
            (c.get("id") or c.get("name") or str(c)) if isinstance(c, dict) else str(c)
            for c in deck
        ]
    return []


def _is_boss_monster(monster: Any) -> bool:
    """Determine if a monster catalog entry is a boss."""
    if not isinstance(monster, dict):
        return False
    for field in ("isBoss", "IsBoss", "boss"):
        if monster.get(field) is True:
            return True
    tier = monster.get("tier")
    if isinstance(tier, str) and tier.lower() == "boss":
        return True
    return False


def _dungeon_tier(dungeon: Any) -> int | None:
    """Extract integer dungeon tier from a dungeon entry if present."""
    if not isinstance(dungeon, dict):
        return None
    for field in ("tier", "dungeonTier", "Tier", "level", "index"):
        val = dungeon.get(field)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, str) and val.isdigit():
            return int(val)
    return None


def _write_json(path: Path, data: Any) -> None:
    """Write formatted UTF-8 JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2, ensure_ascii=False)
        fp.write("\n")


def validate_and_report(catalog: dict[str, Any]) -> tuple[bool, list[str]]:
    """Print validation report for catalog contents and return (passed, failures)."""
    failures: list[str] = []

    if not catalog.get("ok"):
        failures.append(f"catalog ok={catalog.get('ok')!r}")

    heroes = catalog.get("heroes")
    cards = catalog.get("cards")
    monsters = catalog.get("monsters")
    perks = catalog.get("perks")
    dungeons = catalog.get("dungeons")
    errors = catalog.get("errors") or []

    hero_items = _as_items(heroes)
    card_items = _as_items(cards)
    monster_items = _as_items(monsters)
    perk_items = _as_items(perks)
    dungeon_items = _as_items(dungeons)

    boss_count = sum(1 for m in monster_items if _is_boss_monster(m))

    tier_counts: dict[int, int] = {t: 0 for t in range(9)}
    other_tiers = 0
    for d in dungeon_items:
        tier = _dungeon_tier(d)
        if tier in tier_counts:
            tier_counts[tier] += 1
        else:
            other_tiers += 1

    bruno = _find_bruno(heroes)
    bruno_deck = _extract_starting_deck(bruno) if bruno else None
    bruno_deck_count = _deck_card_count(bruno_deck)

    if len(hero_items) == 0:
        failures.append("0 heroes dumped")
    if len(card_items) == 0:
        failures.append("0 cards dumped")
    if len(monster_items) == 0:
        failures.append("0 monsters dumped")
    if len(perk_items) == 0:
        failures.append("0 perks dumped")
    if len(dungeon_items) == 0:
        failures.append("0 dungeons dumped")
    if bruno is None:
        failures.append("Bruno (warrior) hero missing")
    elif bruno_deck_count == 0:
        failures.append("Bruno starting deck is empty or missing")
    elif bruno_deck_count != 10:
        failures.append(f"Bruno starting deck expected 10 cards, got {bruno_deck_count}")

    print("=== Catalog Validation Report ===")
    print(f"Heroes:   {len(hero_items)}")
    print(f"Cards:    {len(card_items)}")
    print(f"Monsters: {len(monster_items)} (bosses: {boss_count})")
    print(f"Perks:    {len(perk_items)}")
    print(f"Dungeons: {len(dungeon_items)}")
    tier_summary = ", ".join(f"T{t}={tier_counts[t]}" for t in range(9))
    if other_tiers:
        tier_summary += f", other={other_tiers}"
    print(f"Dungeons by tier (0..8): {tier_summary}")

    if bruno is not None:
        bruno_name = bruno.get("name") or bruno.get("heroClass") or "warrior"
        deck_preview = _format_deck_preview(bruno_deck)
        print(f"Bruno ({bruno_name}) starting deck ({bruno_deck_count} cards): {deck_preview}")
    else:
        print("Bruno (warrior): MISSING")

    if errors:
        print(f"Bridge dump errors ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")
    else:
        print("Bridge dump errors: 0")

    if failures:
        print("VALIDATION FAILED:")
        for f in failures:
            print(f"  * {f}")
    else:
        print("VALIDATION PASSED")

    return (len(failures) == 0, failures)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for catalog dumping."""
    parser = argparse.ArgumentParser(
        description="Dump and validate Meteorfall: Krumit's Tale game catalog."
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Launch the game headlessly, dump catalog, then terminate it.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"KrumitBridge base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Output directory for JSON catalog files (default: data/).",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        default=PROJECT_ROOT / "logs" / "krumit_catalog_dump.log",
        help="Unity -logFile path when --launch is used.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Seconds to wait for bridge readiness (default: 45.0).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Entry point for dumping and validating the game catalog."""
    args = parse_args(argv)

    ctx = launch_headless_game(log_path=args.log_path) if args.launch else nullcontext()
    with ctx, KrumitClient(base_url=args.base_url) as client:
        client.wait_for_server(timeout=args.timeout)
        raw_catalog = client.dump_catalog(timeout=max(args.timeout, 30.0))

    cleaned_catalog = strip_richtext(raw_catalog)

    out_dir: Path = args.out_dir
    _write_json(out_dir / "catalog_raw.json", raw_catalog)
    _write_json(out_dir / "heroes.json", cleaned_catalog.get("heroes", []))
    _write_json(out_dir / "cards.json", cleaned_catalog.get("cards", []))
    _write_json(out_dir / "monsters.json", cleaned_catalog.get("monsters", []))
    _write_json(out_dir / "perks.json", cleaned_catalog.get("perks", []))
    _write_json(out_dir / "dungeons.json", cleaned_catalog.get("dungeons", []))
    _write_json(out_dir / "constants.json", cleaned_catalog.get("constants", {}))
    print(f"Wrote catalog files to {out_dir}")

    passed, _ = validate_and_report(cleaned_catalog)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
