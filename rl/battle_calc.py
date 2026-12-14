"""Fast, LRU-cached pure-integer multi-turn Battle HP-Cost Mini-Engine.

Uses each monster's deterministic attack cycle (`attacks[(attack_index + k) % L]`)
and current hero/belt state to pre-calculate exact bare and armor-optimal HP cost,
durability expenditure, survivability, and upcoming attack previews without cloning
or mutating the simulator.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, TYPE_CHECKING

from sim.models import Attack, Catalog

if TYPE_CHECKING:
    from sim.engine import KrumitSimulator
    from sim.models import Tile


class AtkSpec(NamedTuple):
    dmg_details: Tuple[int, ...]
    heal: int
    armor_gain: int
    self_dmg: int
    is_quick: bool
    is_piercing: bool
    is_poisonous: bool
    is_wounding: bool
    is_disarm: bool
    is_noop: bool


_CATALOG_CYCLE_CACHE: Dict[Tuple[int, str, bool], Tuple[AtkSpec, ...]] = {}
_DRAGON_THRESHOLDS = (60, 40, 20)


def _atk_spec_is_special(spec: AtkSpec) -> bool:
    return (
        spec.is_piercing
        or spec.is_poisonous
        or spec.is_wounding
        or spec.is_disarm
        or spec.is_quick
    )


def _dict_atk_to_spec(atk: Dict[str, Any]) -> AtkSpec:
    details = atk.get("details") or []
    dmgs: List[int] = []
    heal = 0
    armor_gain = 0
    self_dmg = 0
    is_piercing = bool(atk.get("isPiercing", False))
    is_quick = bool(atk.get("isQuick", False))
    is_poisonous = bool(atk.get("isPoisonous", False))
    is_wounding = bool(atk.get("isWounding", False))
    is_disarm = bool(atk.get("isDisarm", False))

    for det in details:
        dtype = det.get("type")
        if dtype == "Damage":
            dmgs.append(int(det.get("damage") or det.get("value") or 0))
        elif dtype == "Healing":
            heal += int(det.get("healing") or det.get("value") or 0)
        elif dtype == "Armor":
            armor_gain += int(det.get("armor") or det.get("value") or 0)
        elif dtype == "SelfDamage":
            self_dmg += abs(int(det.get("selfDamage") or det.get("value") or 0))
        elif dtype == "Piercing":
            is_piercing = True
        elif dtype == "Quick":
            is_quick = True
        elif dtype == "Poison":
            is_poisonous = True
        elif dtype == "Debuff":
            bid = det.get("buffId") or ""
            if bid == "Poison":
                is_poisonous = True
            elif bid == "Wounded":
                is_wounding = True
            elif bid == "Disarm":
                is_disarm = True

    if not dmgs and int(atk.get("damage") or 0) > 0:
        dmgs.append(int(atk["damage"]))
    if heal == 0 and int(atk.get("healing") or 0) > 0:
        heal = int(atk["healing"])
    if armor_gain == 0 and int(atk.get("armor") or 0) > 0:
        armor_gain = int(atk["armor"])
    if self_dmg == 0 and int(atk.get("selfDamage") or 0) != 0:
        self_dmg = abs(int(atk["selfDamage"]))

    return AtkSpec(
        dmg_details=tuple(dmgs),
        heal=heal,
        armor_gain=armor_gain,
        self_dmg=self_dmg,
        is_quick=is_quick,
        is_piercing=is_piercing,
        is_poisonous=is_poisonous,
        is_wounding=is_wounding,
        is_disarm=is_disarm,
        is_noop=bool(atk.get("isNoop", False)),
    )


def _obj_atk_to_spec(atk: Attack) -> AtkSpec:
    dmgs: List[int] = []
    heal = 0
    armor_gain = 0
    self_dmg = 0
    is_piercing = atk.is_piercing_raw
    is_quick = atk.is_quick
    is_poisonous = atk.is_poisonous
    is_wounding = atk.is_wounding
    is_disarm = atk.is_disarm

    for det in atk.details:
        dtype = det.type
        if dtype == "Damage":
            dmgs.append(int(det.damage))
        elif dtype == "Healing":
            heal += int(det.value)
        elif dtype == "Armor":
            armor_gain += int(det.value)
        elif dtype == "SelfDamage":
            self_dmg += abs(int(det.self_damage))
        elif dtype == "Piercing":
            is_piercing = True
        elif dtype == "Quick":
            is_quick = True
        elif dtype == "Poison" or det.buff_id == "Poison":
            is_poisonous = True
        elif det.buff_id == "Wounded":
            is_wounding = True
        elif det.buff_id == "Disarm":
            is_disarm = True

    return AtkSpec(
        dmg_details=tuple(dmgs),
        heal=heal,
        armor_gain=armor_gain,
        self_dmg=self_dmg,
        is_quick=is_quick,
        is_piercing=is_piercing,
        is_poisonous=is_poisonous,
        is_wounding=is_wounding,
        is_disarm=is_disarm,
        is_noop=bool(atk.is_noop),
    )


def cycle_from_attacks(attacks: List[Attack]) -> Tuple[AtkSpec, ...]:
    return tuple(_obj_atk_to_spec(a) for a in attacks)


def get_monster_cycle(
    monster_id: str,
    catalog: Catalog,
    has_toxic_vault: bool = False,
) -> Tuple[AtkSpec, ...]:
    key = (id(catalog), monster_id, has_toxic_vault)
    cached = _CATALOG_CYCLE_CACHE.get(key)
    if cached is not None:
        return cached
    mdata = catalog.monsters_by_id.get(monster_id)
    if not mdata:
        _CATALOG_CYCLE_CACHE[key] = ()
        return ()
    specs = [_dict_atk_to_spec(a) for a in (mdata.get("attacks") or [])]
    if has_toxic_vault and monster_id == "Slime" and specs and not specs[0].is_poisonous:
        s0 = specs[0]
        specs[0] = AtkSpec(
            dmg_details=s0.dmg_details,
            heal=s0.heal,
            armor_gain=s0.armor_gain,
            self_dmg=s0.self_dmg,
            is_quick=s0.is_quick,
            is_piercing=s0.is_piercing,
            is_poisonous=True,
            is_wounding=s0.is_wounding,
            is_disarm=s0.is_disarm,
            is_noop=s0.is_noop,
        )
    out = tuple(specs)
    _CATALOG_CYCLE_CACHE[key] = out
    return out


def _dragon_thresh(hp_val: int) -> int:
    for thresh in _DRAGON_THRESHOLDS:
        if hp_val > thresh:
            return thresh
    return -1


def _choose_weapons_for_turn(
    hero_atk: int,
    mon_hp: int,
    mon_armor: int,
    mon_block: int,
    hero_piercing: bool,
    mon_vuln_pct: int,
    mon_is_elmer_stunned: bool,
    weapons: Tuple[Tuple[int, int, int], ...],
    w_durs: Tuple[int, ...],
) -> Tuple[int, bool, Tuple[int, ...]]:
    """Select weapons for one hero attack: avoid overkill waste, pierce heavy armor, shorten kills."""
    if not weapons or not any(d > 0 for d in w_durs):
        return 0, False, w_durs

    def _effective_dmg(extra_dmg: int, extra_pierce: bool) -> int:
        raw = max(0, hero_atk + extra_dmg)
        if not (hero_piercing or extra_pierce):
            raw = max(0, raw - mon_armor)
        if mon_vuln_pct > 0:
            raw = int(raw * (1.0 + mon_vuln_pct / 100.0))
        if mon_is_elmer_stunned:
            raw *= 2
        return raw

    bare_eff = _effective_dmg(0, False)
    mon_pool = mon_hp + mon_block
    if bare_eff >= mon_pool:
        return 0, False, w_durs

    avail = [(idx, weapons[idx][0], weapons[idx][2]) for idx in range(len(weapons)) if w_durs[idx] > 0]
    if not avail:
        return 0, False, w_durs

    # Try 1 weapon that finishes the monster cleanly (pick lowest extra dmg that kills).
    killing_singles = [
        (dmg, idx, pierce)
        for idx, dmg, pierce in avail
        if _effective_dmg(dmg, bool(pierce)) >= mon_pool
    ]
    if killing_singles:
        _, pick_idx, pierce = min(killing_singles, key=lambda x: x[0])
        new_durs = list(w_durs)
        new_durs[pick_idx] -= 1
        return weapons[pick_idx][0], bool(pierce), tuple(new_durs)

    # Otherwise equip the weapon giving highest effective damage gain (break ties by durability left).
    best_gain = 0
    best_idx = -1
    for idx, dmg, pierce in avail:
        gain = _effective_dmg(dmg, bool(pierce)) - bare_eff
        if gain > best_gain or (
            gain == best_gain and best_idx != -1 and w_durs[idx] > w_durs[best_idx]
        ):
            best_gain = gain
            best_idx = idx

    if best_idx == -1 or best_gain <= 0:
        return 0, False, w_durs

    new_durs = list(w_durs)
    new_durs[best_idx] -= 1
    return weapons[best_idx][0], bool(weapons[best_idx][2]), tuple(new_durs)


def _compute_mod_dmgs(
    spec: AtkSpec,
    mon_enrage: int,
    mon_pack_bonus: bool,
    mon_is_dragon: bool,
    mon_burn: int,
    mon_frozen: bool,
    dragon_thresh_crossed: bool,
) -> Tuple[int, ...]:
    if not spec.dmg_details:
        return ()
    bonus = mon_enrage + (2 if mon_pack_bonus else 0)
    if mon_is_dragon and mon_burn > 0:
        bonus += mon_burn
    if mon_frozen or dragon_thresh_crossed:
        bonus -= 99
    if bonus == 0:
        return spec.dmg_details
    return tuple(max(0, d + bonus) for d in spec.dmg_details)


def _step_round(
    *,
    mon_hp: int,
    mon_max_hp: int,
    mon_armor: int,
    mon_block: int,
    atk_idx: int,
    cycle: Tuple[AtkSpec, ...],
    hero_atk: int,
    hero_base_atk_stat: int,
    hero_piercing: bool,
    hero_quick: bool,
    hero_thorns_base: int,
    has_thorny_perk: bool,
    has_cautious_perk: bool,
    has_fencer_perk: bool,
    mon_stun_turns: int,
    mon_frozen: bool,
    chill_avail: bool,
    mon_poison: int,
    mon_burn: int,
    mon_flying: bool,
    mon_enrage: int,
    mon_has_enrage: bool,
    mon_pack_bonus: bool,
    mon_is_treant: bool,
    mon_is_slime: bool,
    mon_is_dragon: bool,
    mon_is_elmer: bool,
    mon_heal_blocked: bool,
    mon_vuln_pct: int,
    hero_vuln_pct: int,
    hero_flat_taken: int,
    buff_block: int,
    armor_block: int,
    oniguard_heal: int,
    spiked_thorns: int,
    armor_used_count: int,
    weapons: Tuple[Tuple[int, int, int], ...],
    w_durs: Tuple[int, ...],
) -> Tuple[
    int,  # mon_hp
    int,  # mon_armor
    int,  # mon_block
    int,  # atk_idx
    int,  # mon_stun_turns
    bool,  # mon_frozen
    bool,  # chill_avail
    int,  # mon_poison
    bool,  # mon_flying
    int,  # mon_enrage
    Tuple[int, ...],  # w_durs
    int,  # net_hp_delta (hero HP lost; negative = healed)
    int,  # peak_hp_delta (max cumulative loss within round)
    bool,  # armors_exhausted
    bool,  # killed
]:
    n_cyc = len(cycle)
    spec = cycle[atk_idx] if n_cyc > 0 else AtkSpec((), 0, 0, 0, False, False, False, False, False, True)
    can_atk = mon_stun_turns <= 0
    hero_first = not (can_atk and spec.is_quick and not hero_quick)

    net_delta = 0
    peak_delta = 0
    armors_exhausted = False
    mon_hp_start = mon_hp
    dragon_thresh = _dragon_thresh(mon_hp_start) if mon_is_dragon else -1

    def _do_hero_atk() -> None:
        nonlocal mon_hp, mon_armor, mon_block, w_durs
        allow_weapons = (not mon_is_slime) and (not mon_flying)
        w_bonus = 0
        w_pierce = False
        if allow_weapons and weapons:
            w_bonus, w_pierce, w_durs = _choose_weapons_for_turn(
                hero_atk=hero_atk,
                mon_hp=mon_hp,
                mon_armor=mon_armor,
                mon_block=mon_block,
                hero_piercing=hero_piercing,
                mon_vuln_pct=mon_vuln_pct,
                mon_is_elmer_stunned=(mon_is_elmer and mon_stun_turns > 0),
                weapons=weapons,
                w_durs=w_durs,
            )
        dmg = max(0, hero_atk + w_bonus)
        if not (hero_piercing or w_pierce):
            dmg = max(0, dmg - mon_armor)
        if mon_vuln_pct > 0:
            dmg = int(dmg * (1.0 + mon_vuln_pct / 100.0))
        if mon_is_elmer and mon_stun_turns > 0:
            dmg *= 2
        if dmg > 0:
            blk_used = min(mon_block, dmg)
            mon_block -= blk_used
            rem = dmg - blk_used
            if rem > 0:
                mon_hp = max(0, mon_hp - rem)
        mon_block = 0

    def _do_mon_atk() -> None:
        nonlocal mon_hp, mon_block, atk_idx, mon_stun_turns, mon_frozen, chill_avail
        nonlocal mon_poison, net_delta, peak_delta, armors_exhausted
        if mon_poison > 0:
            mon_hp = max(0, mon_hp - mon_poison)
            mon_poison -= 1
        if mon_hp <= 0 or mon_stun_turns > 0:
            if mon_stun_turns > 0:
                mon_stun_turns -= 1
            if mon_hp > 0:
                mon_block = 0
                if n_cyc > 0:
                    atk_idx = (atk_idx + 1) % n_cyc
            return

        thresh_crossed = mon_is_dragon and (mon_hp <= dragon_thresh)
        mod_dmgs = _compute_mod_dmgs(
            spec=spec,
            mon_enrage=mon_enrage,
            mon_pack_bonus=mon_pack_bonus,
            mon_is_dragon=mon_is_dragon,
            mon_burn=mon_burn,
            mon_frozen=mon_frozen,
            dragon_thresh_crossed=thresh_crossed,
        )
        does_nonzero = sum(mod_dmgs) > 0
        total_block = buff_block + armor_block

        parried = False
        for d_raw in mod_dmgs:
            if d_raw <= 0:
                continue
            incoming = d_raw + hero_flat_taken
            if hero_vuln_pct > 0:
                incoming = int(incoming * (1.0 + hero_vuln_pct / 100.0))
            incoming = max(0, incoming)
            actual = incoming if spec.is_piercing else max(0, incoming - total_block)
            net_delta += actual
            if net_delta > peak_delta:
                peak_delta = net_delta
            if (
                (not has_cautious_perk)
                and (not spec.is_piercing)
                and actual == 0
                and total_block >= incoming
                and (total_block > 0)
            ):
                parried = True

        if parried:
            # _on_parry applies Stunned(1); _unit_after_attack below decrements by 1 -> 1 skipped turn
            mon_stun_turns = max(mon_stun_turns, 1)
            if has_fencer_perk:
                net_delta -= 2

        if spec.heal > 0 and not mon_heal_blocked:
            mon_hp = min(mon_max_hp, mon_hp + spec.heal)

        if spec.armor_gain > 0:
            mon_block = max(spec.armor_gain, mon_block)

        if mon_hp > 0 and spec.self_dmg > 0:
            mon_hp = max(0, mon_hp - spec.self_dmg)

        if does_nonzero:
            if armor_used_count > 0:
                armors_exhausted = True
            if oniguard_heal > 0:
                net_delta -= oniguard_heal * hero_base_atk_stat
            if chill_avail and spec.dmg_details:
                chill_avail = False
                chill_froze = True
            else:
                chill_froze = False
        else:
            chill_froze = False

        # Existing Frozen expires after attack; new Chill freeze applies for next turn
        if mon_frozen:
            mon_frozen = False
        if chill_froze:
            mon_frozen = True

        thorns = hero_thorns_base + spiked_thorns + (2 if (has_thorny_perk and total_block > 3) else 0)
        if thorns > 0 and spec.dmg_details and mon_hp > 0:
            mon_hp = max(0, mon_hp - thorns)

        if mon_hp > 0 and n_cyc > 0:
            atk_idx = (atk_idx + 1) % n_cyc

    if hero_first:
        _do_hero_atk()
        if mon_hp > 0:
            _do_mon_atk()
    else:
        _do_mon_atk()
        if mon_hp > 0:
            _do_hero_atk()

    # Post-attack phase cleanup if monster still alive
    if mon_hp > 0:
        mon_flying = False
        if mon_has_enrage:
            mon_enrage += 1
        if mon_is_treant and mon_armor == 0:
            mon_hp = 0

    return (
        mon_hp,
        mon_armor,
        mon_block,
        atk_idx,
        mon_stun_turns,
        mon_frozen,
        chill_avail,
        mon_poison,
        mon_flying,
        mon_enrage,
        w_durs,
        net_delta,
        peak_delta,
        armors_exhausted,
        mon_hp <= 0,
    )


def _solve_bare_loop(
    *,
    mon_hp: int,
    mon_max_hp: int,
    mon_armor: int,
    mon_block: int,
    atk_idx: int,
    cycle: Tuple[AtkSpec, ...],
    hero_atk: int,
    hero_base_atk_stat: int,
    hero_piercing: bool,
    hero_quick: bool,
    hero_thorns_base: int,
    has_thorny_perk: bool,
    has_cautious_perk: bool,
    has_chill_perk: bool,
    has_fencer_perk: bool,
    mon_stun_turns: int,
    mon_frozen: bool,
    mon_poison: int,
    mon_burn: int,
    mon_flying: bool,
    mon_enrage: int,
    mon_has_enrage: bool,
    mon_pack_bonus: bool,
    mon_is_treant: bool,
    mon_is_slime: bool,
    mon_is_dragon: bool,
    mon_is_elmer: bool,
    mon_heal_blocked: bool,
    mon_vuln_pct: int,
    hero_vuln_pct: int,
    hero_flat_taken: int,
    buff_block_turn0: int,
    weapons: Tuple[Tuple[int, int, int], ...],
    max_turns: int,
) -> Tuple[int, int, int, int, bool]:
    w_durs = tuple(w[1] for w in weapons)
    chill_avail = has_chill_perk
    cur_net = 0
    cur_peak = 0
    turns = 0
    for turn_i in range(max_turns):
        if mon_hp <= 0:
            break
        turns += 1
        (
            mon_hp,
            mon_armor,
            mon_block,
            atk_idx,
            mon_stun_turns,
            mon_frozen,
            chill_avail,
            mon_poison,
            mon_flying,
            mon_enrage,
            w_durs,
            d_net,
            d_peak,
            _,
            killed,
        ) = _step_round(
            mon_hp=mon_hp,
            mon_max_hp=mon_max_hp,
            mon_armor=mon_armor,
            mon_block=mon_block,
            atk_idx=atk_idx,
            cycle=cycle,
            hero_atk=hero_atk,
            hero_base_atk_stat=hero_base_atk_stat,
            hero_piercing=hero_piercing,
            hero_quick=hero_quick,
            hero_thorns_base=hero_thorns_base,
            has_thorny_perk=has_thorny_perk,
            has_cautious_perk=has_cautious_perk,
            has_fencer_perk=has_fencer_perk,
            mon_stun_turns=mon_stun_turns,
            mon_frozen=mon_frozen,
            chill_avail=chill_avail,
            mon_poison=mon_poison,
            mon_burn=mon_burn,
            mon_flying=mon_flying,
            mon_enrage=mon_enrage,
            mon_has_enrage=mon_has_enrage,
            mon_pack_bonus=mon_pack_bonus,
            mon_is_treant=mon_is_treant,
            mon_is_slime=mon_is_slime,
            mon_is_dragon=mon_is_dragon,
            mon_is_elmer=mon_is_elmer,
            mon_heal_blocked=mon_heal_blocked,
            mon_vuln_pct=mon_vuln_pct,
            hero_vuln_pct=hero_vuln_pct,
            hero_flat_taken=hero_flat_taken,
            buff_block=buff_block_turn0 if turn_i == 0 else 0,
            armor_block=0,
            oniguard_heal=0,
            spiked_thorns=0,
            armor_used_count=0,
            weapons=weapons,
            w_durs=w_durs,
        )
        if cur_net + d_peak > cur_peak:
            cur_peak = cur_net + d_peak
        cur_net += d_net
        if killed:
            return cur_net, max(0, cur_peak), 0, turns, True
    return cur_net, max(0, cur_peak), 0, turns, mon_hp <= 0


def _solve_armor_dp(
    *,
    mon_hp: int,
    mon_max_hp: int,
    mon_armor: int,
    mon_block: int,
    atk_idx: int,
    cycle: Tuple[AtkSpec, ...],
    hero_atk: int,
    hero_base_atk_stat: int,
    hero_piercing: bool,
    hero_quick: bool,
    hero_thorns_base: int,
    has_thorny_perk: bool,
    has_cautious_perk: bool,
    has_chill_perk: bool,
    has_fencer_perk: bool,
    armors: Tuple[Tuple[int, int, int, int, int], ...],
    armor_mult: int,
    weapons: Tuple[Tuple[int, int, int], ...],
    mon_stun_turns: int,
    mon_frozen: bool,
    mon_poison: int,
    mon_burn: int,
    mon_flying: bool,
    mon_enrage: int,
    mon_has_enrage: bool,
    mon_pack_bonus: bool,
    mon_is_treant: bool,
    mon_is_slime: bool,
    mon_is_dragon: bool,
    mon_is_elmer: bool,
    mon_heal_blocked: bool,
    mon_vuln_pct: int,
    hero_vuln_pct: int,
    hero_flat_taken: int,
    buff_block_turn0: int,
    max_turns: int,
) -> Tuple[int, int, int, int, bool]:
    # armor tuple: (block_amt, dur, is_parry_cond, oniguard_count, spiked_thorns)
    n_arm = len(armors)
    n_cyc = len(cycle)
    init_durs = tuple(a[1] for a in armors)
    init_wdurs = tuple(w[1] for w in weapons)

    # Memo returns best (fail_flag, peak_loss, net_loss, dur_used, turns_left) from state onward
    memo: Dict[Tuple[Any, ...], Tuple[int, int, int, int, int]] = {}

    def _dp(
        turn_i: int,
        m_hp: int,
        m_arm: int,
        m_blk: int,
        a_idx: int,
        durs: Tuple[int, ...],
        w_durs: Tuple[int, ...],
        stun_t: int,
        frozen: bool,
        chill_av: bool,
        poison: int,
        flying: bool,
        enrage: int,
    ) -> Tuple[int, int, int, int, int]:
        if m_hp <= 0:
            return (0, 0, 0, 0, 0)
        if turn_i >= max_turns:
            return (1, 0, 0, 0, 0)

        key = (
            turn_i,
            m_hp,
            m_arm,
            m_blk,
            a_idx,
            durs,
            w_durs,
            stun_t,
            frozen,
            chill_av,
            poison,
            flying,
            enrage,
        )
        hit = memo.get(key)
        if hit is not None:
            return hit

        spec = cycle[a_idx] if n_cyc > 0 else AtkSpec((), 0, 0, 0, False, False, False, False, False, True)
        can_atk = stun_t <= 0
        hero_first = not (can_atk and spec.is_quick and not hero_quick)

        # Estimate incoming damage upper bound for deduplicating overkill armor subsets
        raw_sum = sum(spec.dmg_details) if spec.dmg_details else 0
        parry_cond_ok = can_atk and (not spec.is_piercing) and raw_sum > 0

        # Non-dominated choices keyed by (eff_block_clamped, oniguard_cnt, spiked_th, thorny_ok) -> (dur_cost, armor_blk, used_indices)
        choices: Dict[Tuple[int, int, int, bool], Tuple[int, int, Tuple[int, ...]]] = {}
        choices[(0, 0, 0, False)] = (0, 0, ())

        # If hero attacks first and bare punch + weapons kills immediately, armors cannot help
        skip_armors = False
        if hero_first and (hero_atk >= m_hp + m_blk + m_arm):
            skip_armors = True
        elif not any(d > 0 for d in durs):
            skip_armors = True

        if not skip_armors:
            max_single_incoming = 0
            if can_atk and not spec.is_piercing and spec.dmg_details:
                mod_est = _compute_mod_dmgs(spec, enrage, mon_pack_bonus, mon_is_dragon, mon_burn, frozen, False)
                for md in mod_est:
                    inc = int((md + hero_flat_taken) * (1.0 + hero_vuln_pct / 100.0))
                    if inc > max_single_incoming:
                        max_single_incoming = inc

            for mask in range(1, 1 << n_arm):
                valid = True
                a_blk = 0
                oni = 0
                spiked = 0
                used: List[int] = []
                for j in range(n_arm):
                    if (mask >> j) & 1:
                        if durs[j] <= 0:
                            valid = False
                            break
                        b_amt, _, is_parry, oni_j, sp_j = armors[j]
                        if is_parry and not parry_cond_ok:
                            valid = False
                            break
                        a_blk += b_amt * armor_mult
                        oni += oni_j
                        spiked += sp_j
                        used.append(j)
                if not valid:
                    continue
                b_cap = a_blk if max_single_incoming == 0 else min(a_blk, max_single_incoming)
                thorny_ok = has_thorny_perk and ((a_blk + (buff_block_turn0 if turn_i == 0 else 0)) > 3)
                ckey = (b_cap, oni, spiked, thorny_ok)
                cost = len(used)
                prev = choices.get(ckey)
                if prev is None or cost < prev[0]:
                    choices[ckey] = (cost, a_blk, tuple(used))

        best: Optional[Tuple[int, int, int, int, int]] = None
        b_blk_t0 = buff_block_turn0 if turn_i == 0 else 0
        for _, (_, a_blk, used_indices) in choices.items():
            oni = sum(armors[j][3] for j in used_indices)
            spiked = sum(armors[j][4] for j in used_indices)
            (
                nm_hp,
                nm_arm,
                nm_blk,
                na_idx,
                nstun,
                nfroz,
                nchill,
                npois,
                nfly,
                nenr,
                nwdurs,
                d_net,
                d_peak,
                arm_exhausted,
                killed,
            ) = _step_round(
                mon_hp=m_hp,
                mon_max_hp=mon_max_hp,
                mon_armor=m_arm,
                mon_block=m_blk,
                atk_idx=a_idx,
                cycle=cycle,
                hero_atk=hero_atk,
                hero_base_atk_stat=hero_base_atk_stat,
                hero_piercing=hero_piercing,
                hero_quick=hero_quick,
                hero_thorns_base=hero_thorns_base,
                has_thorny_perk=has_thorny_perk,
                has_cautious_perk=has_cautious_perk,
                has_fencer_perk=has_fencer_perk,
                mon_stun_turns=stun_t,
                mon_frozen=frozen,
                chill_avail=chill_av,
                mon_poison=poison,
                mon_burn=mon_burn,
                mon_flying=flying,
                mon_enrage=enrage,
                mon_has_enrage=mon_has_enrage,
                mon_pack_bonus=mon_pack_bonus,
                mon_is_treant=mon_is_treant,
                mon_is_slime=mon_is_slime,
                mon_is_dragon=mon_is_dragon,
                mon_is_elmer=mon_is_elmer,
                mon_heal_blocked=mon_heal_blocked,
                mon_vuln_pct=mon_vuln_pct,
                hero_vuln_pct=hero_vuln_pct,
                hero_flat_taken=hero_flat_taken,
                buff_block=b_blk_t0,
                armor_block=a_blk,
                oniguard_heal=oni,
                spiked_thorns=spiked,
                armor_used_count=len(used_indices),
                weapons=weapons,
                w_durs=w_durs,
            )
            if arm_exhausted and used_indices:
                ndurs_list = list(durs)
                for j in used_indices:
                    ndurs_list[j] = max(0, ndurs_list[j] - 1)
                ndurs = tuple(ndurs_list)
                d_dur = len(used_indices)
            else:
                ndurs = durs
                d_dur = 0

            if killed:
                cand = (0, max(0, d_peak), d_net, d_dur, 1)
            else:
                sub_fail, sub_peak, sub_net, sub_dur, sub_turns = _dp(
                    turn_i + 1,
                    nm_hp,
                    nm_arm,
                    nm_blk,
                    na_idx,
                    ndurs,
                    nwdurs,
                    nstun,
                    nfroz,
                    nchill,
                    npois,
                    nfly,
                    nenr,
                )
                cand_peak = max(0, max(d_peak, d_net + sub_peak))
                cand = (sub_fail, cand_peak, d_net + sub_net, d_dur + sub_dur, 1 + sub_turns)

            if best is None or cand < best:
                best = cand

        assert best is not None
        memo[key] = best
        return best

    fail, peak, net, dur_used, turns = _dp(
        0,
        mon_hp,
        mon_armor,
        mon_block,
        atk_idx,
        init_durs,
        init_wdurs,
        mon_stun_turns,
        mon_frozen,
        has_chill_perk,
        mon_poison,
        mon_flying,
        mon_enrage,
    )
    return net, max(0, peak), dur_used, turns, (fail == 0)


@lru_cache(maxsize=65536)
def calc_battle_hp_cost(
    mon_hp: int,
    mon_max_hp: int,
    mon_armor: int,
    mon_block: int,
    atk_idx: int,
    cycle: Tuple[AtkSpec, ...],
    hero_atk: int,
    hero_base_atk_stat: int = 2,
    hero_piercing: bool = False,
    hero_quick: bool = False,
    hero_thorns_base: int = 0,
    has_thorny_perk: bool = False,
    has_cautious_perk: bool = False,
    has_chill_perk: bool = False,
    has_fencer_perk: bool = False,
    armors: Tuple[Tuple[int, int, int, int, int], ...] = (),
    armor_mult: int = 1,
    weapons: Tuple[Tuple[int, int, int], ...] = (),
    mon_stun_turns: int = 0,
    mon_frozen: bool = False,
    mon_poison: int = 0,
    mon_burn: int = 0,
    mon_flying: bool = False,
    mon_enrage: int = 0,
    mon_has_enrage: bool = False,
    mon_pack_bonus: bool = False,
    mon_is_treant: bool = False,
    mon_is_slime: bool = False,
    mon_is_viking: bool = False,
    mon_is_dragon: bool = False,
    mon_is_elmer: bool = False,
    mon_heal_blocked: bool = False,
    mon_vuln_pct: int = 0,
    hero_vuln_pct: int = 0,
    hero_flat_taken: int = 0,
    buff_block_turn0: int = 0,
    max_turns: int = 25,
) -> Tuple[int, int, int, int, bool]:
    """Return `(net_hp_loss, peak_hp_loss, dur_used, turns, killed)` using monster's exact attack cycle."""
    eff_armors = () if mon_is_viking else armors
    eff_weapons = () if mon_is_slime else weapons
    if not eff_armors:
        return _solve_bare_loop(
            mon_hp=mon_hp,
            mon_max_hp=mon_max_hp,
            mon_armor=mon_armor,
            mon_block=mon_block,
            atk_idx=atk_idx,
            cycle=cycle,
            hero_atk=hero_atk,
            hero_base_atk_stat=hero_base_atk_stat,
            hero_piercing=hero_piercing,
            hero_quick=hero_quick,
            hero_thorns_base=hero_thorns_base,
            has_thorny_perk=has_thorny_perk,
            has_cautious_perk=has_cautious_perk,
            has_chill_perk=has_chill_perk,
            has_fencer_perk=has_fencer_perk,
            mon_stun_turns=mon_stun_turns,
            mon_frozen=mon_frozen,
            mon_poison=mon_poison,
            mon_burn=mon_burn,
            mon_flying=mon_flying,
            mon_enrage=mon_enrage,
            mon_has_enrage=mon_has_enrage,
            mon_pack_bonus=mon_pack_bonus,
            mon_is_treant=mon_is_treant,
            mon_is_slime=mon_is_slime,
            mon_is_dragon=mon_is_dragon,
            mon_is_elmer=mon_is_elmer,
            mon_heal_blocked=mon_heal_blocked,
            mon_vuln_pct=mon_vuln_pct,
            hero_vuln_pct=hero_vuln_pct,
            hero_flat_taken=hero_flat_taken,
            buff_block_turn0=buff_block_turn0,
            weapons=eff_weapons,
            max_turns=max_turns,
        )
    return _solve_armor_dp(
        mon_hp=mon_hp,
        mon_max_hp=mon_max_hp,
        mon_armor=mon_armor,
        mon_block=mon_block,
        atk_idx=atk_idx,
        cycle=cycle,
        hero_atk=hero_atk,
        hero_base_atk_stat=hero_base_atk_stat,
        hero_piercing=hero_piercing,
        hero_quick=hero_quick,
        hero_thorns_base=hero_thorns_base,
        has_thorny_perk=has_thorny_perk,
        has_cautious_perk=has_cautious_perk,
        has_chill_perk=has_chill_perk,
        has_fencer_perk=has_fencer_perk,
        armors=eff_armors,
        armor_mult=armor_mult,
        weapons=eff_weapons,
        mon_stun_turns=mon_stun_turns,
        mon_frozen=mon_frozen,
        mon_poison=mon_poison,
        mon_burn=mon_burn,
        mon_flying=mon_flying,
        mon_enrage=mon_enrage,
        mon_has_enrage=mon_has_enrage,
        mon_pack_bonus=mon_pack_bonus,
        mon_is_treant=mon_is_treant,
        mon_is_slime=mon_is_slime,
        mon_is_dragon=mon_is_dragon,
        mon_is_elmer=mon_is_elmer,
        mon_heal_blocked=mon_heal_blocked,
        mon_vuln_pct=mon_vuln_pct,
        hero_vuln_pct=hero_vuln_pct,
        hero_flat_taken=hero_flat_taken,
        buff_block_turn0=buff_block_turn0,
        max_turns=max_turns,
    )


def _finalize_projection(
    cycle: Tuple[AtkSpec, ...],
    atk_idx: int,
    mon_enrage: int,
    mon_pack_bonus: bool,
    mon_is_dragon: bool,
    mon_burn: int,
    mon_frozen: bool,
    mon_stun_turns: int,
    hero_hp: int,
    bare_res: Tuple[int, int, int, int, bool],
    opt_res: Tuple[int, int, int, int, bool],
) -> Dict[str, float]:
    n_cyc = len(cycle)
    if n_cyc > 0:
        cur_spec = cycle[atk_idx % n_cyc]
        nxt_spec = cycle[(atk_idx + 1) % n_cyc]
        if mon_stun_turns > 0 or cur_spec.is_noop:
            next_dmg = 0
        else:
            next_dmg = sum(
                _compute_mod_dmgs(cur_spec, mon_enrage, mon_pack_bonus, mon_is_dragon, mon_burn, mon_frozen, False)
            )
        after_next_dmg = (
            0
            if nxt_spec.is_noop
            else sum(
                _compute_mod_dmgs(nxt_spec, mon_enrage, mon_pack_bonus, mon_is_dragon, mon_burn, False, False)
            )
        )
        next_special = 1.0 if (_atk_spec_is_special(cur_spec) and not cur_spec.is_noop and mon_stun_turns <= 0) else 0.0
    else:
        next_dmg = 0
        after_next_dmg = 0
        next_special = 0.0

    bare_net = max(0, bare_res[0])
    opt_net, opt_peak, opt_dur, _, opt_killed = opt_res
    return {
        "bare_hp_loss": float(bare_net),
        "opt_hp_loss": float(max(0, opt_net)),
        "opt_dur_used": float(max(0, opt_dur)),
        "opt_can_kill_safely": 1.0 if (opt_killed and opt_peak < hero_hp) else 0.0,
        "next_atk_dmg": float(max(0, next_dmg)),
        "next_atk_is_special": next_special,
        "after_next_atk_dmg": float(max(0, after_next_dmg)),
    }


def _hero_static_atk_bonus_sim(
    sim: KrumitSimulator,
    m: Tile,
    total_monsters: int,
    num_belt: int,
    sneaky_override: Optional[bool] = None,
) -> int:
    d = sim.dungeon
    assert d is not None
    atk = d.hero.attack.current
    for perk in d.hero.perks:
        pid = perk.id
        if pid == "Bandit":
            m_idx = d.board.index_of(m)
            if m_idx != -1 and all(
                adj is None or not adj.is_monster for adj in d.board.adjacent_tiles(m_idx)
            ):
                atk += 1
        elif pid == "Reaper" and not m.hp.is_max:
            atk += 1
        elif pid == "Judicator" and d.health_lost >= 15:
            atk += 1
        elif pid == "Hornet" and "Poison" in m.buffs:
            atk += 1
        elif pid == "Beggar" and num_belt == 0:
            atk += 1
        elif pid == "Scrapper" and (m.armor > 0 or m.block > 0):
            atk += 2
        elif pid == "PackRat" and num_belt == 4:
            atk += 1
        elif pid == "GreedyPerk":
            atk += 1 if d.gold >= 4 else -1
        elif pid == "Valiant" and total_monsters >= 6:
            atk += 2
        elif pid == "Privileged":
            atk -= 1
        elif pid == "Crafty" and "Stunned" in m.buffs:
            atk += 1
        elif pid == "Giantslayer" and m.is_boss:
            atk += 2
        elif pid == "Elementalist" and ("Burn" in m.buffs or "Frozen" in m.buffs):
            atk += 1
        elif pid == "Sneaky":
            sneaky_avail = (not perk.sneaky_used) if sneaky_override is None else bool(sneaky_override)
            if sneaky_avail:
                atk += 1
    m_idx = d.board.index_of(m)
    if m_idx != -1:
        for adj in d.board.adjacent_tiles(m_idx):
            if adj is not None and adj.adjacent_passive_damage != 0:
                atk += adj.adjacent_passive_damage
    for b in d.hero.buffs.values():
        if b.id == "Rage":
            atk += b.flat_damage_added
        elif b.id == "Berserk":
            atk += b.level * 2
        elif b.id == "FrenzyBuff":
            atk += b.damage_bonus * (b.level + 1)
        elif b.id == "WagguBuff":
            atk += 1
        elif b.id == "BlockBuff":
            atk -= 1
    if "Vulnerable" in m.buffs:
        pass
    return max(0, atk)


def calc_board_monster_projections(sim: KrumitSimulator, catalog: Catalog) -> Dict[int, Dict[str, float]]:
    """Compute exact pre-battle / mid-battle HP cost projections for every board monster."""
    d = sim.dungeon
    if d is None:
        return {}

    hero_hp = int(d.hero.hp.current)
    hero_base_atk_stat = int(d.hero.attack.current)
    perks = {p.id: p for p in d.hero.perks}
    has_thorny = "Thorny" in perks
    has_cautious = "Cautious" in perks
    chill_perk = perks.get("Chill")
    has_chill_perk_held = chill_perk is not None
    live_chill_avail = chill_perk is not None and bool(chill_perk.chill_can_use)
    sneaky_perk = perks.get("Sneaky")
    has_sneaky_perk_held = sneaky_perk is not None
    live_sneaky_avail = sneaky_perk is not None and (not bool(sneaky_perk.sneaky_used))
    has_ghostly_perk_held = "Ghostly" in perks
    has_fencer = "Fencer" in perks

    hero_buffs = d.hero.buffs
    armor_mult = 2 if "Resilient" in hero_buffs else 1
    hero_vuln_pct = (hero_buffs["Vulnerable"].level + 1) * 25 if "Vulnerable" in hero_buffs else 0
    hero_flat_taken = 1 if "Berserk" in hero_buffs else 0
    buff_block_turn0 = 0
    for b in hero_buffs.values():
        if b.id == "TempBlockBuff":
            buff_block_turn0 += b.level
        elif b.id == "IronSkinBuff":
            buff_block_turn0 += 4 * (b.level + 1)
        elif b.id in ("BlockBuff", "ScaredyCat"):
            buff_block_turn0 += 2

    hero_quick = "StealthBuff" in hero_buffs
    armors_list: List[Tuple[int, int, int, int, int]] = []
    weapons_list: List[Tuple[int, int, int]] = []
    holding_toxic_blood = False
    num_belt = 0
    for bt in d.belt.tiles:
        if bt is None:
            continue
        num_belt += 1
        if bt.id == "ToxicBlood":
            holding_toxic_blood = True
        if bt.item_type == "Armor" and bt.is_quick_tile:
            hero_quick = True
        dur = int(bt.durability.current)
        if bt.item_type == "Armor" and bt.can_use and dur > 0:
            blk = int(bt.base_block + bt.bonus_block)
            is_parry = 1 if "Parry" in bt.effect_ids else 0
            oni = 1 if "OniguardHelm" in bt.effect_ids else 0
            spk = 2 if "SpikedShield" in bt.effect_ids else 0
            armors_list.append((blk, dur, is_parry, oni, spk))
        elif bt.is_melee_weapon and bt.can_use and (dur > 0 or bt.durability.max == 0):
            eff_dur = dur if bt.durability.max > 0 else 25
            wdmg = int(bt.base_damage) + (2 if has_cautious else 0)
            weapons_list.append((wdmg, eff_dur, 1 if bt.is_piercing else 0))

    armors_tuple = tuple(armors_list)
    weapons_tuple = tuple(weapons_list)
    has_toxic_vault = "ToxicVault" in d.special_effects
    total_monsters = sum(1 for t in d.board.tiles if t is not None and t.is_monster)
    cur_battle_slot = int(d.battle.monster_slot) if d.battle is not None else -1

    out: Dict[int, Dict[str, float]] = {}
    for slot_i, m in enumerate(d.board.tiles):
        if m is None or not m.is_monster:
            continue
        if m.attacks:
            cycle = cycle_from_attacks(m.attacks)
        else:
            cycle = get_monster_cycle(m.id, catalog, has_toxic_vault=has_toxic_vault)

        in_this_battle = (d.battle is not None and cur_battle_slot == slot_i)
        slot_has_chill = live_chill_avail if in_this_battle else has_chill_perk_held
        slot_sneaky_avail = live_sneaky_avail if in_this_battle else has_sneaky_perk_held
        slot_hero_quick = hero_quick if in_this_battle else (hero_quick or (has_ghostly_perk_held and hero_hp <= 2))

        atk_idx = int(m.attack_index) % max(1, len(cycle)) if cycle else 0
        hero_atk = _hero_static_atk_bonus_sim(
            sim, m, total_monsters, num_belt, sneaky_override=slot_sneaky_avail
        )
        mb = m.buffs
        stun_turns = (mb["Stunned"].level + 1) if "Stunned" in mb and mb["Stunned"].level >= 0 else 0
        m_frozen = "Frozen" in mb
        m_poison = (mb["Poison"].level + 1) if "Poison" in mb and mb["Poison"].level >= 0 else 0
        m_burn = (mb["Burn"].level + 1) if "Burn" in mb and mb["Burn"].level >= 0 else 0
        m_vuln_pct = (mb["Vulnerable"].level + 1) * 25 if "Vulnerable" in mb else 0
        m_flying = "Flying" in m.special_ids
        m_enrage = int(m.enrage_count)
        m_has_enrage = "Enrage" in m.effect_ids
        m_pack = bool(m.pack_bonus_active)
        m_treant = "Treant" in m.special_ids or m.id == "Treant"
        m_slime = m.cant_equip_other_type == "Attack" or m.id == "Slime"
        m_viking = m.cant_equip_other_type == "Armor" or m.id == "Viking"
        m_dragon = "Dragon" in m.effect_ids or m.id == "Dragon"
        m_elmer = "Elmer" in m.special_ids or m.id == "Elmer"
        m_heal_blocked = ("ModifyHealing" in mb) or (m.id == "Cardoso" and holding_toxic_blood)

        common_kwargs = dict(
            mon_hp=int(m.hp.current),
            mon_max_hp=int(m.hp.max),
            mon_armor=int(m.armor),
            mon_block=int(m.block),
            atk_idx=atk_idx,
            cycle=cycle,
            hero_atk=hero_atk,
            hero_base_atk_stat=hero_base_atk_stat,
            hero_piercing=False,
            hero_quick=slot_hero_quick,
            hero_thorns_base=0,
            has_thorny_perk=has_thorny,
            has_cautious_perk=has_cautious,
            has_chill_perk=slot_has_chill,
            has_fencer_perk=has_fencer,
            armor_mult=armor_mult,
            mon_stun_turns=stun_turns,
            mon_frozen=m_frozen,
            mon_poison=m_poison,
            mon_burn=m_burn,
            mon_flying=m_flying,
            mon_enrage=m_enrage,
            mon_has_enrage=m_has_enrage,
            mon_pack_bonus=m_pack,
            mon_is_treant=m_treant,
            mon_is_slime=m_slime,
            mon_is_viking=m_viking,
            mon_is_dragon=m_dragon,
            mon_is_elmer=m_elmer,
            mon_heal_blocked=m_heal_blocked,
            mon_vuln_pct=m_vuln_pct,
            hero_vuln_pct=hero_vuln_pct,
            hero_flat_taken=hero_flat_taken,
            buff_block_turn0=buff_block_turn0,
        )
        bare_res = calc_battle_hp_cost(**common_kwargs, armors=(), weapons=())
        if armors_tuple or (weapons_tuple and not m_slime):
            opt_res = calc_battle_hp_cost(**common_kwargs, armors=armors_tuple, weapons=weapons_tuple)
        else:
            opt_res = bare_res

        out[slot_i] = _finalize_projection(
            cycle=cycle,
            atk_idx=atk_idx,
            mon_enrage=m_enrage,
            mon_pack_bonus=m_pack,
            mon_is_dragon=m_dragon,
            mon_burn=m_burn,
            mon_frozen=m_frozen,
            mon_stun_turns=stun_turns,
            hero_hp=hero_hp,
            bare_res=bare_res,
            opt_res=opt_res,
        )
    return out


def calc_board_monster_projections_from_dict(
    state: Dict[str, Any],
    catalog: Catalog,
) -> Dict[int, Dict[str, float]]:
    """Serialized state-dict fallback producing the same board projections without live sim."""
    dungeon = state.get("dungeon")
    if dungeon is None:
        return {}
    meta = state.get("meta") or {}
    hero = dungeon.get("hero") or {}
    hp_raw = hero.get("hp", 0)
    atk_raw = hero.get("attack", 0)
    hero_hp = int(hp_raw.get("current", 0) if isinstance(hp_raw, dict) else (hp_raw or 0))
    hero_base_atk_stat = int(atk_raw.get("current", 0) if isinstance(atk_raw, dict) else (atk_raw or 0))
    perks = {p.get("id"): p for p in (meta.get("perks") or hero.get("perks") or [])}
    has_thorny = "Thorny" in perks
    has_cautious = "Cautious" in perks
    chill_p = perks.get("Chill")
    has_chill_perk_held = chill_p is not None
    live_chill_avail = chill_p is not None and bool(chill_p.get("chillCanUse", True))
    sneaky_p = perks.get("Sneaky")
    has_sneaky_perk_held = sneaky_p is not None
    live_sneaky_avail = sneaky_p is not None and (not bool(sneaky_p.get("sneakyUsed", False)))
    has_ghostly_perk_held = "Ghostly" in perks
    has_fencer = "Fencer" in perks

    hero_buffs = {b.get("id"): b for b in (hero.get("buffs") or [])}
    armor_mult = 2 if "Resilient" in hero_buffs else 1
    hero_vuln_pct = (int(hero_buffs["Vulnerable"].get("level", 0)) + 1) * 25 if "Vulnerable" in hero_buffs else 0
    hero_flat_taken = 1 if "Berserk" in hero_buffs else 0
    buff_block_turn0 = 0
    for bid, b in hero_buffs.items():
        if bid == "TempBlockBuff":
            buff_block_turn0 += int(b.get("level", 0))
        elif bid == "IronSkinBuff":
            buff_block_turn0 += 4 * (int(b.get("level", 0)) + 1)
        elif bid in ("BlockBuff", "ScaredyCat"):
            buff_block_turn0 += 2

    hero_quick = "StealthBuff" in hero_buffs
    armors_list: List[Tuple[int, int, int, int, int]] = []
    weapons_list: List[Tuple[int, int, int]] = []
    holding_toxic_blood = False
    num_belt = 0
    belt_slots = (dungeon.get("belt") or {}).get("slots") or []
    for bs in belt_slots[:4]:
        if bs is None:
            continue
        num_belt += 1
        bt = bs.get("tile") or {}
        bid = bt.get("id") or ""
        if bid == "ToxicBlood":
            holding_toxic_blood = True
        if bt.get("itemType") == "Armor" and bt.get("isQuick", False):
            hero_quick = True
        dur = int(bt.get("durability", 0))
        max_dur = int(bt.get("maxDurability", 0))
        can_use = bool(bt.get("canUse", True))
        if bt.get("itemType") == "Armor" and can_use and dur > 0:
            blk = int(bt.get("blockAdded", 0))
            is_parry = 1 if bid == "Parry" else 0
            oni = 1 if bid == "OniguardHelm" else 0
            spk = 2 if bid == "SpikedShield" else 0
            armors_list.append((blk, dur, is_parry, oni, spk))
        elif bt.get("tileType") == "Item" and bt.get("itemType") == "Attack" and can_use and (dur > 0 or max_dur == 0):
            eff_dur = dur if max_dur > 0 else 25
            wdmg = int(bt.get("damageAmount", 0)) + (2 if has_cautious else 0)
            weapons_list.append((wdmg, eff_dur, 1 if bt.get("isPiercing", False) else 0))

    armors_tuple = tuple(armors_list)
    weapons_tuple = tuple(weapons_list)
    special_effects = set(dungeon.get("specialEffects") or [])
    has_toxic_vault = "ToxicVault" in special_effects

    board_entries = dungeon.get("board") or []
    total_monsters = sum(
        1
        for e in board_entries[:9]
        if e is not None and (e.get("tile") or {}).get("monster") is not None
    )
    gold = int(dungeon.get("gold", 0))
    health_lost = int(dungeon.get("healthLost", 0))
    battle = dungeon.get("battle")
    cur_battle_slot = int(battle["monsterSlot"]) if (battle is not None and battle.get("monsterSlot") is not None) else -1

    out: Dict[int, Dict[str, float]] = {}
    for slot_i in range(min(9, len(board_entries))):
        entry = board_entries[slot_i]
        if entry is None:
            continue
        tile = entry.get("tile") or {}
        mon = tile.get("monster")
        if mon is None:
            continue
        tid = tile.get("id") or ""
        cycle = get_monster_cycle(tid, catalog, has_toxic_vault=has_toxic_vault)
        in_this_battle = (battle is not None and cur_battle_slot == slot_i)
        slot_has_chill = live_chill_avail if in_this_battle else has_chill_perk_held
        slot_sneaky_avail = live_sneaky_avail if in_this_battle else has_sneaky_perk_held
        slot_hero_quick = hero_quick if in_this_battle else (hero_quick or (has_ghostly_perk_held and hero_hp <= 2))
        atk_idx = int(mon.get("attackIndex", 0)) % max(1, len(cycle)) if cycle else 0
        m_hp = int(mon.get("hp", 0))
        m_max_hp = int(mon.get("maxHp", m_hp))
        m_arm = int(mon.get("armor", 0))
        m_blk = int(mon.get("block", 0))
        mb = {b.get("id"): b for b in (mon.get("buffs") or [])}

        # Approximate static hero attack bonus from perks & buffs
        hero_atk = hero_base_atk_stat
        if "Privileged" in perks:
            hero_atk -= 1
        if "GreedyPerk" in perks:
            hero_atk += 1 if gold >= 4 else -1
        if "Reaper" in perks and m_hp < m_max_hp:
            hero_atk += 1
        if "Judicator" in perks and health_lost >= 15:
            hero_atk += 1
        if "Beggar" in perks and num_belt == 0:
            hero_atk += 1
        if "PackRat" in perks and num_belt == 4:
            hero_atk += 1
        if "Scrapper" in perks and (m_arm > 0 or m_blk > 0):
            hero_atk += 2
        if "Valiant" in perks and total_monsters >= 6:
            hero_atk += 2
        if "Giantslayer" in perks and bool(mon.get("isBoss", False)):
            hero_atk += 2
        if "Elementalist" in perks and ("Burn" in mb or "Frozen" in mb or bool(mon.get("isFrozen", False))):
            hero_atk += 1
        if "Hornet" in perks and "Poison" in mb:
            hero_atk += 1
        if "Crafty" in perks and "Stunned" in mb:
            hero_atk += 1
        if slot_sneaky_avail:
            hero_atk += 1
        hero_atk = max(0, hero_atk)

        stun_turns = (int(mb["Stunned"].get("level", 0)) + 1) if ("Stunned" in mb and int(mb["Stunned"].get("level", 0)) >= 0) else 0
        m_frozen = ("Frozen" in mb) or bool(mon.get("isFrozen", False))
        m_poison = (int(mb["Poison"].get("level", 0)) + 1) if ("Poison" in mb and int(mb["Poison"].get("level", 0)) >= 0) else 0
        m_burn = (int(mb["Burn"].get("level", 0)) + 1) if ("Burn" in mb and int(mb["Burn"].get("level", 0)) >= 0) else 0
        m_vuln_pct = (int(mb["Vulnerable"].get("level", 0)) + 1) * 25 if "Vulnerable" in mb else 0

        spec_desc = str(mon.get("specialDescription") or "").lower()
        m_flying = bool(mon.get("isFlying", False)) or ("flying" in spec_desc)
        m_enrage = int(mon.get("enrageCount", 0))
        m_has_enrage = tid in ("Gargoyle", "RageBeast") or ("+1 attack" in spec_desc)
        m_pack = bool(mon.get("packBonusActive", False))
        m_treant = tid == "Treant"
        m_slime = tid == "Slime"
        m_viking = (tid == "Viking") or ("can't equip armor" in spec_desc)
        m_dragon = tid == "Dragon"
        m_elmer = tid == "Elmer"
        m_heal_blocked = ("ModifyHealing" in mb) or (tid == "Cardoso" and holding_toxic_blood)

        common_kwargs = dict(
            mon_hp=m_hp,
            mon_max_hp=m_max_hp,
            mon_armor=m_arm,
            mon_block=m_blk,
            atk_idx=atk_idx,
            cycle=cycle,
            hero_atk=hero_atk,
            hero_base_atk_stat=hero_base_atk_stat,
            hero_piercing=False,
            hero_quick=slot_hero_quick,
            hero_thorns_base=0,
            has_thorny_perk=has_thorny,
            has_cautious_perk=has_cautious,
            has_chill_perk=slot_has_chill,
            has_fencer_perk=has_fencer,
            armor_mult=armor_mult,
            mon_stun_turns=stun_turns,
            mon_frozen=m_frozen,
            mon_poison=m_poison,
            mon_burn=m_burn,
            mon_flying=m_flying,
            mon_enrage=m_enrage,
            mon_has_enrage=m_has_enrage,
            mon_pack_bonus=m_pack,
            mon_is_treant=m_treant,
            mon_is_slime=m_slime,
            mon_is_viking=m_viking,
            mon_is_dragon=m_dragon,
            mon_is_elmer=m_elmer,
            mon_heal_blocked=m_heal_blocked,
            mon_vuln_pct=m_vuln_pct,
            hero_vuln_pct=hero_vuln_pct,
            hero_flat_taken=hero_flat_taken,
            buff_block_turn0=buff_block_turn0,
        )
        bare_res = calc_battle_hp_cost(**common_kwargs, armors=(), weapons=())
        if armors_tuple or (weapons_tuple and not m_slime):
            opt_res = calc_battle_hp_cost(**common_kwargs, armors=armors_tuple, weapons=weapons_tuple)
        else:
            opt_res = bare_res

        out[slot_i] = _finalize_projection(
            cycle=cycle,
            atk_idx=atk_idx,
            mon_enrage=m_enrage,
            mon_pack_bonus=m_pack,
            mon_is_dragon=m_dragon,
            mon_burn=m_burn,
            mon_frozen=m_frozen,
            mon_stun_turns=stun_turns,
            hero_hp=hero_hp,
            bare_res=bare_res,
            opt_res=opt_res,
        )
    return out


_ZERO_FLEE_PREVIEW: Dict[str, float] = {
    "flee_hp_loss": 0.0,
    "flee_is_lethal": 0.0,
    "flee_is_free": 0.0,
    "flee_reenter_hp_saving": 0.0,
    "flee_resets_count": 0.0,
    "flee_can_buy_board_help": 0.0,
}

_BOARD_HELP_TILE_IDS = frozenset(
    {
        "BlessingOfHealth",
        "HealthPotion",
        "FlaskOfRehydration",
        "PotionOfRegeneration",
        "LiquidArmor",
        "ArmorUp",
        "DefensiveStance",
        "Tranquilizer",
        "Slam",
    }
)
_BAD_FLEE_DEBUFFS = ("Poison", "Wounded", "Disarm", "Vulnerable", "Bleed")


def _can_buy_board_help(sim: KrumitSimulator) -> float:
    d = sim.dungeon
    if d is None:
        return 0.0
    from sim.effects import can_tile_be_selected_on_board

    for bt in d.board.tiles:
        if bt is None or bt.is_monster:
            continue
        if not can_tile_be_selected_on_board(bt, d):
            continue
        if not sim._can_acquire_board_tile(bt):
            continue
        if (
            bt.item_type == "Armor"
            or bt.base_block > 0
            or bt.heal_amount > 0
            or bt.health_bonus_on_acquire > 0
            or bt.id in _BOARD_HELP_TILE_IDS
        ):
            return 1.0
    return 0.0


def calc_flee_vs_stay_preview(
    sim: KrumitSimulator,
    catalog: Catalog,
    battle_projections: Optional[Dict[int, Dict[str, float]]] = None,
) -> Dict[str, float]:
    """Quantify stay-vs-flee outcome and re-entry HP saving in ActiveBattle."""
    d = sim.dungeon
    if sim.phase != "ActiveBattle" or d is None or d.battle is None:
        return dict(_ZERO_FLEE_PREVIEW)
    mon_slot = int(d.battle.monster_slot)
    if not (0 <= mon_slot < 9):
        return dict(_ZERO_FLEE_PREVIEW)
    m = d.board.tiles[mon_slot]
    if m is None:
        return dict(_ZERO_FLEE_PREVIEW)

    can_buy_help = _can_buy_board_help(sim)
    if not d.battle.has_hero_attacked_at_least_once:
        return {
            "flee_hp_loss": 0.0,
            "flee_is_lethal": 0.0,
            "flee_is_free": 1.0,
            "flee_reenter_hp_saving": 0.0,
            "flee_resets_count": 0.0,
            "flee_can_buy_board_help": can_buy_help,
        }

    resets_count = 0
    for perk in d.hero.perks:
        if perk.id == "Chill" and not perk.chill_can_use:
            resets_count += 1
        elif perk.id == "Sneaky" and perk.sneaky_used:
            resets_count += 1
        elif perk.id == "Ghostly" and d.hero.hp.current <= 2 and "StealthBuff" not in d.hero.buffs:
            resets_count += 1
    for bt in d.belt.tiles:
        if bt is not None and bt.apply_once_per_battle and bt.used_this_battle:
            resets_count += 1

    pre_hp = int(d.hero.hp.current)
    pre_bad_buffs = {
        k: int(v.level) for k, v in d.hero.buffs.items() if k in _BAD_FLEE_DEBUFFS
    }
    pre_doom = sum(1 for bt in d.belt.tiles if bt is not None and bt.id == "Doom")

    sim_f = sim.clone()
    sim_f._flee_battle()

    post_hp = int(sim_f.dungeon.hero.hp.current) if sim_f.dungeon is not None else 0
    flee_hp_loss = max(0, pre_hp - post_hp)
    flee_is_lethal = 1.0 if (sim_f.phase == "RunOverDefeat" or post_hp <= 0) else 0.0

    gained_bad_debuff = False
    if sim_f.dungeon is not None:
        post_buffs = sim_f.dungeon.hero.buffs
        for k in _BAD_FLEE_DEBUFFS:
            if k in post_buffs:
                if k not in pre_bad_buffs or int(post_buffs[k].level) > pre_bad_buffs[k]:
                    gained_bad_debuff = True
                    break
        if not gained_bad_debuff:
            post_doom = sum(
                1 for bt in sim_f.dungeon.belt.tiles if bt is not None and bt.id == "Doom"
            )
            if post_doom > pre_doom:
                gained_bad_debuff = True

    flee_is_free = (
        1.0 if (flee_is_lethal < 0.5 and flee_hp_loss == 0 and not gained_bad_debuff) else 0.0
    )

    if battle_projections is None:
        battle_projections = calc_board_monster_projections(sim, catalog)
    stay_proj = battle_projections.get(mon_slot)
    stay_opt_hp_loss = float(stay_proj["opt_hp_loss"]) if stay_proj is not None else 0.0

    if flee_is_lethal > 0.5:
        saving = -1.0
    elif (
        sim_f.dungeon is None
        or sim_f.dungeon.board.tiles[mon_slot] is None
        or not sim_f.dungeon.board.tiles[mon_slot].is_monster
    ):
        saving = max(-1.0, min(1.0, (stay_opt_hp_loss - float(flee_hp_loss)) / 20.0))
    else:
        reenter_proj = calc_board_monster_projections(sim_f, catalog).get(mon_slot)
        reenter_opt_hp_loss = (
            float(reenter_proj["opt_hp_loss"]) if reenter_proj is not None else stay_opt_hp_loss
        )
        saving = max(
            -1.0,
            min(1.0, (stay_opt_hp_loss - (float(flee_hp_loss) + reenter_opt_hp_loss)) / 20.0),
        )

    return {
        "flee_hp_loss": float(flee_hp_loss),
        "flee_is_lethal": flee_is_lethal,
        "flee_is_free": flee_is_free,
        "flee_reenter_hp_saving": float(saving),
        "flee_resets_count": float(resets_count),
        "flee_can_buy_board_help": can_buy_help,
    }
