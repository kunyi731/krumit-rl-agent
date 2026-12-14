"""Smoke tests for rl.vocab, rl.env, and rl.model."""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Dict

import numpy as np
import torch

from rl import KrumitEntityNet, KrumitRLEnv, NUM_ACTIONS, Vocab, encode_state_dict


EXPECTED_SHAPES = {
    "global_feats": ((96,), np.float32),
    "dungeon_id": ((), np.int64),
    "journey_ids": ((9,), np.int64),
    "board_ids": ((9,), np.int64),
    "board_feats": ((9, 58), np.float32),
    "belt_ids": ((4,), np.int64),
    "belt_feats": ((4, 24), np.float32),
    "next_tile_id": ((), np.int64),
    "next_tile_feats": ((18,), np.float32),
    "offer_ids": ((6,), np.int64),
    "offer_is_perk": ((6,), np.int64),
    "offer_feats": ((6, 20), np.float32),
    "perk_ids": ((16,), np.int64),
    "deck_slot_ids": ((31,), np.int64),
    "deck_slot_feats": ((31, 14), np.float32),
    "action_mask": ((NUM_ACTIONS,), np.bool_),
}


def check_obs_contract(obs: Dict[str, np.ndarray], tile_vocab_size: int) -> None:
    for k, (shape, dtype) in EXPECTED_SHAPES.items():
        assert k in obs, f"Missing key {k}"
        assert obs[k].shape == shape, f"{k} shape {obs[k].shape} != {shape}"
        assert obs[k].dtype == dtype, f"{k} dtype {obs[k].dtype} != {dtype}"
    for k in ("dungeon_deck_counts", "hero_deck_counts"):
        assert obs[k].shape == (tile_vocab_size,), f"{k} shape {obs[k].shape}"
        assert obs[k].dtype == np.float32, f"{k} dtype {obs[k].dtype}"
    for k, arr in obs.items():
        if np.issubdtype(arr.dtype, np.floating):
            assert np.isfinite(arr).all(), f"Non-finite float values in {k}"


def test_env_episodes(num_episodes: int = 20) -> None:
    vocab = Vocab()
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    rng = np.random.default_rng(12345)

    total_steps = 0
    snapshots = []
    entered_new_dungeon_count = 0
    dungeons_cleared_total = 0
    monsters_killed_total = 0

    for ep in range(num_episodes):
        obs = env.reset(seed=1000 + ep)
        check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
        assert obs["action_mask"].any(), f"Empty action_mask after reset in ep {ep}"

        # Also test standalone encode_state_dict on raw sim.get_state()
        raw_obs = encode_state_dict(env.sim.get_state(), env.catalog, vocab)
        check_obs_contract(raw_obs, vocab.TILE_VOCAB_SIZE)

        done = False
        ep_steps = 0
        while not done:
            legal = np.flatnonzero(obs["action_mask"])
            assert len(legal) > 0, f"Empty action_mask at non-terminal step {ep_steps}"
            action = int(rng.choice(legal))

            if ep < 5 and ep_steps == 3:
                snapshots.append(env.clone_sim())

            obs, reward, terminated, truncated, info = env.step(action)
            ep_steps += 1
            total_steps += 1
            done = terminated or truncated
            check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
            if not done:
                assert obs["action_mask"].any(), (
                    f"Empty action_mask at non-terminal step {ep_steps} phase={info['phase']}"
                )
            if info["entered_new_dungeon"]:
                entered_new_dungeon_count += 1

        dungeons_cleared_total += info["dungeons_completed"]
        monsters_killed_total += info["monsters_killed"]

    # Test snapshot restarts
    assert len(snapshots) > 0
    for snap in snapshots:
        snap_obs = env.reset(snapshot=snap)
        check_obs_contract(snap_obs, vocab.TILE_VOCAB_SIZE)
        assert snap_obs["action_mask"].any()
        for _ in range(10):
            legal = np.flatnonzero(snap_obs["action_mask"])
            if len(legal) == 0:
                break
            snap_obs, _, term, trunc, _ = env.step(int(rng.choice(legal)))
            check_obs_contract(snap_obs, vocab.TILE_VOCAB_SIZE)
            if term or trunc:
                break

    print(
        f"[ENV PASS] {num_episodes} episodes ({total_steps} steps, "
        f"{monsters_killed_total} monsters killed, {dungeons_cleared_total} dungeons cleared, "
        f"{entered_new_dungeon_count} new dungeon entries), {len(snapshots)} snapshot restarts OK"
    )


def test_decode_and_phases() -> None:
    vocab = Vocab()
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    # Verify all 96 actions decode cleanly
    for a in range(NUM_ACTIONS):
        d = env.decode_action(a)
        assert "type" in d
    assert env.decode_action(46, phase="CardDraft") == {"type": "pick_draft", "index": 0}
    assert env.decode_action(46, phase="MintBoxReward") == {"type": "pick_treasure", "index": 0}
    assert env.decode_action(49, phase="CardDraft") == {"type": "skip_draft"}
    assert env.decode_action(49, phase="MintBoxReward") == {"type": "skip_treasure"}
    assert env.decode_action(62, phase="BetweenDungeonHub") == {"type": "open_shop"}
    assert env.decode_action(62, phase="Shop") == {"type": "close_shop"}
    assert env.decode_action(63, phase="BetweenDungeonHub") == {"type": "open_deck"}
    assert env.decode_action(63, phase="DeckView") == {"type": "close_deck"}

    # Test scenario with empty dungeon -> completion -> rewards -> shop -> deck -> next dungeon
    env.reset(seed=77)
    env.sim.dungeon.dungeon_deck.clear()
    for i, t in enumerate(env.sim.dungeon.board.tiles):
        if t is not None and t.is_monster:
            env.sim.dungeon.board.tiles[i] = None
    env.sim._check_dungeon_complete()
    env._auto_advance()
    obs = env.encode_obs()
    check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
    assert env.sim.phase == "MintBoxReward"

    # Pick treasure -> auto-advances to PerkSelection
    obs, r, term, trunc, info = env.step(46)
    check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
    assert env.sim.phase == "PerkSelection"

    # Pick perk -> BetweenDungeonHub (unified hub: offers + deck trash in 1 step, 62/63 masked)
    obs, r, term, trunc, info = env.step(50)
    check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
    assert env.sim.phase == "BetweenDungeonHub"
    assert not obs["action_mask"][62] and not obs["action_mask"][63], "UI open_shop/open_deck should be masked in unified hub!"
    assert obs["offer_ids"].sum() > 0, "Unified hub should expose Shop offers!"
    assert obs["action_mask"][65], "Unified hub should expose deck_trash directly!"

    # Single-step shop_buy (if affordable) & single-step deck_trash directly from BetweenDungeonHub
    if obs["action_mask"][55]:
        obs, *_ = env.step(55)
        assert env.sim.phase == "BetweenDungeonHub"
    obs, *_ = env.step(65)
    assert env.sim.phase == "BetweenDungeonHub"

    # Continue journey -> auto-advances JourneyMap -> enters dungeon 1
    obs, r, term, trunc, info = env.step(64)
    check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
    assert env.sim.phase == "ActiveDungeonBoard"
    assert info["dungeon_idx"] == 1
    assert info["entered_new_dungeon"] is True
    print("[PHASES PASS] All reward/shop/deck/new-dungeon transitions & 96 action decodes OK")


def _mps_linear_supported() -> bool:
    if not torch.backends.mps.is_available():
        return False
    code = (
        "import torch, torch.nn as nn; "
        "l = nn.Linear(8, 4).to('mps'); "
        "y = l(torch.randn(2, 8, device='mps')); "
        "torch.mps.synchronize()"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True)
    return res.returncode == 0


def test_model_device(device_str: str, batch_size: int = 32) -> None:
    vocab = Vocab()
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    rng = np.random.default_rng(999)

    obs_list = []
    for i in range(batch_size):
        obs = env.reset(seed=500 + i)
        for _ in range(i % 15):
            legal = np.flatnonzero(obs["action_mask"])
            if len(legal) == 0:
                break
            obs, _, term, trunc, _ = env.step(int(rng.choice(legal)))
            if term or trunc:
                obs = env.reset(seed=500 + i + 100)
        obs_list.append(obs)

    device = torch.device(device_str)
    batch_obs = {
        k: torch.as_tensor(np.stack([o[k] for o in obs_list], axis=0), device=device)
        for k in obs_list[0].keys()
    }

    net = KrumitEntityNet(
        tile_vocab_size=vocab.TILE_VOCAB_SIZE,
        perk_vocab_size=vocab.PERK_VOCAB_SIZE,
        dungeon_vocab_size=vocab.DUNGEON_VOCAB_SIZE,
    ).to(device)

    param_count = sum(p.numel() for p in net.parameters())

    logits, values = net(batch_obs)
    assert logits.shape == (batch_size, NUM_ACTIONS)
    assert values.shape == (batch_size,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()

    if device_str == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        net.zero_grad(set_to_none=True)
        action, log_prob, entropy, value = net.get_action_and_value(batch_obs)
        loss = -log_prob.mean() - 0.01 * entropy.mean() + 0.5 * (value ** 2).mean()
        loss.backward()
        if device_str == "mps":
            torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters

    assert action.shape == (batch_size,)
    assert log_prob.shape == (batch_size,)
    assert entropy.shape == (batch_size,)
    assert value.shape == (batch_size,)
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(entropy).all()
    assert torch.isfinite(value).all()

    chosen_valid = batch_obs["action_mask"].gather(1, action.unsqueeze(1)).squeeze(1)
    assert chosen_valid.all(), "Sampled invalid masked action!"

    grad_norms = []
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {name} on {device_str}"
            grad_norms.append(p.grad.norm().item())

    single_obs = {k: v[0] for k, v in batch_obs.items()}
    s_logits, s_val = net(single_obs)
    assert s_logits.shape == (NUM_ACTIONS,) and s_val.shape == ()

    print(
        f"[MODEL PASS {device_str.upper()}] params={param_count:,}, "
        f"batch={batch_size}, fwd+bwd={elapsed_ms:.2f} ms/iter, "
        f"max_grad_norm={max(grad_norms):.4f}"
    )


def test_observability_and_fdr_gaps() -> None:
    from rl.vec_env import FailureDrivenRestartPool

    vocab = Vocab()
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    env.reset(seed=77)
    env.sim.dungeon.dungeon_deck.clear()
    for i, t in enumerate(env.sim.dungeon.board.tiles):
        if t is not None and t.is_monster:
            env.sim.dungeon.board.tiles[i] = None
    env.sim._check_dungeon_complete()
    env._auto_advance()
    assert env.sim.phase == "MintBoxReward"
    mintbox_snap = env.clone_sim()
    obs = env.encode_obs()

    # Gap 2: between-dungeon monster preview & remaining journey map
    cur_idx = int(env.sim.meta.current_dungeon_index)
    assert cur_idx == 1
    assert obs["dungeon_deck_counts"].sum() > 0.0, "Missing next-dungeon monster preview!"
    assert obs["journey_ids"][cur_idx] != 0, "Upcoming dungeon missing in journey_ids!"
    assert np.all(obs["journey_ids"][:cur_idx] == 0), "Completed dungeons should be 0 in journey_ids!"

    # Gap 3: MintBox / Unified Hub Shop offer card stats in offer_feats[:, 12:20]
    assert np.abs(obs["offer_feats"][:, 12:20]).sum() > 0.0, "Missing MintBox offer card stats!"
    env.step(46)  # pick_treasure -> PerkSelection
    env.step(50)  # pick_perk -> BetweenDungeonHub (unified hub)
    hub_obs = env.encode_obs()
    assert np.abs(hub_obs["offer_feats"][:, 12:20]).sum() > 0.0, "Missing Unified Hub Shop offer card stats!"
    assert hub_obs["global_feats"][75] == 1.0, "Missing meta-phase indicator g[75]!"

    # Gap 1: DeckView permutation equivariance for deck_trash(0..1) directly in unified BetweenDungeonHub
    import copy

    assert env.sim.phase == "BetweenDungeonHub"
    raw_state = env.sim.get_state()
    deck = raw_state["meta"]["heroDeck"]
    assert len(deck) >= 2
    alt_idx = next((idx for idx in range(1, len(deck)) if deck[idx]["id"] != deck[0]["id"]), 1)
    deck[1], deck[alt_idx] = deck[alt_idx], deck[1]
    deck[1]["index"] = 1
    deck[alt_idx]["index"] = alt_idx
    state_swapped = copy.deepcopy(raw_state)
    d_sw = state_swapped["meta"]["heroDeck"]
    d_sw[0], d_sw[1] = d_sw[1], d_sw[0]
    d_sw[0]["index"], d_sw[1]["index"] = 0, 1

    obs_a = encode_state_dict(raw_state, env.catalog, vocab, unified_hub=True)
    obs_b = encode_state_dict(state_swapped, env.catalog, vocab, unified_hub=True)

    net = KrumitEntityNet(
        tile_vocab_size=vocab.TILE_VOCAB_SIZE,
        perk_vocab_size=vocab.PERK_VOCAB_SIZE,
        dungeon_vocab_size=vocab.DUNGEON_VOCAB_SIZE,
    ).eval()
    with torch.no_grad():
        la, _ = net({k: torch.as_tensor(v) for k, v in obs_a.items()})
        lb, _ = net({k: torch.as_tensor(v) for k, v in obs_b.items()})
    assert abs(float(la[65]) - float(lb[66])) < 1e-5, f"Slot 0->1 mismatch: {la[65]} vs {lb[66]}"
    assert abs(float(la[66]) - float(lb[65])) < 1e-5, f"Slot 1->0 mismatch: {la[66]} vs {lb[65]}"

    # FDR balanced sampling & post-clear snapshot restart into combat
    pool = FailureDrivenRestartPool()
    snap_d1 = mintbox_snap.clone()
    snap_d2 = mintbox_snap.clone()
    snap_d2.meta.current_dungeon_index = 2
    pool.add_snapshot(1, snap_d1)
    pool.add_snapshot(2, snap_d2)
    pool.failure_counts[1] = 1000.0
    pool.failure_counts[2] = 0.0
    np_rng = np.random.default_rng(42)
    d2_samples = sum(
        1 for _ in range(200) if pool.sample_snapshot(np_rng).meta.current_dungeon_index == 2
    )
    assert d2_samples >= 30, f"D2 FDR samples too low ({d2_samples}/200) under D1-heavy failures"

    # Percentile frontier cap: small D5 failures must not unlock D6 when D1/D2 dominate
    snap_d6 = mintbox_snap.clone()
    snap_d6.meta.current_dungeon_index = 6
    pool.add_snapshot(6, snap_d6)
    pool.failure_counts[1] = 400.0
    pool.failure_counts[2] = 700.0
    pool.failure_counts[5] = 4.0
    d6_samples = sum(
        1 for _ in range(100) if pool.sample_snapshot(np_rng).meta.current_dungeon_index == 6
    )
    assert d6_samples == 0, f"D6 should stay gated when 85th pct failure <= D2, got {d6_samples}/100"

    snap_obs = env.reset(seed=99, snapshot=mintbox_snap)
    assert env.sim.phase == "MintBoxReward"
    # Step MintBox -> Perk -> Hub -> D1 combat
    env.step(46)
    env.step(50)
    snap_obs, _, _, _, info = env.step(64)
    assert env.sim.phase == "ActiveDungeonBoard"
    assert info["dungeon_idx"] == 1 and info["entered_new_dungeon"] is True

    # v5 checks: Salamander runtime signal + battle regen prediction + progressive tier reward + partial transfer
    from pathlib import Path
    from sim.models import PerkInstance
    from rl.train_ppo import load_weights_partial

    env_sal = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    env_sal.reset(seed=77)
    d_s = env_sal.sim.dungeon
    d_s.hero.perks.append(PerkInstance("Salamander", "Salamander", ""))
    d_s.hero.hp.set(1)
    mon_slot = next(i for i, t in enumerate(d_s.board.tiles) if t is not None and t.is_monster)
    d_s.board.tiles[mon_slot].hp.set(99)
    obs_board_sal = env_sal.encode_obs()
    assert obs_board_sal["global_feats"][72] == 1.0, "salamander_available should be 1.0 when armed!"
    env_sal.step(mon_slot)  # select monster -> ActiveBattle
    obs_bat_sal = env_sal.encode_obs()
    assert obs_bat_sal["global_feats"][74] == 1.0, "predicted_hero_gains_regen should be 1.0 on lethal Salamander hit!"
    d_s.hero.perks[-1].salamander_used = True
    assert env_sal.encode_obs()["global_feats"][72] == 0.0, "salamander_available should be 0.0 once used!"

    # Progressive tier reward scaling: D0 clear (prev_dc=0) = 1.0, D1 clear (prev_dc=1) = 1.5
    r_list = []
    for prev_dc_val in (0, 1):
        env_rw = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab, gem_clear_reward_coef=0.0, kill_reward=0.0)
        env_rw.reset(seed=77)
        env_rw.sim.meta.dungeons_completed = prev_dc_val
        env_rw.sim.meta.current_dungeon_index = prev_dc_val
        d_r = env_rw.sim.dungeon
        d_r.dungeon_deck.clear()
        for idx_t in range(9):
            if d_r.board.tiles[idx_t] is not None and d_r.board.tiles[idx_t].is_monster:
                d_r.board.tiles[idx_t] = None
        last_mon = env_rw.sim._make_tile("Skeleton")
        last_mon.hp.set(1)
        d_r.board.tiles[0] = last_mon
        env_rw.step(0)
        _, rw, _, _, _ = env_rw.step(43)
        r_list.append(rw)
    assert abs((r_list[1] - r_list[0]) - 0.5) < 1e-4, f"Expected +0.5/tier scaling, got {r_list}"

    # v6 board consequence features & isBoss on monster slot
    d_s.board.tiles[mon_slot].is_boss = True
    obs_boss = env_sal.encode_obs()
    assert obs_boss["board_feats"][mon_slot, 28] == 1.0, "isBoss missing on board monster!"
    assert obs_boss["board_feats"][mon_slot, 32] > 0.0, "hits_to_kill missing on board monster!"
    assert obs_boss["board_feats"][mon_slot, 36] > 0.0, "base_kill_gold missing on board monster!"

    # HL-Gauss forward_with_vlogits + target distribution check
    from rl.model import hl_gauss_targets

    logits_h, vals_h, vlogits_h = net.forward_with_vlogits({k: torch.as_tensor(v) for k, v in obs_boss.items()})
    assert logits_h.shape == (NUM_ACTIONS,) and vals_h.shape == () and vlogits_h.shape == (net.num_value_bins,)
    t_probs = hl_gauss_targets(torch.tensor([1.5, 4.0]), net.v_min, net.v_max, net.num_value_bins)
    assert t_probs.shape == (2, net.num_value_bins)
    assert torch.allclose(t_probs.sum(dim=-1), torch.ones(2), atol=1e-4)

    v4b_ckpt = Path("checkpoints/bruno_l5_p9_v4b/best.pt")
    if v4b_ckpt.exists():
        ck = torch.load(v4b_ckpt, map_location="cpu", weights_only=False)
        net_v7a = KrumitEntityNet(vocab.TILE_VOCAB_SIZE, vocab.PERK_VOCAB_SIZE, vocab.DUNGEON_VOCAB_SIZE).eval()
        exact, sliced = load_weights_partial(net_v7a, ck["model_state_dict"])
        assert exact >= 78 and sliced == 3, f"Unexpected v4b->v7 partial load counts: exact={exact}, sliced={sliced}"
        with torch.no_grad():
            lv7, vv7 = net_v7a({k: torch.as_tensor(v) for k, v in obs_bat_sal.items()})
        assert torch.isfinite(lv7).all() and torch.isfinite(vv7).all()

    v5c_ckpt = Path("checkpoints/bruno_l5_p9_v5c/best.pt")
    if v5c_ckpt.exists():
        ck5 = torch.load(v5c_ckpt, map_location="cpu", weights_only=False)
        net_v9b = KrumitEntityNet(vocab.TILE_VOCAB_SIZE, vocab.PERK_VOCAB_SIZE, vocab.DUNGEON_VOCAB_SIZE).eval()
        exact5, sliced5 = load_weights_partial(net_v9b, ck5["model_state_dict"])
        assert exact5 >= 88 and sliced5 == 3, f"Unexpected v5c->v9 partial load counts: exact={exact5}, sliced={sliced5}"

    # v7 + v9 P0/P1 checks: curse_is_lethal_now, WindRunner Flying, Harpy/Megaton bottom & gravity drop,
    # Viking cant_equip_armor, Cococat same-row hazard, next_tile + determinize, remaining deck,
    # makes_parry_now / breaks_parry_now / wastes_durability_now / in_min_parry_subset, loop mask, v7->v9 transfer
    from rl.ismcts import clone_env as ismcts_clone_env, determinize as ismcts_determinize, load_model as ismcts_load_model
    import random

    env_v9 = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    env_v9.reset(seed=77)
    d9 = env_v9.sim.dungeon
    d9.hero.hp.set(2)
    d9.board.tiles[0] = env_v9.sim._make_tile("CurseOfGreed")
    d9.board.tiles[1] = env_v9.sim._make_tile("WindRunner")
    d9.board.tiles[3] = env_v9.sim._make_tile("Megaton")
    d9.board.tiles[6] = env_v9.sim._make_tile("ChainMail")
    d9.board.tiles[7] = env_v9.sim._make_tile("Harpy")
    d9.board.tiles[2] = env_v9.sim._make_tile("Viking")
    d9.board.tiles[4] = env_v9.sim._make_tile("Cococat")
    d9.board.tiles[5] = env_v9.sim._make_tile("BucketHelm")
    d9.dungeon_deck[:] = [
        env_v9.sim._make_tile("PlateArmor"),
        env_v9.sim._make_tile("Cardoso"),
        env_v9.sim._make_tile("CurseOfGreed"),
    ]
    d9.belt.tiles = [env_v9.sim._make_tile("PlateHelm"), None, None, None]
    d9.belt.select_slot(0, True)
    obs_v9 = env_v9.encode_obs()
    assert obs_v9["board_feats"][0, 38] == 1.0, "curse_is_lethal_now missing at <=2 HP!"
    assert obs_v9["board_feats"][1, 40] == 1.0, "WindRunner is_flying missing!"
    assert obs_v9["board_feats"][7, 43] > 0.9, "Harpy bottom_row_hazard missing on row 2!"
    assert obs_v9["board_feats"][3, 38] == 1.0, "Megaton acquire lethal missing at HP=2!"
    assert obs_v9["board_feats"][6, 47] == 1.0 and obs_v9["board_feats"][6, 48] == 1.0, "Gravity drop Megaton lethal missing!"
    assert obs_v9["board_feats"][2, 46] == 1.0, "Viking cant_equip_armor missing!"
    assert obs_v9["board_feats"][2, 33] > 0.0, "Viking bf[33] should ignore hero_block!"
    assert obs_v9["board_feats"][5, 38] == 1.0 and obs_v9["board_feats"][5, 51] == 1.0, "Cococat same-row hazard missing!"
    assert obs_v9["next_tile_id"] == vocab.encode_tile("PlateArmor"), "next_tile_id mismatch!"
    assert obs_v9["next_tile_feats"][12] > 0.0, "next_tile_feats block missing!"
    assert obs_v9["global_feats"][76] > 0.0 and obs_v9["global_feats"][78] > 0.0 and obs_v9["global_feats"][84] == 1.0, (
        f"Missing remaining-deck/Cardoso globals: {obs_v9['global_feats'][76:]}"
    )

    # IS-MCTS determinize must preserve dungeon_deck[0]
    c_env = ismcts_clone_env(env_v9)
    ismcts_determinize(c_env, random.Random(123))
    assert c_env.sim.dungeon.dungeon_deck[0].id == "PlateArmor", "determinize shuffled visible next tile!"

    # Loop-mask test: cancelling WindRunner battle must block re-selecting slot 1 while other board tiles exist,
    # and toggling belt clears _cancelled_battle_slots
    env_v9.sim.phase = "ActiveDungeonBoard"
    env_v9.sim.dungeon.battle = None
    env_v9.sim.dungeon.board.selected_slot = None
    env_v9.step(1)  # select WindRunner -> ActiveBattle
    assert env_v9.sim.phase == "ActiveBattle"
    obs_after_cancel, _, _, _, _ = env_v9.step(44)  # cancel_battle
    assert env_v9.sim.phase == "ActiveDungeonBoard"
    assert not obs_after_cancel["action_mask"][1], "Cancelled battle monster should be masked out on same board!"
    obs_after_toggle, _, _, _, _ = env_v9.step(17)  # toggle belt 0 -> clears _cancelled_battle_slots
    assert obs_after_toggle["action_mask"][1], "Toggling belt should re-allow selecting cancelled monster!"

    # Battle micro previews: makes_parry_now (lf[20]), breaks_parry_now (lf[21]),
    # wastes_durability_now (lf[22]), in_min_parry_subset (lf[23])
    env_parry = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    env_parry.reset(seed=77)
    dp = env_parry.sim.dungeon
    for i in range(9):
        dp.board.tiles[i] = None
    bear = env_parry.sim._make_tile("Bear")  # attack[1] = Clobber (5 dmg)
    bear.attack_index = 1
    from sim.effects import sync_monster_current_attack
    sync_monster_current_attack(env_parry.sim, bear)
    bear.hp.set(50)
    dp.board.tiles[4] = bear
    dp.belt.tiles = [
        env_parry.sim._make_tile("ChainMail"),  # 2 blk
        env_parry.sim._make_tile("ChainMail"),  # 2 blk
        env_parry.sim._make_tile("BucketHelm"), # 1 blk
        None,
    ]
    dp.belt.selected_slots.clear()
    dp.hero.hp.set(10)
    env_parry.step(4)  # enter ActiveBattle vs Bear
    obs_p0 = env_parry.encode_obs()
    # Bear Clobber deals 5 damage -> requires ALL 3 armors (2 + 2 + 1 = 5)
    assert obs_p0["global_feats"][36] == 0.0
    assert (
        obs_p0["belt_feats"][0, 23] == 1.0
        and obs_p0["belt_feats"][1, 23] == 1.0
        and obs_p0["belt_feats"][2, 23] == 1.0
    ), f"Expected 3-armor min parry subset [1,1,1,0]: {obs_p0['belt_feats'][:, 16:]}"
    env_parry.step(17)  # toggle slot 0 (ChainMail, 2 blk) ON
    env_parry.step(18)  # toggle slot 1 (ChainMail, +2 = 4 blk) ON
    obs_p2 = env_parry.encode_obs()
    assert obs_p2["belt_feats"][2, 20] == 1.0, f"Expected BucketHelm makes_parry_now: {obs_p2['belt_feats'][:, 16:]}"
    env_parry.step(19)  # toggle slot 2 (BucketHelm, +1 = 5 blk) ON -> Parry!
    obs_p3 = env_parry.encode_obs()
    assert obs_p3["global_feats"][36] == 1.0, "Expected will_parry == 1.0 with 5 block!"
    assert obs_p3["belt_feats"][2, 21] == 1.0, f"Expected BucketHelm breaks_parry_now: {obs_p3['belt_feats'][2, 16:]}"
    # Stun bear and check wastes_durability_now on active armor slots
    from sim.effects import apply_buff_to_unit, create_buff
    apply_buff_to_unit(env_parry.sim, bear, create_buff("Stunned", 1))
    obs_stun = env_parry.encode_obs()
    assert obs_stun["belt_feats"][0, 22] == 1.0, f"Expected wastes_durability_now on Stunned turn: {obs_stun['belt_feats'][0, 16:]}"

    v6_ckpt = Path("checkpoints/bruno_l5_p9_v6/best.pt")
    if v6_ckpt.exists():
        ck6 = torch.load(v6_ckpt, map_location="cpu", weights_only=False)
        net_v9_from_v6 = KrumitEntityNet(vocab.TILE_VOCAB_SIZE, vocab.PERK_VOCAB_SIZE, vocab.DUNGEON_VOCAB_SIZE).eval()
        exact6, sliced6 = load_weights_partial(net_v9_from_v6, ck6["model_state_dict"])
        assert exact6 >= 94 and sliced6 == 3, f"Unexpected v6->v9 partial load counts: exact={exact6}, sliced={sliced6}"

    v7_ckpt = Path("checkpoints/bruno_l5_p9_v7/best.pt")
    if v7_ckpt.exists():
        ck7 = torch.load(v7_ckpt, map_location="cpu", weights_only=False)
        net_v9_from_v7 = KrumitEntityNet(vocab.TILE_VOCAB_SIZE, vocab.PERK_VOCAB_SIZE, vocab.DUNGEON_VOCAB_SIZE).eval()
        exact7, sliced7 = load_weights_partial(net_v9_from_v7, ck7["model_state_dict"])
        assert exact7 >= 98 and sliced7 == 3, f"Unexpected v7->v9 partial load counts: exact={exact7}, sliced={sliced7}"
        # Backward compatibility: old v7 model loaded via load_model must forward cleanly on new env obs
        legacy_m, _ = ismcts_load_model(str(v7_ckpt), device="cpu")
        lg_logits, lg_val = legacy_m({k: torch.as_tensor(v) for k, v in obs_v9.items()})
        assert lg_logits.shape == (legacy_m.num_actions,) and torch.isfinite(lg_val).all()

    print(f"[GAPS PASS] DeckView equivariance, next-dungeon preview, next-tile/hazards/Parry-subset/loop-mask, v7->v9 transfer & FDR OK (D2={d2_samples}/200)")


def test_battle_calc_projections() -> None:
    from rl.battle_calc import calc_battle_hp_cost, get_monster_cycle

    vocab = Vocab()
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab)
    env.reset(seed=91)
    d = env.sim.dungeon
    assert d is not None

    # Clear board and place SkeletonKing (0), Dragon (1), AutomatonV2 (2), Viking (3)
    for i in range(9):
        d.board.tiles[i] = None
    for j in range(4):
        d.belt.tiles[j] = None
        d.belt.select_slot(j, False)

    d.hero.hp.max = 40
    d.hero.hp.current = 10
    d.hero.attack.current = 2

    sk = env.sim._make_tile("SkeletonKing")
    sk.attack_index = 0
    from sim.effects import sync_monster_current_attack
    sync_monster_current_attack(env.sim, sk)
    d.board.tiles[0] = sk

    dr = env.sim._make_tile("Dragon")
    dr.attack_index = 2  # Dragonbreath (5 dmg, Piercing)
    sync_monster_current_attack(env.sim, dr)
    d.board.tiles[1] = dr

    av2 = env.sim._make_tile("AutomatonV2")
    av2.attack_index = 4  # Self Destruct (8 dmg, -99 selfDamage)
    sync_monster_current_attack(env.sim, av2)
    d.board.tiles[2] = av2

    vk = env.sim._make_tile("Viking")
    vk.attack_index = 0  # Thrust (3 dmg, Quick)
    sync_monster_current_attack(env.sim, vk)
    d.board.tiles[3] = vk

    # Equip a block=5, dur=2 armor on belt
    sh = env.sim._make_tile("WoodenShield")
    sh.base_block = 5
    sh.durability.max = 2
    sh.durability.current = 2
    d.belt.tiles[0] = sh

    obs = env.encode_obs()
    check_obs_contract(obs, vocab.TILE_VOCAB_SIZE)
    bf = obs["board_feats"]

    # 1) SkeletonKing at idx=0: Slumber=0 now, Hack=4 next; armor saves HP vs bare
    assert bf[0, 55] == 0.0, f"SkeletonKing turn 0 Slumber should be 0 dmg, got {bf[0, 55]}"
    assert abs(bf[0, 57] - (4.0 / 15.0)) < 1e-5, f"SkeletonKing after_next should be Hack=4, got {bf[0, 57]}"
    assert bf[0, 52] < bf[0, 34], f"SkeletonKing armor should reduce opt_hp_loss ({bf[0,52]}) vs bare ({bf[0,34]})"
    assert bf[0, 53] > 0.0, "SkeletonKing opt_dur_used should be > 0 when shielding Hack/Slash"

    # 2) Dragon at idx=2 (Dragonbreath): 5 dmg piercing + special
    assert abs(bf[1, 55] - (5.0 / 15.0)) < 1e-5, f"Dragonbreath next_atk_dmg expected 5/15, got {bf[1, 55]}"
    assert bf[1, 56] == 1.0, "Dragonbreath Piercing should set next_atk_is_special=1.0"
    # Direct Dragon threshold 60 cancellation check: 62 HP - 4 hero dmg = 58 <= 60 -> 0 dmg on turn 0
    dr_cyc = get_monster_cycle("Dragon", env.catalog)
    net_dr, peak_dr, _, turns_dr, killed_dr = calc_battle_hp_cost(
        mon_hp=62,
        mon_max_hp=70,
        mon_armor=0,
        mon_block=0,
        atk_idx=0,
        cycle=dr_cyc,
        hero_atk=4,
        mon_is_dragon=True,
        max_turns=1,
    )
    assert net_dr == 0 and peak_dr == 0, f"Dragon crossing 60 threshold should deal 0 dmg, got net={net_dr}"

    # 3) AutomatonV2 at idx=4 (Self Destruct): deals 8 dmg and dies to -99 selfDamage -> with block=5 costs 3 HP (safe at hp=10 and hp=8, unsafe at hp=3)
    assert abs(bf[2, 55] - (8.0 / 15.0)) < 1e-5, f"AutomatonV2 SelfDestruct dmg expected 8/15, got {bf[2, 55]}"
    assert bf[2, 54] == 1.0, f"AutomatonV2 should self-destruct safely at hero_hp=10, got bf[2,54]={bf[2, 54]}"
    assert abs(bf[2, 52] - (3.0 / 20.0)) < 1e-5, f"AutomatonV2 opt_hp_loss with block=5 should be 3/20, got {bf[2, 52]}"
    d.hero.hp.current = 3
    obs3 = env.encode_obs()
    assert obs3["board_feats"][2, 54] == 0.0, "AutomatonV2 3 net dmg should NOT be safe kill at hero_hp=3!"
    d.hero.hp.current = 40

    # 4) Viking: CantEquipArmor -> opt_hp_loss == bare_hp_loss, opt_dur_used == 0
    assert bf[3, 56] == 1.0, "Viking Thrust (Quick) should mark next_atk_is_special=1.0"
    assert abs(bf[3, 52] - bf[3, 34]) < 1e-5, f"Viking should ignore armor: opt={bf[3,52]} vs bare={bf[3,34]}"
    assert bf[3, 53] == 0.0, f"Viking opt_dur_used must be 0, got {bf[3, 53]}"

    # 5) Exact simulator parity on a multi-turn bare fight (SkeletonKing)
    d.belt.tiles[0] = None
    d.hero.perks.clear()
    d.hero.buffs.clear()
    d.hero.hp.current = 40
    d.hero.attack.current = 3
    sk.hp.max = 20
    sk.hp.current = 12
    sk.armor = 0
    sk.block = 0
    sk.attack_index = 1  # Hack (4) -> Slash (5) -> Hack (4) -> Slash (5)
    sync_monster_current_attack(env.sim, sk)
    sk_cyc = get_monster_cycle("SkeletonKing", env.catalog)
    pred_net, pred_peak, pred_dur, pred_turns, pred_killed = calc_battle_hp_cost(
        mon_hp=sk.hp.current,
        mon_max_hp=sk.hp.max,
        mon_armor=sk.armor,
        mon_block=sk.block,
        atk_idx=sk.attack_index,
        cycle=sk_cyc,
        hero_atk=d.hero.attack.current,
        hero_base_atk_stat=d.hero.attack.current,
    )
    d.board.tiles[1] = None
    d.board.tiles[2] = None
    d.board.tiles[3] = None
    env.sim.step({"type": "select_board", "slot": 0})
    assert env.sim.phase == "ActiveBattle", f"Expected ActiveBattle, got {env.sim.phase}"
    hp_start = d.hero.hp.current
    sim_turns = 0
    while env.sim.phase == "ActiveBattle":
        sim_turns += 1
        env.sim.step({"type": "attack"})
    actual_loss = hp_start - d.hero.hp.current
    assert pred_killed and pred_dur == 0
    assert pred_turns == sim_turns and pred_net == actual_loss and pred_peak == actual_loss, (
        f"Battle calc mismatch vs sim: pred=(net={pred_net}, turns={pred_turns}) "
        f"vs sim=(net={actual_loss}, turns={sim_turns})"
    )
    print(f"[PASS] battle_calc projections & simulator parity (turns={sim_turns}, hp_loss={actual_loss})")


def test_v9_stage2_upgrades() -> None:
    from pathlib import Path
    from rl.ismcts import ISMCTSPlayer, load_model as ismcts_load_model
    from rl.vec_env import FailureDrivenRestartPool
    from sim.effects import apply_buff_to_unit, create_buff, sync_monster_current_attack
    from sim.models import PerkInstance

    vocab = Vocab()

    # 1) unified_board=True action compression & get_action_mask() exact parity over 200+ random steps
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab, unified_board=True)
    rng = np.random.default_rng(2026)
    steps_checked = 0
    for ep in range(6):
        obs = env.reset(seed=800 + ep)
        for _ in range(45):
            assert env.sim.phase not in ("BoardTileAcquireOrDiscard", "BoardBeltConfirm"), (
                f"Unexpected intermediate UI phase in unified_board: {env.sim.phase}"
            )
            fast_mask = env.get_action_mask()
            assert np.array_equal(fast_mask, obs["action_mask"]), (
                f"get_action_mask() mismatch at phase={env.sim.phase}: "
                f"fast={np.flatnonzero(fast_mask).tolist()} obs={np.flatnonzero(obs['action_mask']).tolist()}"
            )
            steps_checked += 1
            legal = np.flatnonzero(obs["action_mask"])
            obs, _, term, trunc, _ = env.step(int(rng.choice(legal)))
            if term or trunc:
                break

    # Verify 1 HP Curse un-acquirable + regular belt armor/weapon masked on ActiveDungeonBoard + 1-click discard/use_belt
    env.reset(seed=77)
    d = env.sim.dungeon
    assert d is not None
    d.board.tiles = [None] * 9
    d.board.tiles[0] = env.sim._make_tile("CurseOfGreed")
    d.board.tiles[1] = env.sim._make_tile("ChainMail")
    d.board.tiles[2] = env.sim._make_tile("Skeleton")
    d.belt.tiles = [
        env.sim._make_tile("GreatAxe"),
        env.sim._make_tile("HealthPotion"),
        None,
        None,
    ]
    d.belt.select_slot(0, True)  # GreatAxe selected from previous fight
    d.hero.perks.append(PerkInstance("OneArmed", "OneArmed", ""))  # would block HealthPotion without conflict clearing!
    d.hero.hp.max = 20
    d.hero.hp.set(1)
    d.gold = 10
    obs_u = env.encode_obs()
    fast_u = env.get_action_mask()
    assert np.array_equal(fast_u, obs_u["action_mask"])
    assert not obs_u["action_mask"][0], "1 HP CurseOfGreed should NOT be acquirable!"
    assert obs_u["action_mask"][1] and obs_u["action_mask"][97], "ChainMail should allow both acquire (1) and discard (97)!"
    assert not obs_u["action_mask"][17], "Regular GreatAxe should NOT toggle on ActiveDungeonBoard!"
    assert obs_u["action_mask"][22] and not obs_u["action_mask"][18], "HealthPotion should be 1-click confirmable (22) even under OneArmed!"
    obs_after_pot, _, _, _, _ = env.step(22)
    assert env.sim.phase == "ActiveDungeonBoard" and d.hero.hp.current == 3, (
        f"Expected 1-click HealthPotion heal to 3 HP, got phase={env.sim.phase}, hp={d.hero.hp.current}"
    )
    obs_after_disc, _, _, _, _ = env.step(97)
    assert env.sim.phase == "ActiveDungeonBoard" and d.gold == 11, (
        f"Expected 1-click discard ChainMail (+1 gold), got phase={env.sim.phase}, gold={d.gold}"
    )

    # 2) Stay-vs-flee preview (g[88..95])
    env_f = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab, unified_board=True)
    env_f.reset(seed=77)
    df = env_f.sim.dungeon
    assert df is not None
    df.board.tiles = [None] * 9
    df.belt.tiles = [None] * 4
    df.belt.selected_slots.clear()
    df.hero.perks = [PerkInstance("Chill", "Chill", ""), PerkInstance("Sneaky", "Sneaky", "")]
    df.hero.hp.max = 30
    df.hero.hp.set(18)
    df.hero.attack.current = 2
    mon = env_f.sim._make_tile("SkeletonKing")
    mon.hp.max = 20
    mon.hp.set(20)
    mon.attack_index = len(mon.attacks) - 1  # last attack -> next attack wraps to 0 (Slumber = 0 dmg, free flee!)
    sync_monster_current_attack(env_f.sim, mon)
    df.board.tiles[0] = mon
    env_f.step(0)  # enter battle (Sneaky + Chill active)
    env_f.step(43)  # attack once -> Sneaky used, monster hits Hack -> Chill spent, attack_index -> 0 (Slumber)
    assert df.battle is not None and df.battle.has_hero_attacked_at_least_once
    assert mon.attack_index == 0 and df.hero.perks[0].chill_can_use is False and df.hero.perks[1].sneaky_used is True
    obs_flee_good = env_f.encode_obs()
    assert obs_flee_good["global_feats"][90] == 1.0, (
        f"Slumber flee should be free, g[88:]={obs_flee_good['global_feats'][88:]}"
    )
    assert obs_flee_good["global_feats"][91] > 0.0, (
        f"Expected positive flee_reenter_hp_saving with spent Chill+Sneaky on Slumber, got {obs_flee_good['global_feats'][91]}"
    )
    assert obs_flee_good["global_feats"][92] >= 0.5, "Expected flee_resets_count >= 2/4 for spent Chill+Sneaky"
    mon.hp.set(2)
    obs_flee_kill = env_f.encode_obs()
    assert obs_flee_kill["global_feats"][91] <= 0.0, (
        f"1-shot killable monster should NOT have positive flee saving, got {obs_flee_kill['global_feats'][91]}"
    )

    # 3) Non-farmable boss high-watermark damage shaping
    env_b = KrumitRLEnv(
        hero_level=5,
        prestige_level=9,
        vocab=vocab,
        unified_board=True,
        kill_reward=0.0,
        hp_shaping_coef=0.0,
        boss_dmg_shaping_coef=0.40,
        gem_clear_reward_coef=0.0,
    )
    env_b.reset(seed=77)
    db = env_b.sim.dungeon
    assert db is not None
    db.dungeon_deck.clear()
    db.board.tiles = [None] * 9
    db.belt.tiles = [None] * 4
    db.belt.selected_slots.clear()
    db.hero.hp.max = 50
    db.hero.hp.set(50)
    db.hero.attack.current = 5
    boss = env_b.sim._make_tile("Cardoso")
    boss.hp.max = 20
    boss.hp.set(20)
    boss.attack_index = 0
    sync_monster_current_attack(env_b.sim, boss)
    db.board.tiles[0] = boss
    env_b.sim.meta.dungeons_completed = 5
    env_b.sim.meta.current_dungeon_index = 5
    env_b._init_boss_watermarks()
    _, r_enter, _, _, _ = env_b.step(0)
    _, r_hit1, _, _, _ = env_b.step(43)
    min_hp_after_hit1 = boss.hp.current
    assert min_hp_after_hit1 < 20
    exp_r1 = 0.40 * float(20 - min_hp_after_hit1) / 20.0 - 0.0005
    assert abs(r_hit1 - exp_r1) < 1e-4, f"Expected {exp_r1} boss dmg shaping, got {r_hit1}"
    # Heal boss back to 20 -> watermark stays at min_hp_after_hit1, re-hitting above watermark gives 0.0 shaping!
    boss.hp.set(20)
    boss.attack_index = 0
    sync_monster_current_attack(env_b.sim, boss)
    _, r_rehit, _, _, _ = env_b.step(43)
    assert boss.hp.current >= min_hp_after_hit1
    assert abs(r_rehit - (-0.0005)) < 1e-5, f"Healed boss re-hit should give 0 shaping (non-farmable), got {r_rehit}"

    # 4) Boss-Encounter FDR pool round-trip + legacy dict import
    bpool = FailureDrivenRestartPool(boss_fdr_ratio=0.35)
    bpool.add_boss_snapshot("Cardoso", env_b.clone_sim())
    bpool.record_boss_outcome("Cardoso", survived=False)
    snap_out, is_boss = bpool.sample_snapshot_with_kind(np.random.default_rng(7))
    assert snap_out is not None and is_boss is True
    exp = bpool.export_state()
    bpool2 = FailureDrivenRestartPool()
    bpool2.import_state(exp, env_b.catalog)
    assert bpool2.stats()["boss_pool_sizes"].get("Cardoso") == 1
    assert bpool2.stats()["boss_failure_counts"].get("Cardoso", 0.0) >= 0.9
    bpool2.import_state({"pools": {}, "failure_counts": {}}, env_b.catalog)
    assert not bpool2.has_boss_snapshots()

    # 5) Legacy v8 checkpoint backward compatibility
    v8_ckpt = Path("checkpoints/bruno_l5_p9_v8/latest.pt")
    if v8_ckpt.exists():
        m8, _ = ismcts_load_model(str(v8_ckpt), device="cpu")
        assert m8.num_actions == 96
        env_leg = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab, unified_board=False)
        obs_leg = env_leg.reset(seed=50000)
        p8 = ISMCTSPlayer(m8, num_sims=8, seed=1)
        a_greed = p8.greedy(obs_leg)
        a_mcts = p8.act(env_leg, obs_leg)
        assert obs_leg["action_mask"][a_greed] and obs_leg["action_mask"][a_mcts]

    print(f"[STAGE2 PASS] unified_board ({steps_checked} mask parity checks), flee_vs_stay, non-farmable boss shaping, boss FDR & v8 compat OK")


def test_stage3_upgrades() -> None:
    from pathlib import Path
    from rl.distill_warmstart import project_v8_policy_to_v9
    from rl.exit_buffer import ExpertReplayBuffer, collect_exit_batch
    from rl.ismcts import ISMCTSPlayer, load_model as ismcts_load_model

    vocab = Vocab()
    env = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab, unified_board=True)
    obs = env.reset(seed=101)

    # 1) Larger d=192, h=6, l=3 model with value attention-pooling
    net192 = KrumitEntityNet(
        tile_vocab_size=vocab.TILE_VOCAB_SIZE,
        perk_vocab_size=vocab.PERK_VOCAB_SIZE,
        dungeon_vocab_size=vocab.DUNGEON_VOCAB_SIZE,
        d_model=192,
        n_heads=6,
        n_layers=3,
        use_value_attn_pool=True,
    )
    assert hasattr(net192, "value_attn")
    batch = {k: torch.as_tensor(v).unsqueeze(0) for k, v in obs.items()}
    logits, val, vlogits = net192.forward_with_vlogits(batch)
    assert logits.shape == (1, NUM_ACTIONS) and vlogits.shape == (1, net192.num_value_bins)
    (logits.mean() + vlogits.mean()).backward()
    assert net192.value_attn.weight.grad is not None and torch.isfinite(net192.value_attn.weight.grad).all()
    net192.zero_grad(set_to_none=True)
    net192.eval()

    # 2) ISMCTSPlayer.search returns normalized legal visit distribution & finite root value
    player = ISMCTSPlayer(net192, num_sims=8, max_depth=16, gamma=0.998, seed=7)
    a_best, vprobs, rval = player.search(env, obs=obs, temp=1.0)
    assert obs["action_mask"][a_best]
    assert vprobs.shape == (NUM_ACTIONS,) and abs(float(vprobs.sum()) - 1.0) < 1e-4
    assert np.all(vprobs[~obs["action_mask"]] == 0.0) and np.isfinite(rval)

    # 3) ExpertReplayBuffer insertion, priority eviction & sampling + collect_exit_batch
    ebuf = ExpertReplayBuffer(capacity=6)
    ebuf.add_transitions([obs] * 4, [vprobs] * 4, [1.0] * 4, [1.0] * 4, priority_key=(0, 0, 1.0))
    ebuf.add_transitions([obs] * 4, [vprobs] * 4, [2.0] * 4, [1.5] * 4, priority_key=(1, 2, 10.0))
    assert len(ebuf) <= 6
    s_obs, s_pi, s_val, s_w = ebuf.sample(4, np.random.default_rng(11))
    assert s_pi.shape == (4, NUM_ACTIONS) and s_val.shape == (4,) and s_w.shape == (4,)

    ex_kwargs = {
        "d_model": 192,
        "n_heads": 6,
        "n_layers": 3,
        "num_actions": NUM_ACTIONS,
        "global_feat_dim": 96,
        "board_feat_dim": 58,
        "belt_feat_dim": 24,
        "use_next_tile": True,
        "next_tile_feat_dim": 18,
        "num_value_bins": net192.num_value_bins,
        "v_min": net192.v_min,
        "v_max": net192.v_max,
        "use_value_attn_pool": True,
    }
    records, stats = collect_exit_batch(
        model_state_dict=net192.state_dict(),
        model_kwargs=ex_kwargs,
        snapshots_serialized=[env.sim.export_snapshot()],
        num_workers=1,
        num_episodes=2,
        num_sims=4,
        max_depth=16,
        gamma=0.998,
        max_episode_steps=20,
        seed=5,
    )
    assert stats["episodes"] == 2 and stats["transitions"] > 0 and len(records) > 0

    # 4) Legacy v8 -> v9 policy projection + use_value_attn_pool == False backward compat
    v8_ckpt = Path("checkpoints/bruno_l5_p9_v8/latest.pt")
    if v8_ckpt.exists():
        m8, _ = ismcts_load_model(str(v8_ckpt), device="cpu")
        assert m8.use_value_attn_pool is False
        # Board projection check
        env_p = KrumitRLEnv(hero_level=5, prestige_level=9, vocab=vocab, unified_board=True)
        obs_b = env_p.reset(seed=77)
        p_b, val_b = project_v8_policy_to_v9(m8, env_p, obs_b)
        assert p_b.shape == (NUM_ACTIONS,) and abs(float(p_b.sum()) - 1.0) < 1e-4
        assert np.all(p_b[~obs_b["action_mask"]] == 0.0) and np.isfinite(val_b)
        # Enter ActiveBattle and check battle projection
        mon_slot = next(
            i for i, t in enumerate(env_p.sim.dungeon.board.tiles) if t is not None and t.is_monster
        )
        obs_bat, *_ = env_p.step(mon_slot)
        p_bat, _ = project_v8_policy_to_v9(m8, env_p, obs_bat)
        assert abs(float(p_bat.sum()) - 1.0) < 1e-4 and np.all(p_bat[~obs_bat["action_mask"]] == 0.0)

    print(
        f"[STAGE3 PASS] d=192/l=3 value_attn_pool, ISMCTS.search, "
        f"ExIt ({stats['transitions']} trans), & v8->v9 projection OK"
    )


def test_mage_rl_pipeline(n_episodes: int = 10) -> None:
    """Verify Greybeard (mage) works end-to-end across KrumitRLEnv, SyncVecEnv, and KrumitEntityNet."""
    from rl.vec_env import SyncKrumitVecEnv

    rng = np.random.default_rng(777)
    env = KrumitRLEnv(hero_class="mage", hero_level=5, prestige_level=9)
    total_steps = 0
    for ep in range(n_episodes):
        obs = env.reset(seed=5000 + ep)
        assert env.sim.meta is not None and env.sim.meta.hero_class == "mage"
        for _ in range(200):
            mask = obs["action_mask"]
            legal = np.flatnonzero(mask)
            assert legal.size > 0, f"Empty legal mask for mage at phase={env.sim.phase}"
            a = int(rng.choice(legal))
            obs, r, term, trunc, _ = env.step(a)
            assert np.isfinite(r)
            total_steps += 1
            if term or trunc:
                break
    assert total_steps >= 50

    # SyncVecEnv + model forward/backward check on mage batch
    from rl.vocab import get_default_vocab
    vec = SyncKrumitVecEnv(num_envs=2, hero_class="mage", hero_level=5, prestige_level=9, base_seed=123)
    batch_obs = vec.reset()
    vocab = get_default_vocab()
    model = KrumitEntityNet(
        tile_vocab_size=vocab.TILE_VOCAB_SIZE,
        perk_vocab_size=vocab.PERK_VOCAB_SIZE,
        dungeon_vocab_size=vocab.DUNGEON_VOCAB_SIZE,
        d_model=64,
        n_layers=1,
        n_heads=4,
    )
    tensors = {k: torch.from_numpy(v) for k, v in batch_obs.items()}
    actions, logp, ent, vals = model.get_action_and_value(tensors)
    loss = -(logp.mean() + 0.01 * ent.mean()) + 0.5 * vals.pow(2).mean()
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    next_obs, rews, terms, truncs, _ = vec.step(actions.numpy())
    assert next_obs["action_mask"].shape == (2, NUM_ACTIONS)
    vec.close()
    print(f"[MAGE RL PASS] {n_episodes} episodes ({total_steps} steps) + SyncVecEnv + backward OK")


if __name__ == "__main__":
    test_env_episodes(20)
    test_decode_and_phases()
    test_observability_and_fdr_gaps()
    test_battle_calc_projections()
    test_v9_stage2_upgrades()
    test_stage3_upgrades()
    test_mage_rl_pipeline(10)
    test_model_device("cpu", batch_size=32)
    if _mps_linear_supported():
        test_model_device("mps", batch_size=32)
    else:
        print(
            "[MPS SKIP] torch.backends.mps.is_available()=True, but PyTorch "
            f"{torch.__version__} nn.Linear fails on this macOS host "
            "(missing MPSNDArray arrayViewWithShape:strides:)."
        )
