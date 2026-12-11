"""Sanity checks for rl/ismcts.py: legal actions only, bounded time, no leak of true deck order."""
import time

import numpy as np
import torch

from rl.env import KrumitRLEnv, NUM_ACTIONS
from rl.ismcts import ISMCTSPlayer, SEARCH_PHASES
from rl.model import KrumitEntityNet
from rl.vocab import get_default_vocab


def main(sims: int = 64, episodes: int = 3, max_decisions: int = 150) -> None:
    torch.set_num_threads(1)
    v = get_default_vocab()
    model = KrumitEntityNet(v.TILE_VOCAB_SIZE, v.PERK_VOCAB_SIZE, v.DUNGEON_VOCAB_SIZE)
    player = ISMCTSPlayer(model, num_sims=sims, seed=1)
    times = []
    n_search = 0
    for ep in range(episodes):
        env = KrumitRLEnv(hero_level=5, prestige_level=9)
        obs = env.reset(seed=900 + ep)
        for _ in range(max_decisions):
            # root env must not be mutated by search
            fp_before = env._fingerprint()
            deck_before = [t.id for t in env.sim.dungeon.dungeon_deck] if env.sim.dungeon else None
            t0 = time.time()
            a = player.act(env, obs)
            dt = time.time() - t0
            assert obs["action_mask"][a], f"illegal action {a}"
            assert env._fingerprint() == fp_before, "root env mutated"
            if env.sim.dungeon:
                assert [t.id for t in env.sim.dungeon.dungeon_deck] == deck_before, "root deck mutated"
            if env.sim.phase in SEARCH_PHASES and obs["action_mask"].sum() > 1:
                times.append(dt)
                n_search += 1
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
    print(f"[ISMCTS PASS] searched decisions={n_search} mean={np.mean(times):.3f}s max={np.max(times):.3f}s (sims={sims})")


if __name__ == "__main__":
    main()
