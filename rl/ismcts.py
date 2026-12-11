"""Determinized Neural ISMCTS (single-observer PUCT) on top of KrumitEntityNet.

Hidden information in Krumit's Tale is only the order of the remaining dungeon
deck (and the in-dungeon RNG stream). Each simulation samples a determinization:
it clones the sim, uniformly shuffles `dungeon_deck`, and reseeds `meta.rng`, so
the search never sees the true future draw order. Statistics are shared across
determinizations in one tree keyed by action path.

Search is used only in in-dungeon phases; everywhere else the greedy policy acts.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from rl.env import KrumitRLEnv, NUM_ACTIONS
from sim.rng import DotNetRandom, list_shuffle

SEARCH_PHASES = {
    "ActiveDungeonBoard",
    "ActiveBattle",
    "BoardTileAcquireOrDiscard",
    "BoardTargeting",
    "BoardBeltConfirm",
    "ReplaceBeltTile",
}


def _to_tensors(obs: dict, device: torch.device) -> dict:
    return {
        k: torch.from_numpy(np.asarray(v)).unsqueeze(0).to(device)
        for k, v in obs.items()
    }


class _Node:
    __slots__ = ("n", "w", "priors", "children", "value")

    def __init__(self) -> None:
        self.n = 0
        self.w = 0.0
        self.priors: Dict[int, float] = {}
        self.children: Dict[int, "_Node"] = {}
        self.value = 0.0


def clone_env(env: KrumitRLEnv) -> KrumitRLEnv:
    e = copy.copy(env)  # shares catalog/vocab
    e.sim = env.sim.clone()
    e._dead_select_slots = set(env._dead_select_slots)
    e._cancelled_battle_slots = set(env._cancelled_battle_slots)
    e._cancelled_replace_slots = set(env._cancelled_replace_slots)
    e._recent_toggle_states = set(env._recent_toggle_states)
    e._boss_min_hp_seen = dict(env._boss_min_hp_seen)
    e._captured_boss_guids = set(env._captured_boss_guids)
    return e


def determinize(env: KrumitRLEnv, rng: random.Random, keep_first: bool = True) -> None:
    """Resample hidden info in-place on a cloned env, optionally keeping visible next tile dungeon_deck[0] fixed."""
    d = env.sim.dungeon
    if d is not None and len(d.dungeon_deck) > 1:
        order_rng = DotNetRandom(rng.randrange(1, 2**31 - 1))
        if keep_first:
            first = d.dungeon_deck[0]
            tail = list(d.dungeon_deck[1:])
            list_shuffle(tail, order_rng)
            d.dungeon_deck[:] = [first] + tail
        else:
            all_tiles = list(d.dungeon_deck)
            list_shuffle(all_tiles, order_rng)
            d.dungeon_deck[:] = all_tiles
    if env.sim.meta is not None:
        env.sim.meta.rng = DotNetRandom(rng.randrange(1, 2**31 - 1))


class ISMCTSPlayer:
    def __init__(
        self,
        model: torch.nn.Module,
        num_sims: int = 64,
        c_puct: float = 1.5,
        gamma: float = 0.995,
        max_depth: int = 40,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.model = model.eval()
        self._num_actions = int(getattr(model, "num_actions", NUM_ACTIONS))
        self.num_sims = num_sims
        self.c_puct = c_puct
        self.gamma = gamma
        self.max_depth = max_depth
        self.device = torch.device(device)
        self.rng = random.Random(seed)
        self._qmin = 0.0
        self._qmax = 0.0

    @torch.no_grad()
    def _eval(self, obs: dict):
        logits, value = self.model(_to_tensors(obs, self.device))
        logits = logits[0]
        mask = torch.from_numpy(obs["action_mask"][: self._num_actions]).to(self.device)
        logits = logits.masked_fill(~mask, -1e9)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs, float(value[0])

    @torch.no_grad()
    def greedy(self, obs: dict) -> int:
        probs, _ = self._eval(obs)
        mask = obs["action_mask"][: self._num_actions]
        probs = np.where(mask, probs, -1.0)
        return int(np.argmax(probs))

    def _expand(self, node: _Node, obs: dict) -> float:
        probs, value = self._eval(obs)
        mask = obs["action_mask"][: self._num_actions]
        node.priors = {int(a): float(probs[a]) for a in np.flatnonzero(mask)}
        node.value = value
        return value

    def _select(self, node: _Node, legal: np.ndarray) -> int:
        total_n = max(1, node.n)
        sqrt_n = math.sqrt(total_n)
        rng_q = max(1e-6, self._qmax - self._qmin)
        best, best_score = -1, -1e18
        for a in np.flatnonzero(legal[: self._num_actions]):
            a = int(a)
            child = node.children.get(a)
            p = node.priors.get(a, 1e-3)
            if child is None or child.n == 0:
                q = (node.w / node.n - self._qmin) / rng_q if node.n else 0.0
                n_a = 0
            else:
                q = (child.w / child.n - self._qmin) / rng_q
                n_a = child.n
            score = q + self.c_puct * p * sqrt_n / (1 + n_a)
            if score > best_score:
                best, best_score = a, score
        return best

    def _simulate(self, root: _Node, root_env: KrumitRLEnv, root_obs: dict, keep_first: bool = True) -> None:
        env = clone_env(root_env)
        determinize(env, self.rng, keep_first=keep_first)
        node = root
        path = [root]
        rewards = []
        legal = root_obs["action_mask"][: self._num_actions]
        leaf_value = 0.0
        for depth in range(self.max_depth):
            if not legal.any():
                break
            if not node.priors:
                obs = root_obs if depth == 0 else env.encode_obs()
                leaf_value = self._expand(node, obs)
                break
            a = self._select(node, legal)
            _, r, term, trunc, _ = env.step(a, encode_obs=False)
            rewards.append(r)
            child = node.children.get(a)
            if child is None:
                child = _Node()
                node.children[a] = child
            node = child
            path.append(node)
            if term or trunc:
                leaf_value = 0.0
                break
            if env.sim.phase not in SEARCH_PHASES:
                # left the in-dungeon decision region: bootstrap with the value net
                obs = env.encode_obs()
                _, leaf_value = self._eval(obs)
                break
            if not node.priors:
                obs = env.encode_obs()
                leaf_value = self._expand(node, obs)
                break
            if depth + 1 >= self.max_depth:
                obs = env.encode_obs()
                _, leaf_value = self._eval(obs)
                break
            legal = env.get_action_mask()[: self._num_actions]
        else:
            obs = env.encode_obs()
            _, leaf_value = self._eval(obs)

        # backup discounted returns along the path
        g = leaf_value
        for i in range(len(path) - 1, -1, -1):
            node_i = path[i]
            if i < len(rewards):
                g = rewards[i] + self.gamma * g
            node_i.n += 1
            node_i.w += g
            q = node_i.w / node_i.n
            if q < self._qmin:
                self._qmin = q
            if q > self._qmax:
                self._qmax = q

    def search(
        self,
        env: KrumitRLEnv,
        obs: Optional[dict] = None,
        temp: float = 1.0,
        keep_first: bool = True,
    ) -> Tuple[int, np.ndarray, float]:
        """Run PUCT IS-MCTS search and return `(best_action, visit_probs, root_value)`."""
        if obs is None:
            obs = env.encode_obs()
        legal = obs["action_mask"][: self._num_actions]
        visit_probs = np.zeros(self._num_actions, dtype=np.float32)

        if env.sim.phase not in SEARCH_PHASES or self.num_sims <= 0:
            probs, val = self._eval(obs)
            p_leg = np.where(legal, probs[: self._num_actions], 0.0).astype(np.float64)
            s = float(p_leg.sum())
            if s > 1e-12:
                visit_probs[:] = (p_leg / s).astype(np.float32)
            else:
                idxs = np.flatnonzero(legal)
                if len(idxs) > 0:
                    visit_probs[idxs] = 1.0 / float(len(idxs))
            return int(np.argmax(np.where(legal, probs[: self._num_actions], -1.0))), visit_probs, float(val)

        legal_idxs = np.flatnonzero(legal)
        if len(legal_idxs) == 1:
            a0 = int(legal_idxs[0])
            visit_probs[a0] = 1.0
            _, val = self._eval(obs)
            return a0, visit_probs, float(val)

        root = _Node()
        self._expand(root, obs)
        self._qmin, self._qmax = root.value, root.value
        for _ in range(self.num_sims):
            self._simulate(root, env, obs, keep_first=keep_first)

        visits = {a: c.n for a, c in root.children.items() if legal[a] and c.n > 0}
        if not visits:
            probs = np.array([root.priors.get(int(a), 0.0) if legal[a] else 0.0 for a in range(self._num_actions)], dtype=np.float64)
            s = float(probs.sum())
            if s > 1e-12:
                visit_probs[:] = (probs / s).astype(np.float32)
            elif len(legal_idxs) > 0:
                visit_probs[legal_idxs] = 1.0 / float(len(legal_idxs))
            return self.greedy(obs), visit_probs, float(root.value)

        inv_temp = 1.0 / max(1e-3, float(temp))
        weights = np.zeros(self._num_actions, dtype=np.float64)
        for a, cnt in visits.items():
            weights[a] = float(cnt) ** inv_temp
        w_sum = float(weights.sum())
        if w_sum > 1e-12:
            visit_probs[:] = (weights / w_sum).astype(np.float32)
        best_action = max(visits, key=lambda a: (visits[a], root.priors.get(a, 0.0)))
        root_val = float(root.w / root.n) if root.n > 0 else float(root.value)
        return int(best_action), visit_probs, root_val

    def act(self, env: KrumitRLEnv, obs: Optional[dict] = None) -> int:
        if obs is None:
            obs = env.encode_obs()
        if env.sim.phase not in SEARCH_PHASES or self.num_sims <= 0:
            return self.greedy(obs)
        legal = obs["action_mask"][: self._num_actions]
        if int(legal.sum()) == 1:
            return int(np.flatnonzero(legal)[0])
        best_action, _, _ = self.search(env, obs=obs, temp=1.0)
        return best_action


def load_model(ckpt_path: str, device: str = "cpu"):
    from rl.model import KrumitEntityNet
    from rl.vocab import get_default_vocab

    vocab = get_default_vocab()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get("args", {})
    sd = ckpt["model_state_dict"]
    num_actions = 105 if "head_discard_board.weight" in sd else int(a.get("num_actions", 96))
    use_value_attn_pool = "value_attn.weight" in sd
    val_layer_idxs = {
        int(k.split(".")[2])
        for k in sd.keys()
        if k.startswith("value_encoder.layers.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
    }
    value_n_layers = (max(val_layer_idxs) + 1) if val_layer_idxs else int(a.get("value_n_layers", 0))
    global_feat_dim = int(sd["global_proj.0.weight"].shape[1] - 16) if "global_proj.0.weight" in sd else int(a.get("global_feat_dim", 88))
    board_feat_dim = int(sd["board_proj.0.weight"].shape[1] - 32) if "board_proj.0.weight" in sd else int(a.get("board_feat_dim", 58))
    belt_feat_dim = int(sd["belt_proj.0.weight"].shape[1] - 32) if "belt_proj.0.weight" in sd else int(a.get("belt_feat_dim", 24))
    use_next_tile = "next_tile_proj.0.weight" in sd
    next_tile_feat_dim = int(sd["next_tile_proj.0.weight"].shape[1] - 32) if use_next_tile else int(a.get("next_tile_feat_dim", 18))
    num_value_bins = int(sd["value_head.2.weight"].shape[0]) if "value_head.2.weight" in sd else int(a.get("num_value_bins", 1))
    v_min = float(a.get("v_min", -2.0))
    v_max = float(
        a.get(
            "v_max",
            45.0 if num_value_bins >= 95 else (36.0 if num_value_bins > 51 else 18.0),
        )
    )
    model = KrumitEntityNet(
        vocab.TILE_VOCAB_SIZE,
        vocab.PERK_VOCAB_SIZE,
        vocab.DUNGEON_VOCAB_SIZE,
        d_model=a.get("d_model", 128),
        n_heads=a.get("n_heads", 4),
        n_layers=a.get("n_layers", 2),
        num_actions=num_actions,
        global_feat_dim=global_feat_dim,
        board_feat_dim=board_feat_dim,
        belt_feat_dim=belt_feat_dim,
        use_next_tile=use_next_tile,
        next_tile_feat_dim=next_tile_feat_dim,
        num_value_bins=num_value_bins,
        v_min=v_min,
        v_max=v_max,
        use_value_attn_pool=use_value_attn_pool,
        value_n_layers=value_n_layers,
    )
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt
