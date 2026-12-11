"""PyTorch Entity-Attention Actor-Critic network for Krumit's Tale."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def _make_entity_proj(in_dim: int, d_model: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, d_model),
        nn.GELU(),
        nn.Linear(d_model, d_model),
    )


def hl_gauss_targets(
    returns: torch.Tensor,
    v_min: float,
    v_max: float,
    num_bins: int,
    sigma_ratio: float = 0.75,
) -> torch.Tensor:
    """Convert scalar returns [B] into HL-Gauss soft categorical targets [B, num_bins]."""
    bw = (v_max - v_min) / max(1, num_bins - 1)
    sigma = sigma_ratio * bw
    edges = torch.linspace(
        v_min - 0.5 * bw,
        v_max + 0.5 * bw,
        num_bins + 1,
        device=returns.device,
        dtype=returns.dtype,
    )
    r_clamped = returns.clamp(v_min, v_max).unsqueeze(-1)
    cdf = 0.5 * (
        1.0 + torch.erf((edges.unsqueeze(0) - r_clamped) / (math.sqrt(2.0) * sigma))
    )
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)


class KrumitEntityNet(nn.Module):
    """Pre-LN Transformer Entity-Attention Actor-Critic with slot-aligned policy heads."""

    def __init__(
        self,
        tile_vocab_size: int,
        perk_vocab_size: int,
        dungeon_vocab_size: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        num_actions: int = 105,
        global_feat_dim: int = 96,
        board_feat_dim: int = 58,
        belt_feat_dim: int = 24,
        use_next_tile: bool = True,
        next_tile_feat_dim: int = 18,
        num_value_bins: int = 95,
        v_min: float = -2.0,
        v_max: float = 45.0,
        use_value_attn_pool: bool = True,
        detach_value_trunk: bool = True,
        value_n_layers: int = 0,
    ) -> None:
        super().__init__()
        if num_actions not in (96, 105):
            raise ValueError(f"KrumitEntityNet requires num_actions in (96, 105), got {num_actions}")

        self.d_model = d_model
        self.num_actions = num_actions
        self.global_feat_dim = int(global_feat_dim)
        self.board_feat_dim = int(board_feat_dim)
        self.belt_feat_dim = int(belt_feat_dim)
        self.use_next_tile = bool(use_next_tile)
        self.next_tile_feat_dim = int(next_tile_feat_dim)
        self.num_value_bins = max(1, int(num_value_bins))
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.use_value_attn_pool = bool(use_value_attn_pool)
        self.detach_value_trunk = bool(detach_value_trunk)
        self.value_n_layers = max(0, int(value_n_layers))

        # Learned entity vocab embeddings (index 0 = <EMPTY> stays zero)
        self.tile_emb = nn.Embedding(tile_vocab_size, 32, padding_idx=0)
        self.perk_emb = nn.Embedding(perk_vocab_size, 32, padding_idx=0)
        self.dungeon_emb = nn.Embedding(dungeon_vocab_size, 16, padding_idx=0)

        # Entity token projections -> d_model (33 tokens when use_next_tile=True)
        # 0: Global (global_feats[:72] + dungeon_emb[16] + global_feats[72:] = global_feat_dim + 16; aligned for partial transfer)
        self.global_proj = _make_entity_proj(self.global_feat_dim + 16, d_model)
        # 1..9: Board slots 0..8 (board_feats[:28] + tile_emb[32] + board_feats[28:] = board_feat_dim + 32)
        self.board_proj = _make_entity_proj(self.board_feat_dim + 32, d_model)
        # 10..13: Belt slots 0..3 (belt_feats[:16] + tile_emb[32] + belt_feats[16:] = belt_feat_dim + 32)
        self.belt_proj = _make_entity_proj(self.belt_feat_dim + 32, d_model)
        # 14..19: Offer slots 0..5 (offer_feats[20] + tile/perk_emb[32] = 52)
        self.offer_proj = _make_entity_proj(20 + 32, d_model)
        # 20: Deck-belief & Hero-deck summary (dungeon_vec[32] + hero_vec[32] = 64)
        self.deck_proj = _make_entity_proj(32 + 32, d_model)
        # 21: Perks summary (perk_mean[32] + perk_sum[32] = 64)
        self.perks_proj = _make_entity_proj(32 + 32, d_model)
        # 22: Upcoming Journey summary (9 * dungeon_emb[16] = 144)
        self.journey_proj = _make_entity_proj(9 * 16, d_model)
        # 23: Dedicated Dungeon Monster Pool token (dungeon_vec[32])
        self.dungeon_mon_proj = _make_entity_proj(32, d_model)
        # 24..31: Individual Perk Slot tokens (perk_emb[32], up to 8 perks)
        self.perk_slot_proj = _make_entity_proj(32, d_model)
        # 32: Publicly visible next dungeon tile token (next_tile_feats + tile_emb[32])
        if self.use_next_tile:
            self.next_tile_proj = _make_entity_proj(self.next_tile_feat_dim + 32, d_model)

        # Learned positional embeddings for board (2D row/col), belt, offer, and deck/perks
        self.board_row_emb = nn.Parameter(torch.zeros(3, d_model))
        self.board_col_emb = nn.Parameter(torch.zeros(3, d_model))
        self.belt_pos_emb = nn.Parameter(torch.zeros(4, d_model))
        self.offer_pos_emb = nn.Parameter(torch.zeros(6, d_model))

        # Precompute 2D grid indices [9] for board slots 0..8
        board_rows = torch.tensor([i // 3 for i in range(9)], dtype=torch.long)
        board_cols = torch.tensor([i % 3 for i in range(9)], dtype=torch.long)
        self.register_buffer("board_rows", board_rows, persistent=False)
        self.register_buffer("board_cols", board_cols, persistent=False)

        # Pre-LN Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        # Slot-aligned Policy Heads
        # Board tokens 1..9
        self.head_select_board = nn.Linear(d_model, 1)
        self.head_target_board = nn.Linear(d_model, 1)
        if self.num_actions == 105:
            self.head_discard_board = nn.Linear(d_model, 1)

        # Belt tokens 10..13
        self.head_replace_belt = nn.Linear(d_model, 1)
        self.head_toggle_belt = nn.Linear(d_model, 1)
        self.head_confirm_belt = nn.Linear(d_model, 1)
        self.head_cancel_belt_confirm = nn.Linear(d_model, 1)
        self.head_target_belt = nn.Linear(d_model, 1)

        # Offer tokens 14..19
        self.head_pick_treasure = nn.Linear(d_model, 1)
        self.head_pick_perk = nn.Linear(d_model, 1)
        self.head_shop_buy = nn.Linear(d_model, 1)

        # Remaining 14 global/hub actions from [CLS, mean_pool]
        # [acquire(9), discard(10), cancel_tile(11), cancel_replace(16),
        #  cancel_target(42), attack(43), cancel_battle(44), flee_battle(45),
        #  skip_treasure(49), skip_perk(54), shop_reroll(61), open/close_shop(62),
        #  open/close_deck(63), continue_journey(64)]
        self.head_global = nn.Linear(2 * d_model, 14)

        # Slot-aligned DeckView trash scorer -> deck_trash(65..95)
        self.deck_slot_proj = _make_entity_proj(14 + 32, d_model)
        self.deck_trash_ctx_proj = nn.Linear(2 * d_model, d_model)
        self.head_deck_trash = nn.Linear(d_model, 1)

        # Dedicated value-only Transformer trunk (optional; keeps critic capacity high with zero policy interference)
        if self.value_n_layers > 0:
            val_encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 2,
                batch_first=True,
                norm_first=True,
                dropout=0.0,
                activation="gelu",
            )
            self.value_encoder = nn.TransformerEncoder(
                val_encoder_layer,
                num_layers=self.value_n_layers,
                enable_nested_tensor=False,
            )
            self.value_encoder_norm = nn.LayerNorm(d_model)

        # Value Head: 2-layer MLP on [CLS, value_attn_pool] (or [CLS, mean_pool] for legacy)
        if self.use_value_attn_pool:
            self.value_attn = nn.Linear(d_model, 1)
        self.value_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, self.num_value_bins),
        )
        if self.num_value_bins > 1:
            self.register_buffer(
                "value_bins",
                torch.linspace(self.v_min, self.v_max, self.num_value_bins),
                persistent=False,
            )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                if m.in_proj_weight is not None:
                    nn.init.orthogonal_(m.in_proj_weight, gain=1.0)
                if m.in_proj_bias is not None:
                    nn.init.zeros_(m.in_proj_bias)
                nn.init.orthogonal_(m.out_proj.weight, gain=1.0)
                if m.out_proj.bias is not None:
                    nn.init.zeros_(m.out_proj.bias)

        # Small normal init for 2D/slot positional embeddings
        nn.init.normal_(self.board_row_emb, std=0.02)
        nn.init.normal_(self.board_col_emb, std=0.02)
        nn.init.normal_(self.belt_pos_emb, std=0.02)
        nn.init.normal_(self.offer_pos_emb, std=0.02)

        # Policy output heads use gain=0.01 for clean PPO startup
        policy_heads = [
            self.head_select_board,
            self.head_target_board,
            self.head_replace_belt,
            self.head_toggle_belt,
            self.head_confirm_belt,
            self.head_cancel_belt_confirm,
            self.head_target_belt,
            self.head_pick_treasure,
            self.head_pick_perk,
            self.head_shop_buy,
            self.head_global,
            self.head_deck_trash,
        ]
        if hasattr(self, "head_discard_board"):
            policy_heads.append(self.head_discard_board)
        for head in policy_heads:
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

        # Small output init on additive synergy/map/next-tile tokens to preserve transferred weights at step 0
        additive_projs = [self.dungeon_mon_proj, self.perk_slot_proj]
        if self.use_next_tile:
            additive_projs.append(self.next_tile_proj)
        for proj in additive_projs:
            nn.init.orthogonal_(proj[-1].weight, gain=0.05)
            nn.init.zeros_(proj[-1].bias)

        # Value head final linear uses gain=1.0
        if hasattr(self, "value_attn"):
            nn.init.orthogonal_(self.value_attn.weight, gain=1.0)
            nn.init.zeros_(self.value_attn.bias)
        nn.init.orthogonal_(self.value_head[-1].weight, gain=1.0)
        nn.init.zeros_(self.value_head[-1].bias)

    def _encode_entities(self, obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        # 0: Global token [B, 1, d_model] (aligned [:72, d_emb, 72:] for partial transfer)
        d_emb = self.dungeon_emb(obs["dungeon_id"].long())  # [B, 16]
        g_feats = obs["global_feats"][:, :self.global_feat_dim]
        t_global = self.global_proj(
            torch.cat([g_feats[:, :72], d_emb, g_feats[:, 72:]], dim=-1)
        ).unsqueeze(1)

        # 1..9: Board tokens [B, 9, d_model] (aligned [:28, b_emb, 28:] for partial transfer)
        b_emb = self.tile_emb(obs["board_ids"].long())  # [B, 9, 32]
        b_feats = obs["board_feats"][:, :, :self.board_feat_dim]
        b_in = torch.cat([b_feats[:, :, :28], b_emb, b_feats[:, :, 28:]], dim=-1)
        b_pos = (self.board_row_emb[self.board_rows] + self.board_col_emb[self.board_cols]).unsqueeze(0)
        t_board = self.board_proj(b_in) + b_pos

        # 10..13: Belt tokens [B, 4, d_model] (aligned [:16, l_emb, 16:] for partial transfer)
        l_emb = self.tile_emb(obs["belt_ids"].long())  # [B, 4, 32]
        l_feats = obs["belt_feats"][:, :, :self.belt_feat_dim]
        l_in = torch.cat([l_feats[:, :, :16], l_emb, l_feats[:, :, 16:]], dim=-1)
        t_belt = self.belt_proj(l_in) + self.belt_pos_emb.unsqueeze(0)

        # 14..19: Offer tokens [B, 6, d_model]
        is_perk = obs["offer_is_perk"].bool()
        offer_ids = obs["offer_ids"].long()
        tile_offer_ids = offer_ids.masked_fill(is_perk, 0)
        perk_offer_ids = offer_ids.masked_fill(~is_perk, 0)
        o_emb = torch.where(
            is_perk.unsqueeze(-1),
            self.perk_emb(perk_offer_ids),
            self.tile_emb(tile_offer_ids),
        )
        t_offer = self.offer_proj(
            torch.cat([obs["offer_feats"], o_emb], dim=-1)
        ) + self.offer_pos_emb.unsqueeze(0)

        # 20: Deck-belief & Hero-deck token [B, 1, d_model]
        dungeon_vec = torch.matmul(obs["dungeon_deck_counts"], self.tile_emb.weight)  # [B, 32]
        hero_vec = torch.matmul(obs["hero_deck_counts"], self.tile_emb.weight)  # [B, 32]
        t_deck = self.deck_proj(torch.cat([dungeon_vec, hero_vec], dim=-1)).unsqueeze(1)

        # 21: Perks summary token [B, 1, d_model]
        perk_ids = obs["perk_ids"].long()
        p_embs = self.perk_emb(perk_ids)  # [B, 16, 32]
        p_mask = (perk_ids != 0).float().unsqueeze(-1)  # [B, 16, 1]
        p_sum = (p_embs * p_mask).sum(dim=1)  # [B, 32]
        p_cnt = p_mask.sum(dim=1).clamp(min=1.0)  # [B, 1]
        p_mean = p_sum / p_cnt  # [B, 32]
        t_perks = self.perks_proj(torch.cat([p_mean, p_sum], dim=-1)).unsqueeze(1)

        # 22: Upcoming Journey token [B, 1, d_model]
        j_emb = self.dungeon_emb(obs["journey_ids"].long()).reshape(obs["journey_ids"].shape[0], 9 * 16)
        t_journey = self.journey_proj(j_emb).unsqueeze(1)

        # 23: Dedicated Dungeon Monster Pool token [B, 1, d_model]
        t_dungeon_mon = self.dungeon_mon_proj(dungeon_vec).unsqueeze(1)

        # 24..31: Individual Perk Slot tokens [B, 8, d_model]
        p_slot_ids = perk_ids[:, :8]
        p_slot_mask = (p_slot_ids != 0).float().unsqueeze(-1)
        t_perk_slots = self.perk_slot_proj(self.perk_emb(p_slot_ids)) * p_slot_mask

        tokens_list = [t_global, t_board, t_belt, t_offer, t_deck, t_perks, t_journey, t_dungeon_mon, t_perk_slots]
        if self.use_next_tile and "next_tile_id" in obs:
            nt_id = obs["next_tile_id"].long()
            nt_mask = (nt_id != 0).float().unsqueeze(-1)
            nt_emb = self.tile_emb(nt_id)
            nt_feats = obs["next_tile_feats"][:, :self.next_tile_feat_dim]
            t_next_tile = (self.next_tile_proj(torch.cat([nt_feats, nt_emb], dim=-1)) * nt_mask).unsqueeze(1)
            tokens_list.append(t_next_tile)

        return torch.cat(tokens_list, dim=1)  # [B, 33, d_model] (or 32 for legacy ckpts)

    def forward_with_vlogits(
        self, obs: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        unbatched = obs["global_feats"].ndim == 1
        if unbatched:
            obs = {k: v.unsqueeze(0) for k, v in obs.items()}

        tokens = self._encode_entities(obs)
        h = self.encoder_norm(self.encoder(tokens))  # [B, 32, d_model]

        cls_tok = h[:, 0, :]
        board_toks = h[:, 1:10, :]
        belt_toks = h[:, 10:14, :]
        offer_toks = h[:, 14:20, :]
        mean_pool = h.mean(dim=1)
        global_ctx = torch.cat([cls_tok, mean_pool], dim=-1)  # [B, 2 * d_model]

        # Slot-aligned logits
        l_select_board = self.head_select_board(board_toks).squeeze(-1)  # [B, 9] -> 0..8
        l_target_board = self.head_target_board(board_toks).squeeze(-1)  # [B, 9] -> 29..37

        l_replace_belt = self.head_replace_belt(belt_toks).squeeze(-1)  # [B, 4] -> 12..15
        l_toggle_belt = self.head_toggle_belt(belt_toks).squeeze(-1)  # [B, 4] -> 17..20
        l_confirm_belt = self.head_confirm_belt(belt_toks).squeeze(-1)  # [B, 4] -> 21..24
        l_cancel_belt_confirm = self.head_cancel_belt_confirm(belt_toks).squeeze(-1)  # [B, 4] -> 25..28
        l_target_belt = self.head_target_belt(belt_toks).squeeze(-1)  # [B, 4] -> 38..41

        l_pick_treasure = self.head_pick_treasure(offer_toks[:, :3, :]).squeeze(-1)  # [B, 3] -> 46..48
        l_pick_perk = self.head_pick_perk(offer_toks[:, :4, :]).squeeze(-1)  # [B, 4] -> 50..53
        l_shop_buy = self.head_shop_buy(offer_toks).squeeze(-1)  # [B, 6] -> 55..60

        l_global = self.head_global(global_ctx)  # [B, 14]

        # Sparse DeckView trash scorer (only evaluates when deck_trash actions 65..95 are legal)
        l_deck_trash = global_ctx.new_zeros((global_ctx.shape[0], 31))
        has_deck_trash = obs["action_mask"][:, 65:96].any(dim=-1)
        if bool(has_deck_trash.any()):
            idx = has_deck_trash.nonzero(as_tuple=False).squeeze(-1)
            ds_emb = self.tile_emb(obs["deck_slot_ids"][idx].long())  # [K, 31, 32]
            ds_h = self.deck_slot_proj(
                torch.cat([obs["deck_slot_feats"][idx], ds_emb], dim=-1)
            )  # [K, 31, d_model]
            ds_ctx = self.deck_trash_ctx_proj(global_ctx[idx]).unsqueeze(1)  # [K, 1, d_model]
            l_deck_trash[idx] = self.head_deck_trash(
                torch.nn.functional.gelu(ds_h + ds_ctx)
            ).squeeze(-1)  # [K, 31]

        logit_parts = [
            l_select_board,          # 0..8   (9)
            l_global[:, 0:3],        # 9..11  (3)
            l_replace_belt,          # 12..15 (4)
            l_global[:, 3:4],        # 16     (1)
            l_toggle_belt,           # 17..20 (4)
            l_confirm_belt,          # 21..24 (4)
            l_cancel_belt_confirm,   # 25..28 (4)
            l_target_board,          # 29..37 (9)
            l_target_belt,           # 38..41 (4)
            l_global[:, 4:8],        # 42..45 (4)
            l_pick_treasure,         # 46..48 (3)
            l_global[:, 8:9],        # 49     (1)
            l_pick_perk,             # 50..53 (4)
            l_global[:, 9:10],       # 54     (1)
            l_shop_buy,              # 55..60 (6)
            l_global[:, 10:14],      # 61..64 (4)
            l_deck_trash,            # 65..95 (31)
        ]
        if self.num_actions == 105:
            l_discard_board = self.head_discard_board(board_toks).squeeze(-1)  # [B, 9] -> 96..104
            logit_parts.append(l_discard_board)
        logits = torch.cat(logit_parts, dim=-1)

        masked_logits = logits.masked_fill(~obs["action_mask"][:, :self.num_actions].bool(), -1e9)
        if self.value_n_layers > 0:
            v_tokens = tokens.detach() if self.detach_value_trunk else tokens
            h_v = self.value_encoder_norm(self.value_encoder(v_tokens))
        else:
            h_v = h.detach() if self.detach_value_trunk else h
        cls_v = h_v[:, 0, :]
        if self.use_value_attn_pool:
            val_w = torch.softmax(self.value_attn(h_v), dim=1)  # [B, T, 1]
            val_pool = (val_w * h_v).sum(dim=1)  # [B, d_model]
            val_ctx = torch.cat([cls_v, val_pool], dim=-1)
        else:
            val_ctx = (
                torch.cat([cls_v, h_v.mean(dim=1)], dim=-1)
                if (self.detach_value_trunk or self.value_n_layers > 0)
                else global_ctx
            )
        v_logits = self.value_head(val_ctx)
        if self.num_value_bins > 1:
            values = (torch.softmax(v_logits, dim=-1) * self.value_bins).sum(dim=-1)
        else:
            values = v_logits.squeeze(-1)

        if unbatched:
            return masked_logits.squeeze(0), values.squeeze(0), v_logits.squeeze(0)
        return masked_logits, values, v_logits

    def forward(self, obs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        masked_logits, values, _ = self.forward_with_vlogits(obs)
        return masked_logits, values

    def get_action_and_value(
        self,
        obs: Dict[str, torch.Tensor],
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        masked_logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=masked_logits)
        if action is None:
            action = masked_logits.argmax(dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value
