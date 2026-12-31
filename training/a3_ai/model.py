"""Entity Transformer policy/value network for A3 Cards.

The model scores every legal action produced by the rules engine, applies a
legal-action softmax, and exposes auxiliary heads for value, rank, identity
belief and optional hidden-hand belief.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn
import torch.nn.functional as F

from .schema import (
    ACTION_FEAT_DIM,
    CARD_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    NUM_ACTION_TYPES,
    PLAYER_FEAT_DIM,
    Phase,
)


PHASE_KEYS: Mapping[Phase, str] = {
    Phase.PLAY: "play",
    Phase.RETURN: "return",
    Phase.PICK: "pick",
    Phase.REVEAL: "reveal",
}


@dataclass(frozen=True)
class ModelConfig:
    card_feat_dim: int = CARD_FEAT_DIM
    player_feat_dim: int = PLAYER_FEAT_DIM
    global_feat_dim: int = GLOBAL_FEAT_DIM
    action_feat_dim: int = ACTION_FEAT_DIM
    d_model: int = 192
    nhead: int = 4
    num_layers: int = 4
    dim_feedforward: int = 768
    dropout: float = 0.1
    hand_owner_head: bool = True


@dataclass
class ModelOutput:
    logits: torch.Tensor              # [B, A]
    value_team: torch.Tensor          # [B], tanh, [-1, 1]
    value_score: torch.Tensor         # [B], tanh, [-1, 1]
    round_reward: torch.Tensor        # [B], sigmoid, [0, 1]
    step_reward: torch.Tensor         # [B], tanh, [-1, 1]
    rank_logits: torch.Tensor         # [B, 4]
    identity_logits: torch.Tensor     # [B, 2, 4]
    hand_owner_logits: torch.Tensor | None  # [B, 52, 4]
    reveal_q: torch.Tensor            # [B, 2]


def _phase_value(phase: Phase | int | torch.Tensor) -> Phase:
    if isinstance(phase, torch.Tensor):
        values = phase.reshape(-1)
        if values.numel() == 0:
            raise ValueError("phase tensor must not be empty")
        if not bool(torch.all(values == values[0])):
            raise ValueError("a batch must contain exactly one phase")
        return Phase(int(values[0].item()))
    return Phase(int(phase))


def masked_softmax(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Softmax over legal actions only.

    action_mask is [B, A]; padded columns must be False.
    """

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    mask = action_mask.bool()
    scaled = logits / temperature
    scaled = scaled.masked_fill(~mask, torch.finfo(scaled.dtype).min)
    probs = torch.softmax(scaled, dim=-1)
    return probs.masked_fill(~mask, 0.0)


class A3PolicyValueNet(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        if cfg.d_model % cfg.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")

        self.card_proj = nn.Linear(cfg.card_feat_dim, cfg.d_model)
        self.player_proj = nn.Linear(cfg.player_feat_dim, cfg.d_model)
        self.global_proj = nn.Sequential(
            nn.Linear(cfg.global_feat_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.embed_norm = nn.LayerNorm(cfg.d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        nn.init.normal_(self.cls_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.trunk = nn.TransformerEncoder(
            layer,
            num_layers=cfg.num_layers,
            enable_nested_tensor=False,
        )
        self.state_norm = nn.LayerNorm(cfg.d_model)

        self.action_type_emb = nn.Embedding(NUM_ACTION_TYPES, cfg.d_model)
        self.action_feat_proj = nn.Linear(cfg.action_feat_dim, cfg.d_model)
        self.action_mlp = nn.Sequential(
            nn.Linear(cfg.d_model * 3, cfg.d_model),
            nn.GELU(),
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
        )

        self.policy_heads = nn.ModuleDict({
            key: nn.Sequential(
                nn.Linear(cfg.d_model * 3, cfg.d_model),
                nn.GELU(),
                nn.LayerNorm(cfg.d_model),
                nn.Linear(cfg.d_model, 1),
            )
            for key in PHASE_KEYS.values()
        })

        self.value_team = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.value_score = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.round_reward_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.step_reward_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 1),
        )
        self.rank_head = nn.Linear(cfg.d_model, 4)
        self.identity_head = nn.Linear(cfg.d_model, 8)
        self.reveal_q = nn.Linear(cfg.d_model, 2)
        self.hand_owner_head = (
            nn.Linear(cfg.d_model, 52 * 4) if cfg.hand_owner_head else None
        )

    def _encode_state(
        self,
        global_feats: torch.Tensor,
        card_feats: torch.Tensor,
        player_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the board state and return (state, card_tokens)."""

        batch_size = global_feats.size(0)

        # State trunk: [CLS] + global + 52 cards + 4 players.
        global_token = self.global_proj(global_feats).unsqueeze(1)
        card_tokens = self.card_proj(card_feats)
        player_tokens = self.player_proj(player_feats)
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls, global_token, card_tokens, player_tokens], dim=1)
        tokens = self.embed_norm(tokens)
        encoded = self.trunk(tokens)

        cls_state = encoded[:, 0]
        global_state = encoded[:, 1]
        card_state = encoded[:, 2:54].mean(dim=1)
        player_state = encoded[:, 54:58].mean(dim=1)
        state = self.state_norm(cls_state + global_state + card_state + player_state)
        return state, card_tokens

    def _score_actions(
        self,
        state: torch.Tensor,
        card_tokens: torch.Tensor,
        action_type: torch.Tensor,
        action_card_mask: torch.Tensor,
        action_feats: torch.Tensor,
        phase_value: Phase,
    ) -> torch.Tensor:
        """Score the given actions against the encoded state."""

        # Action encoding. The card projection is shared with the state trunk.
        type_embedding = self.action_type_emb(action_type)
        card_action = torch.einsum(
            "bal,bld->bad", action_card_mask, card_tokens
        )
        card_counts = action_card_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        card_action = card_action / card_counts
        action_embedding = self.action_mlp(
            torch.cat([type_embedding, card_action, self.action_feat_proj(action_feats)], dim=-1)
        )

        state_expanded = state.unsqueeze(1).expand(
            -1, action_embedding.size(1), -1
        )
        policy_input = torch.cat(
            [state_expanded, action_embedding, state_expanded * action_embedding],
            dim=-1,
        )
        return self.policy_heads[PHASE_KEYS[phase_value]](policy_input).squeeze(-1)

    def _build_output(
        self,
        state: torch.Tensor,
        logits: torch.Tensor,
        batch_size: int,
    ) -> ModelOutput:
        rank_logits = self.rank_head(state)
        identity_logits = self.identity_head(state).view(batch_size, 2, 4)
        hand_owner_logits = (
            None
            if self.hand_owner_head is None
            else self.hand_owner_head(state).view(batch_size, 52, 4)
        )

        return ModelOutput(
            logits=logits,
            value_team=torch.tanh(self.value_team(state)).squeeze(-1),
            value_score=torch.tanh(self.value_score(state)).squeeze(-1),
            round_reward=torch.sigmoid(self.round_reward_head(state)).squeeze(-1),
            step_reward=torch.tanh(self.step_reward_head(state)).squeeze(-1),
            rank_logits=rank_logits,
            identity_logits=identity_logits,
            hand_owner_logits=hand_owner_logits,
            reveal_q=self.reveal_q(state),
        )

    def forward(
        self,
        global_feats: torch.Tensor,
        card_feats: torch.Tensor,
        player_feats: torch.Tensor,
        action_type: torch.Tensor,
        action_card_mask: torch.Tensor,
        action_feats: torch.Tensor,
        phase: Phase | int | torch.Tensor,
    ) -> ModelOutput:
        phase_value = _phase_value(phase)
        batch_size = global_feats.size(0)
        state, card_tokens = self._encode_state(
            global_feats,
            card_feats,
            player_feats,
        )
        logits = self._score_actions(
            state,
            card_tokens,
            action_type,
            action_card_mask,
            action_feats,
            phase_value,
        )
        return self._build_output(state, logits, batch_size)

    def forward_chunked(
        self,
        global_feats: torch.Tensor,
        card_feats: torch.Tensor,
        player_feats: torch.Tensor,
        action_type: torch.Tensor,
        action_card_mask: torch.Tensor,
        action_feats: torch.Tensor,
        phase: Phase | int | torch.Tensor,
        *,
        action_chunk_size: int = 4096,
    ) -> ModelOutput:
        """Same as :meth:`forward` but scores actions in bounded chunks.

        The legal-action count can reach six figures in the tribute phase, and
        scoring them in one tensor needs hundreds of megabytes. Chunking keeps
        the peak allocation independent of the action count.
        """

        phase_value = _phase_value(phase)
        batch_size = global_feats.size(0)
        state, card_tokens = self._encode_state(
            global_feats,
            card_feats,
            player_feats,
        )

        action_count = action_type.size(1)
        chunk_size = max(1, int(action_chunk_size))
        if action_count <= chunk_size:
            logits = self._score_actions(
                state,
                card_tokens,
                action_type,
                action_card_mask,
                action_feats,
                phase_value,
            )
        else:
            chunks: list[torch.Tensor] = []
            for start in range(0, action_count, chunk_size):
                end = min(start + chunk_size, action_count)
                chunks.append(
                    self._score_actions(
                        state,
                        card_tokens,
                        action_type[:, start:end],
                        action_card_mask[:, start:end],
                        action_feats[:, start:end],
                        phase_value,
                    )
                )
            logits = torch.cat(chunks, dim=1)

        return self._build_output(state, logits, batch_size)

    def policy(
        self,
        global_feats: torch.Tensor,
        card_feats: torch.Tensor,
        player_feats: torch.Tensor,
        action_type: torch.Tensor,
        action_card_mask: torch.Tensor,
        action_feats: torch.Tensor,
        action_mask: torch.Tensor,
        phase: Phase | int | torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, ModelOutput]:
        output = self.forward(
            global_feats,
            card_feats,
            player_feats,
            action_type,
            action_card_mask,
            action_feats,
            phase,
        )
        return masked_softmax(output.logits, action_mask, temperature), output

    def count_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def masked_argmax(
    logits: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    """Argmax restricted to legal actions.

    Padded columns are illegal but still carry logits, so an unmasked argmax
    can select a padded column and report a false miss.
    """

    mask = action_mask.bool()
    masked = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
    return masked.argmax(dim=-1)


def policy_nll(
    logits: torch.Tensor,
    target: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    """Cross-entropy over legal actions, used by losses.py and tests."""

    log_probs = F.log_softmax(
        logits.masked_fill(~action_mask.bool(), torch.finfo(logits.dtype).min),
        dim=-1,
    )
    return -(target * log_probs).sum(dim=-1).mean()
