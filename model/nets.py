"""Value networks: residual MLP and a latent-attention model over per-combo tokens."""
from __future__ import annotations

import torch
from torch import nn

from poker_notation import NUM_COMBOS, index_to_cards
from .data import IN_DIM, N_SCALAR, OUT_DIM
from .handeval import N_HAND_FEATURES, HandFeatures


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1, self.fc2 = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return x + self.fc2(self.drop(nn.functional.gelu(self.fc1(self.norm(x)))))


class ResMLP(nn.Module):
    """x (n, IN_DIM) -> (n, 2, 1326): cfv_oop and cfv_ip."""
    def __init__(self, d: int = 512, layers: int = 4, drop: float = 0.0, hand: bool = True):
        super().__init__()
        self.hand = HandFeatures(N_SCALAR) if hand else None   # strength / equity / blockers per combo
        self.inp = nn.Linear(IN_DIM + (N_HAND_FEATURES * NUM_COMBOS if hand else 0), d)
        self.blocks = nn.Sequential(*[ResBlock(d, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, OUT_DIM)

    def forward(self, x):
        if self.hand is not None:
            x = torch.cat([x, self.hand(x)], 1)
        return self.out(self.norm(self.blocks(self.inp(x)))).view(-1, 2, NUM_COMBOS)


class CardAttn(nn.Module):
    """Combo tokens (card embeddings + range weights) read into K latents and written back.

    Cost is linear in the 1326 combos (latent cross-attention), so it fits on a CPU.
    """
    def __init__(self, d: int = 96, latents: int = 32, blocks: int = 2, heads: int = 4):
        super().__init__()
        hi, lo = zip(*(index_to_cards(i) for i in range(NUM_COMBOS)))
        self.register_buffer("hi", torch.tensor(hi), persistent=False)
        self.register_buffer("lo", torch.tensor(lo), persistent=False)
        self.card = nn.Embedding(52, d)
        self.wproj = nn.Linear(2, d)
        self.ctx = nn.Sequential(nn.Linear(52 + N_SCALAR, d), nn.GELU(), nn.Linear(d, d))
        self.latent = nn.Parameter(torch.randn(latents, d) * 0.02)
        self.read = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(blocks)])
        self.mix = nn.ModuleList([ResBlock(d) for _ in range(blocks)])
        self.write = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(blocks)])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(blocks)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def forward(self, x):
        n = x.shape[0]
        ctx = self.ctx(x[:, : 52 + N_SCALAR])
        w = x[:, 52 + N_SCALAR:].view(n, 2, NUM_COMBOS).transpose(1, 2)  # (n, 1326, 2)
        tok = self.card(self.hi) + self.card(self.lo)                    # (1326, d)
        tok = tok.unsqueeze(0) + self.wproj(w) + ctx.unsqueeze(1)
        lat = self.latent.unsqueeze(0).expand(n, -1, -1) + ctx.unsqueeze(1)
        for read, mix, write, n1, n2 in zip(self.read, self.mix, self.write, self.n1, self.n2):
            lat = lat + read(n1(lat), tok, tok, need_weights=False)[0]
            lat = mix(lat)
            tok = tok + write(n2(tok), lat, lat, need_weights=False)[0]
        return self.head(tok).transpose(1, 2)                            # (n, 2, 1326)


def build(kind: str, **kw) -> nn.Module:
    return {"resmlp": ResMLP, "attn": CardAttn}[kind](**kw)
