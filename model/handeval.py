"""Hand strength features computed from the board and the two ranges (pure torch, ONNX-exportable).

`hand_scores` is a vectorised 7-card evaluator: a larger score is a better hand, equal scores tie.
`HandFeatures` turns (board bitmap, range OOP, range IP) into 5 features per combo:

    0  strength percentile among all combos that do not touch the board (0 worst .. 1 best)
    1  equity against the OOP range, card removal included (0.5 when nothing is left to compare)
    2  equity against the IP range
    3  share of the OOP range weight that this combo blocks (shares a card with)
    4  share of the IP range weight that this combo blocks

Only valid for river spots (a 5-card board). Combos that touch the board get all zeros.
"""
from __future__ import annotations

import torch
from torch import nn

from poker_notation import NUM_COMBOS, index_to_cards

N_HAND_FEATURES = 5
_B = 14  # each score component is 0..13 (rank + 1, 0 = missing)


def _top(mask: torch.Tensor, k: int) -> list[torch.Tensor]:
    """Highest k ranks present in mask (..., 13) as values rank+1, 0 when fewer are present."""
    ar1 = torch.arange(1, 14, device=mask.device, dtype=torch.float32)
    vals = torch.topk(mask.to(torch.float32) * ar1, k, dim=-1).values
    return [vals[..., i] for i in range(k)]


def _straight_high(pres: torch.Tensor) -> torch.Tensor:
    """pres (..., 13) bool -> value rank+1 of the highest straight's top card, 0 when none (wheel = 4)."""
    best = torch.zeros(pres.shape[:-1], device=pres.device)
    wheel = pres[..., 12] & pres[..., 0] & pres[..., 1] & pres[..., 2] & pres[..., 3]
    best = torch.where(wheel, torch.full_like(best, 4.0), best)
    for r in range(9):
        win = pres[..., r: r + 5].all(-1)
        best = torch.where(win, torch.full_like(best, float(r + 5)), best)
    return best


def _shift(comps) -> torch.Tensor:
    """Pack up to 5 components, first one most significant, into one float (exact below 2**24)."""
    out = 0.0
    for i in range(5):
        c = comps[i] if i < len(comps) else 0.0
        out = out + c * float(_B ** (4 - i))
    return out


def hand_scores(cards: torch.Tensor) -> torch.Tensor:
    """cards (..., 7) int card indices (rank * 4 + suit) -> (...) float32 score; higher is better."""
    dev = cards.device
    rank = torch.div(cards, 4, rounding_mode="floor")
    suit = cards % 4
    ar13 = torch.arange(13, device=dev)
    ar4 = torch.arange(4, device=dev)
    roh = rank.unsqueeze(-1) == ar13                                    # (..., 7, 13)
    rc = roh.sum(-2)                                                    # (..., 13) counts
    pres = rc > 0
    sc = (suit.unsqueeze(-1) == ar4).sum(-2)                            # (..., 4)
    flush = sc.max(-1).values >= 5
    fsuit = sc.argmax(-1)                                               # (...)
    in_fs = suit == fsuit.unsqueeze(-1)                                 # (..., 7)
    pres_f = (roh & in_fs.unsqueeze(-1)).any(-2)                        # (..., 13) ranks of the flush suit
    ar1 = torch.arange(1, 14, device=dev, dtype=torch.float32)

    # high card, pair, two pair, trips
    hc = _shift(_top(pres, 5))
    p1 = _top(rc == 2, 1)[0]
    pair_k = _top(pres & (rc == 1), 3)
    pair = 1 * _B ** 5 + _shift([p1] + pair_k)
    tp1, tp2 = _top(rc == 2, 2)
    kick_mask = pres & (ar1 != tp1.unsqueeze(-1)) & (ar1 != tp2.unsqueeze(-1))
    two_pair = 2 * _B ** 5 + _shift([tp1, tp2, _top(kick_mask, 1)[0]])
    t1 = _top(rc == 3, 1)[0]
    trips = 3 * _B ** 5 + _shift([t1] + _top(pres & (rc == 1), 2))
    sh = _straight_high(pres)
    straight = 4 * _B ** 5 + _shift([sh])
    flush_s = 5 * _B ** 5 + _shift(_top(pres_f, 5))
    fh_pair = _top(((rc >= 2) & (ar1 != t1.unsqueeze(-1))), 1)[0]
    full = 6 * _B ** 5 + _shift([t1, fh_pair])
    q = _top(rc == 4, 1)[0]
    quads = 7 * _B ** 5 + _shift([q] + _top(pres & (rc != 4), 1))
    sfh = _straight_high(pres_f)
    sflush = 8 * _B ** 5 + _shift([sfh])

    n_pairs = (rc == 2).sum(-1)
    n_ge2 = (rc >= 2).sum(-1)
    s = hc
    s = torch.where(n_pairs >= 1, pair, s)
    s = torch.where(n_pairs >= 2, two_pair, s)
    s = torch.where((rc == 3).any(-1), trips, s)
    s = torch.where(sh > 0, straight, s)
    s = torch.where(flush, flush_s, s)
    s = torch.where((rc == 3).any(-1) & (n_ge2 >= 2), full, s)
    s = torch.where((rc == 4).any(-1), quads, s)
    s = torch.where(flush & (sfh > 0), sflush, s)
    return s


def _tables():
    hi, lo = zip(*(index_to_cards(i) for i in range(NUM_COMBOS)))
    hi, lo = torch.tensor(hi), torch.tensor(lo)
    holes = torch.stack([hi, lo], 1)                                    # (1326, 2)
    cm = torch.zeros(NUM_COMBOS, 52)
    cm[torch.arange(NUM_COMBOS), hi] = 1
    cm[torch.arange(NUM_COMBOS), lo] = 1
    share = (cm @ cm.T) > 0                                             # (1326, 1326), includes self
    sh_idx = torch.stack([share[i].nonzero().squeeze(1) for i in range(NUM_COMBOS)])  # (1326, 101)
    return holes, cm, sh_idx


class HandFeatures(nn.Module):
    """x (n, 52 + n_scalar + 2 * 1326) -> (n, N_HAND_FEATURES * 1326)."""

    def __init__(self, n_scalar: int):
        super().__init__()
        holes, cm, sh_idx = _tables()
        self.n_scalar = n_scalar
        self.register_buffer("holes", holes, persistent=False)
        self.register_buffer("cm", cm, persistent=False)
        self.register_buffer("sh_idx", sh_idx, persistent=False)

    # spots per block: the pairwise comparison below is (chunk, 1326, 1326) floats (7 MB per spot)
    CHUNK_GPU, CHUNK_CPU = 16, 4

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Blocks bound the peak memory. Tracing for export keeps one block (the batch dimension stays dynamic).
        chunk = self.CHUNK_GPU if x.is_cuda else self.CHUNK_CPU
        if x.shape[0] > chunk and not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            return torch.cat([self._block(c) for c in x.split(chunk)], 0)
        return self._block(x)

    def _block(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        bm = x[:, :52]
        w = x[:, 52 + self.n_scalar:].reshape(n, 2, NUM_COMBOS)
        board = torch.topk(bm, 5, dim=-1).indices                              # (n, 5)
        valid = ((bm @ self.cm.T) < 0.5).to(x.dtype)                           # (n, 1326)
        hands = torch.cat([self.holes.unsqueeze(0).expand(n, -1, -1),
                           board.unsqueeze(1).expand(-1, NUM_COMBOS, -1)], -1)  # (n, 1326, 7)
        s = hand_scores(hands)                                                  # (n, 1326)
        wv = w * valid.unsqueeze(1)
        cols = torch.stack([wv[:, 0], wv[:, 1], valid], 2)                      # (n, 1326, 3)
        sign = (s.unsqueeze(2) > s.unsqueeze(1)).to(x.dtype) - (s.unsqueeze(2) < s.unsqueeze(1)).to(x.dtype)
        total = torch.bmm(sign, cols)                                           # (n, 1326, 3)
        # combos sharing a card with i (itself included): weights and sign-weighted weights
        idx = self.sh_idx.unsqueeze(0).expand(n, -1, -1)                        # (n, 1326, 101)
        s_sh = torch.gather(s.unsqueeze(1).expand(-1, NUM_COMBOS, -1), 2, idx)
        sign_sh = (s.unsqueeze(2) > s_sh).to(x.dtype) - (s.unsqueeze(2) < s_sh).to(x.dtype)
        feats = []
        n_valid = valid.sum(1, keepdim=True).clamp_min(1.0)
        feats.append(0.5 + 0.5 * total[:, :, 2] / n_valid)
        blk = []
        for r in range(2):
            wr = wv[:, r]
            w_sh = torch.gather(wr.unsqueeze(1).expand(-1, NUM_COMBOS, -1), 2, idx)   # (n, 1326, 101)
            den = wr.sum(1, keepdim=True) - w_sh.sum(2)
            num = total[:, :, r] - (sign_sh * w_sh).sum(2)
            eq = torch.where(den > 1e-6, 0.5 + 0.5 * num / den.clamp_min(1e-6), torch.full_like(num, 0.5))
            feats.append(eq)
            blk.append(w_sh.sum(2) / wr.sum(1, keepdim=True).clamp_min(1e-6))
        feats += blk
        out = torch.stack(feats, 1).clamp(0.0, 1.0) * valid.unsqueeze(1)                       # (n, 5, 1326)
        return out.reshape(n, -1)
