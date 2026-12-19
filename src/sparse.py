"""Sparse FFN execution modes for Glimmer's SwiGLU MLP.

Every text-layer MLP gets a patched forward that reads a shared SparseCtl:

  dense    original computation
  oracle   keep the top-k neurons by |act| per token (quality upper bound, needs the full FFN)
  router   keep the neurons of the experts a per-layer router selects (+ always-on shared group)

Masking modes compute the full FFN and zero the rest: they measure quality, not speed.
`gather` (router selection, compute only the selected rows) is the speed path.
`apply_from` restricts sparsity to token positions >= that index in the current forward, so a
prompt can be prefilled densely and only drafted positions run sparse.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SparseCtl:
    mode: str = "dense"  # dense | oracle | router | gather | static | static_router
    static: dict = field(default_factory=dict)  # static modes: layer -> bool[I] neurons resident on the GPU
    keep_frac: float = 1.0  # oracle: fraction of neurons kept
    top_experts: int = 0  # router/gather: experts selected per token (on top of shared)
    apply_from: int = 0
    layers: set | None = None  # layer indices to sparsify (None = all)
    stats: dict = field(default_factory=dict)


class LayerRouting(nn.Module):
    """Per-layer routing state: expert id of each (permuted) neuron, shared neurons, linear router."""

    def __init__(self, hidden: int, n_inter: int, n_experts: int):
        super().__init__()
        self.n_experts = n_experts
        self.router = nn.Linear(hidden, n_experts, bias=True)
        self.register_buffer("expert_of", torch.zeros(n_inter, dtype=torch.long))
        self.register_buffer("shared", torch.zeros(n_inter, dtype=torch.bool))
        self.register_buffer("starts", torch.zeros(n_experts + 1, dtype=torch.long))  # contiguous after permute


def hot_masks(stats: dict, keep, rank_by: str = "top20_freq", device="cuda") -> dict:
    """GPU-resident neuron sets: per layer, the top `keep` fraction of neurons by activation frequency.
    keep: float (same for all layers) or list of per-layer floats (0 = FFN skipped, 1 = whole FFN)."""
    score = stats[rank_by]
    n_l, I = score.shape
    keeps = [keep] * n_l if isinstance(keep, (int, float)) else list(keep)
    out = {}
    for li in range(n_l):
        m = torch.zeros(I, dtype=torch.bool)
        k = int(round(keeps[li] * I))
        if k:
            m[score[li].argsort(descending=True)[:k]] = True
        out[li] = m.to(device)
    return out


def load_routing(path, model, device="cuda", permute=False):
    """Return the per-layer routing modules saved by build_routing.py.

    Default (permute=False): weights stay in their original order and expert/shared maps are translated
    back to original neuron indices, so dense execution is bit-identical to the shipped model.
    (Reordering is function-preserving in exact arithmetic but changes bf16 summation order in down_proj,
    which flips greedy argmax at near-ties.) permute=True reorders weights for contiguous experts.
    """
    blob = torch.load(path)
    mlps = [layer.mlp for layer in model.model.language_model.layers]
    routing = []
    for mlp, perm, sd in zip(mlps, blob["perm"], blob["routing"]):
        r = LayerRouting(mlp.gate_proj.in_features, mlp.gate_proj.out_features, blob["experts"])
        r.load_state_dict(sd)
        if permute:
            permute_mlp(mlp, perm)
        else:
            eo, sh = r.expert_of.clone(), r.shared.clone()
            r.expert_of[perm] = eo
            r.shared[perm] = sh
        # original-index neuron ids per expert (equal sizes) and of the shared group, for the gather kernel
        r.expert_rows = torch.stack([(r.expert_of == e) & ~r.shared for e in range(r.n_experts)]).nonzero()[:, 1].view(r.n_experts, -1)
        r.shared_idx = r.shared.nonzero().squeeze(-1)
        routing.append(r.to(device))
        r.expert_rows, r.shared_idx = r.expert_rows.to(device), r.shared_idx.to(device)
    return routing


def prepare_gather(model):
    """Contiguous transposed copy of each down_proj weight for the row-gather kernel (+13.8 GB for Glimmer 30B)."""
    for layer in model.model.language_model.layers:
        layer.mlp._wdt = layer.mlp.down_proj.weight.T.contiguous()


def _mask_from_experts(r: LayerRouting, x: torch.Tensor, k: int) -> torch.Tensor:
    logits = r.router(x.to(r.router.weight.dtype))
    sel = torch.zeros_like(logits, dtype=torch.bool)
    sel.scatter_(-1, logits.topk(k, dim=-1).indices, True)
    return sel[..., r.expert_of] | r.shared  # [B,T,I]


def patch(model, ctl: SparseCtl, routing: list[LayerRouting] | None = None):
    layers = model.model.language_model.layers
    for li, layer in enumerate(layers):
        mlp = layer.mlp
        mlp._ctl, mlp._li = ctl, li
        mlp._routing = routing[li] if routing is not None else None
        mlp.forward = MethodType(_forward, mlp)
    return ctl


def _forward(self, x):
    ctl: SparseCtl = self._ctl
    active = ctl.mode != "dense" and (ctl.layers is None or self._li in ctl.layers)
    if active and ctl.mode == "gather":
        return _gather_forward(self, x, ctl)
    h = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
    if not active:
        return self.down_proj(h)
    if ctl.mode == "oracle":
        k = max(1, int(round(ctl.keep_frac * h.shape[-1])))
        idx = h.abs().topk(k, dim=-1).indices
        mask = torch.zeros_like(h, dtype=torch.bool).scatter_(-1, idx, True)
    elif ctl.mode == "router":
        mask = _mask_from_experts(self._routing, x, ctl.top_experts)
    elif ctl.mode == "static":
        mask = ctl.static[self._li].expand_as(h).clone()
    elif ctl.mode == "static_router":
        mask = ctl.static[self._li] | _mask_from_experts(self._routing, x, ctl.top_experts)
    else:
        raise ValueError(ctl.mode)
    if ctl.apply_from > 0:
        mask[:, : ctl.apply_from] = True
    if ctl.stats.get("track"):
        ctl.stats.setdefault(self._li, []).append(mask[:, ctl.apply_from:].float().mean().item())
    return self.down_proj(h * mask)


def _gather_forward(self, x, ctl: SparseCtl):
    """Speed path for decode, batch 1: compute only the selected experts' neurons.

    T == 1 (drafting): Triton row-gather kernel, fixed-size index, no host sync.
    T > 1: union of the selections over the T positions, computed with index_select (fallback).
    """
    r: LayerRouting = self._routing
    if x.shape[0] == 1 and x.shape[1] == 1 and hasattr(self, "_wdt"):
        from sparse_kernels import sparse_swiglu

        sel = r.router(x[0, 0].to(r.router.weight.dtype)).topk(ctl.top_experts).indices
        idx = torch.cat([r.shared_idx, r.expert_rows[sel].flatten()])
        return sparse_swiglu(x[0, 0], self.gate_proj.weight, self.up_proj.weight, self._wdt, idx).view_as(x)
    logits = r.router(x.to(r.router.weight.dtype))  # [B,T,E]
    chosen = torch.zeros(r.n_experts, dtype=torch.bool, device=x.device)
    chosen[logits.topk(ctl.top_experts, dim=-1).indices.flatten()] = True
    neuron = chosen[r.expert_of] | r.shared
    idx = neuron.nonzero().squeeze(-1)
    wg = self.gate_proj.weight.index_select(0, idx)
    wu = self.up_proj.weight.index_select(0, idx)
    wd = self.down_proj.weight.index_select(1, idx)
    h = self.act_fn(F.linear(x, wg)) * F.linear(x, wu)
    return F.linear(h, wd)


@torch.no_grad()
def permute_mlp(mlp, perm: torch.Tensor):
    """Reorder neurons so experts are contiguous. Function-preserving: gate/up rows and down columns move together."""
    perm = perm.to(mlp.gate_proj.weight.device)
    mlp.gate_proj.weight.copy_(mlp.gate_proj.weight[perm])
    mlp.up_proj.weight.copy_(mlp.up_proj.weight[perm])
    mlp.down_proj.weight.copy_(mlp.down_proj.weight[:, perm])
