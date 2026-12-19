"""Days 3-4: virtual experts + linear routers, per layer, from the profiling sample.

  shared   top `--shared` fraction of neurons by top-20% frequency -> always active
  experts  remaining neurons -> E balanced clusters by k-means on co-activation patterns
           (each neuron = its normalized |activation| over the sampled tokens, random-projected to 256-d)
  perm     new order = [shared | expert 0 | expert 1 | ...]; applied to gate/up rows and down columns
  router   Linear(hidden -> E), trained with soft cross-entropy towards each token's per-expert
           activation mass; evaluated by recall of the oracle top-k experts on held-out tokens.

Output: results/routing_E{E}.pt  {perm: [L x I], routing: [LayerRouting], report}
"""
import argparse
import sys
from pathlib import Path

import faiss
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import glimmer as g  # noqa: E402
from sparse import LayerRouting  # noqa: E402


def balanced_kmeans(feats: np.ndarray, E: int, seed: int = 0) -> np.ndarray:
    n, d = feats.shape
    km = faiss.Kmeans(d, E, niter=25, seed=seed, spherical=True, verbose=False)
    km.train(feats)
    sims = feats @ km.centroids.T  # [n,E]
    cap = [n // E + (1 if e < n % E else 0) for e in range(E)]
    best = sims.max(1)
    order = np.argsort(-(best - np.sort(sims, 1)[:, -2]))  # most confident neurons first
    assign = -np.ones(n, dtype=np.int64)
    for i in order:
        for e in np.argsort(-sims[i]):
            if cap[e] > 0:
                assign[i] = e
                cap[e] -= 1
                break
    return assign


def build_layer(li, E, shared_frac, stats, proj, dev):
    blob = torch.load(g.DATA / "acts" / f"L{li:02d}.pt")
    a = blob["a"].to(dev).float().abs()  # [S,I]
    x = blob["x"].to(dev).float()  # [S,H]
    S, I = a.shape
    # equal-size experts (fixed gather size -> no host sync in decode); remainder goes to the shared group
    n_sh = I - E * ((I - int(shared_frac * I)) // E)
    shared_idx = stats["top20_freq"][li].argsort(descending=True)[:n_sh].to(dev)
    rest = torch.ones(I, dtype=torch.bool, device=dev)
    rest[shared_idx] = False
    rest_idx = rest.nonzero().squeeze(-1)

    pat = a[:, rest_idx].T  # [I_rest, S]
    pat = pat / pat.norm(dim=1, keepdim=True).clamp_min(1e-6)
    feats = F.normalize(pat @ proj[:S], dim=1).cpu().numpy().astype("float32")
    assign = torch.from_numpy(balanced_kmeans(feats, E, seed=li)).to(dev)

    order = torch.argsort(assign, stable=True)
    perm = torch.cat([shared_idx, rest_idx[order]])
    r = LayerRouting(x.shape[1], I, E).to(dev)
    r.expert_of[:n_sh] = 0  # shared neurons: always on via `shared`; expert id irrelevant
    r.expert_of[n_sh:] = assign[order]
    r.shared[:n_sh] = True
    counts = torch.bincount(assign, minlength=E)
    r.starts.copy_(torch.cat([torch.tensor([n_sh], device=dev), n_sh + counts.cumsum(0)]))

    # targets: per-token activation mass per expert (non-shared neurons, permuted order)
    ap = a[:, perm[n_sh:]]
    mass = torch.zeros(S, E, device=dev).index_add_(1, r.expert_of[n_sh:], ap)
    tgt = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
    n_tr = int(0.9 * S)
    gtr = torch.Generator(device="cpu").manual_seed(li)
    idx = torch.randperm(S, generator=gtr).to(dev)
    tr, te = idx[:n_tr], idx[n_tr:]
    xm, xs = x[tr].mean(0), x[tr].std(0).clamp_min(1e-4)
    lin = torch.nn.Linear(x.shape[1], E).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-4)
    xn = (x - xm) / xs
    for step in range(400):
        b = tr[torch.randint(0, n_tr, (4096,), device=dev)]
        loss = -(tgt[b] * F.log_softmax(lin(xn[b]), -1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    # fold normalization into the router weights
    with torch.no_grad():
        W = lin.weight / xs
        r.router.weight.copy_(W)
        r.router.bias.copy_(lin.bias - W @ xm)
        rep = {"layer": li, "shared": n_sh, "expert_size": int(counts.float().mean()), "loss": loss.item()}
        logits = r.router(x[te])
        for k in (E // 8, E // 4, E // 2):
            pred = logits.topk(k, -1).indices
            true = mass[te].topk(k, -1).indices
            hit = (pred.unsqueeze(-1) == true.unsqueeze(-2)).any(-1).float().mean().item()
            # fraction of the layer's (non-shared) activation mass covered by the routed experts
            cov = (mass[te].gather(1, pred).sum(1) / mass[te].sum(1)).mean().item()
            oracle = (mass[te].gather(1, true).sum(1) / mass[te].sum(1)).mean().item()
            rep[f"k{k}"] = {"recall": hit, "mass_cov": cov, "oracle_mass_cov": oracle}
    return perm.cpu(), r.cpu(), rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--shared", type=float, default=0.10)
    args = ap.parse_args()
    dev = "cuda"
    stats = torch.load(g.RESULTS / "act_stats.pt")
    n_layers = len(stats["mean_abs"])
    S = torch.load(g.DATA / "acts" / "L00.pt")["a"].shape[0]
    proj = torch.randn(S, 256, generator=torch.Generator().manual_seed(0)).to(dev) / 16
    perms, routs, reps = [], [], []
    for li in range(n_layers):
        p, r, rep = build_layer(li, args.experts, args.shared, stats, proj, dev)
        perms.append(p)
        routs.append(r)
        reps.append(rep)
        ks = [k for k in rep if k.startswith("k")]
        print(f"L{li:02d} " + "  ".join(f"{k}: recall {rep[k]['recall']:.2f} mass {rep[k]['mass_cov']:.2f}/{rep[k]['oracle_mass_cov']:.2f}" for k in ks), flush=True)
    torch.save({"perm": perms, "routing": [r.state_dict() for r in routs], "report": reps, "experts": args.experts, "shared": args.shared},
               g.RESULTS / f"routing_E{args.experts}.pt")


if __name__ == "__main__":
    main()
