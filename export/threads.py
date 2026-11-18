"""Link each feature to its continuation in the next layer.

A thread joins feature i in layer L to feature j in layer L+1 when they are
mutual nearest neighbours by decoder cosine and the cosine is at least MIN_COS.
Each link also gets a co-firing score on held-out text: of the tokens where
either end fires, the share where both do (Jaccard). Cosine says the directions
match; co-firing says they fire on the same tokens.

Co-firing is counted batch by batch, keeping only the running counts for the
linked pairs, so memory does not grow with the number of tokens.

Writes web/data/threads.json: per layer pair, [i, j, cos, jaccard] rows.

    python export/threads.py                      # 500k held-out tokens
    python export/threads.py --tokens 8000        # a quick look
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from sae_lib import load_model, load_sae, residual_stack

OUT = Path(__file__).resolve().parent.parent / "web/data/threads.json"
LAYERS, MIN_COS = 6, 0.5
B, T = 32, 256          # the model's full context; position 0 is dropped, so 8,160 tokens per batch


def find_links(saes):
    """Per layer pair: (i, j, cos) tensors for mutual nearest neighbours with cos >= MIN_COS."""
    dirs = [(s.dec.weight.T / s.dec.weight.T.norm(dim=1, keepdim=True)).detach() for s in saes]
    links = []
    for l in range(LAYERS - 1):
        S = dirs[l] @ dirs[l + 1].T
        cos, fwd = S.max(1)
        bwd = S.argmax(0)
        i = torch.nonzero((bwd[fwd] == torch.arange(len(fwd))) & (cos >= MIN_COS)).squeeze(1)
        links.append((i, fwd[i], cos[i]))
    return links


@torch.no_grad()
def cofiring(model, saes, links, tokens, n_tokens, seed=3):
    """Jaccard of each link's two features over n_tokens held-out tokens."""
    rng = np.random.default_rng(seed)
    both = [torch.zeros(len(i)) for i, _, _ in links]
    either = [torch.zeros(len(i)) for i, _, _ in links]
    M = saes[0].enc.out_features
    seen, t0 = 0, time.time()
    while seen < n_tokens:
        starts = rng.integers(0, len(tokens) - T, size=B)
        X = torch.from_numpy(np.stack([tokens[s:s + T].astype(np.int64) for s in starts]))
        resid, _ = residual_stack(model, X)
        fired = []
        for l, sae in enumerate(saes):
            x = resid[l][:, 1:].reshape(-1, resid[l].shape[-1])
            vals, idx = sae.encode(x)
            m = torch.zeros(len(x), M, dtype=torch.bool)
            m.scatter_(1, idx, vals > 0)
            fired.append(m)
        for l, (i, j, _) in enumerate(links):
            a, b = fired[l][:, i], fired[l + 1][:, j]
            both[l] += (a & b).sum(0)
            either[l] += (a | b).sum(0)
        seen += len(fired[0])
        print(f"\r{seen:,} / {n_tokens:,} tokens, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    return [torch.where(e > 0, b / e.clamp(min=1), torch.zeros_like(e)) for b, e in zip(both, either)], seen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokens", type=int, default=500_000, help="held-out tokens for co-firing (default 500k)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch (default 4)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    model = load_model()
    saes = [load_sae(l) for l in range(LAYERS)]
    links = find_links(saes)
    jac, seen = cofiring(model, saes, links, np.load("data/tinystories_val.npy", mmap_mode="r"), args.tokens)
    print(f"co-firing measured on {seen:,} tokens")
    out = []
    for l, ((i, j, cos), q) in enumerate(zip(links, jac)):
        out.append([[int(x), int(y), round(float(c), 3), round(float(z), 3)] for x, y, c, z in zip(i, j, cos, q)])
        print(f"L{l}->L{l + 1}: {len(i)} threads ({(i == j).float().mean():.0%} same index), "
              f"median cos {cos.median():.2f}, median co-firing {q.median():.2f}")
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
