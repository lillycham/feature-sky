"""Link each feature to its continuation in the next selected layer.

A thread joins feature i in layer a to feature j in the next selected layer b when
they are mutual nearest neighbours by decoder cosine and the cosine is at least
--min-cos. Each link also gets a co-firing score on held-out text: of the tokens
where either end fires, the share where both do (Jaccard).

Co-firing is counted batch by batch, keeping only the running counts for the
linked pairs, so memory does not grow with the number of tokens.

Writes web/data/threads.json: per adjacent layer pair, [i, j, cos, jaccard] rows.

    python export/threads.py                      # 500k held-out tokens (tiny-lm)
    python export/threads.py --tokens 8000        # a quick look
    python export/threads.py --model gpt2 --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \\
        --sae-template 'blocks.{layer}.hook_resid_post' --layers 0,3,6,9,11 \\
        --corpus corpus.txt --tokens 50000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from sae_lib import (
    TinyLMBackend,
    add_model_args,
    backend_from_args,
    load_token_corpus,
)


def find_links(saes, min_cos: float):
    """Per adjacent layer pair: (i, j, cos) tensors for mutual nearest neighbours with cos >= min_cos."""
    dirs = [torch.from_numpy(s.decoder_dirs()) for s in saes]
    links = []
    for slot in range(len(saes) - 1):
        S = dirs[slot] @ dirs[slot + 1].T
        cos, fwd = S.max(1)
        bwd = S.argmax(0)
        i = torch.nonzero((bwd[fwd] == torch.arange(len(fwd))) & (cos >= min_cos)).squeeze(1)
        links.append((i, fwd[i], cos[i]))
    return links


@torch.no_grad()
def cofiring(backend, layer_indices, saes, links, tokens, n_tokens: int, batch_size: int, seq_len: int, seed: int = 3):
    """Jaccard of each link's two features over n_tokens held-out tokens."""
    if len(tokens) < seq_len:
        raise ValueError(f"Corpus has {len(tokens)} tokens, fewer than --seq-len {seq_len}")
    rng = np.random.default_rng(seed)
    both = [torch.zeros(len(i), dtype=torch.float64) for i, _, _ in links]
    either = [torch.zeros(len(i), dtype=torch.float64) for i, _, _ in links]
    skip = 1 if backend.skip_first else 0
    seen, t0 = 0, time.time()
    max_start = max(1, len(tokens) - seq_len)

    while seen < n_tokens:
        starts = rng.integers(0, max_start, size=batch_size)
        X = torch.from_numpy(np.stack([tokens[s:s + seq_len].astype(np.int64) for s in starts]))
        resid, _ = backend.residual_stack(X, layer_indices)
        fired = []
        for slot, sae in enumerate(saes):
            x = resid[slot][:, skip:].reshape(-1, resid[slot].shape[-1])
            vals, idx = sae.encode(x)
            vals_cpu = vals.cpu()
            idx_cpu = idx.cpu()
            m = torch.zeros(len(x), sae.d_sae, dtype=torch.bool)
            m.scatter_(1, idx_cpu, vals_cpu > 0)
            fired.append(m)
        for slot, (i, j, _) in enumerate(links):
            a, b = fired[slot][:, i], fired[slot + 1][:, j]
            both[slot] += (a & b).sum(0)
            either[slot] += (a | b).sum(0)
        seen += len(fired[0])
        print(f"\r{seen:,} / {n_tokens:,} tokens, {time.time() - t0:.0f}s", end="", flush=True)
    print()
    return [torch.where(e > 0, b / e.clamp(min=1), torch.zeros_like(e)).float() for b, e in zip(both, either)], seen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    parser.add_argument("--tokens", type=int, default=500_000, help="held-out tokens for co-firing (default: 500k)")
    parser.add_argument("--min-cos", type=float, default=0.5, help="minimum decoder cosine for a thread (default: 0.5)")
    parser.add_argument("--corpus", default=None, help="token corpus (.npy, .txt, or .jsonl) for co-firing")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size (default: 32 for tiny-lm, 8 for HF)")
    parser.add_argument("--seq-len", type=int, default=256, help="sequence length per chunk (default: 256)")
    parser.add_argument("--no-cofiring", action="store_true",
                        help="skip co-firing pass and use decoder cosine as weight")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch (default: 4)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    backend, layer_indices, out_dir = backend_from_args(args)
    saes = [backend.load_sae(l) for l in layer_indices]
    links = find_links(saes, args.min_cos)

    if len(links) == 0:
        out_rows = []
    elif args.no_cofiring:
        print("skipping co-firing pass; using decoder cosine as proxy weight")
        jac = [cos for _, _, cos in links]
        out_rows = []
        for slot, ((i, j, cos), q) in enumerate(zip(links, jac)):
            la, lb = layer_indices[slot], layer_indices[slot + 1]
            out_rows.append([[int(x), int(y), round(float(c), 3), round(float(z), 3)] for x, y, c, z in zip(i, j, cos, q)])
            med_cos = float(cos.median()) if len(cos) else 0.0
            print(f"L{la}->L{lb}: {len(i)} threads, median cos {med_cos:.2f}")
    else:
        if args.corpus:
            corpus_path = args.corpus
        elif isinstance(backend, TinyLMBackend):
            _ = backend.model  # ensures chdir(TINY_LM)
            corpus_path = "data/tinystories_val.npy"
        else:
            raise ValueError("--corpus is required for co-firing with HF models (or pass --no-cofiring)")

        tokens = load_token_corpus(corpus_path, backend)
        batch_size = args.batch_size if args.batch_size is not None else (32 if isinstance(backend, TinyLMBackend) else 8)
        seq_len = min(args.seq_len, backend.max_context)
        jac, seen = cofiring(backend, layer_indices, saes, links, tokens, args.tokens, batch_size, seq_len)
        print(f"co-firing measured on {seen:,} tokens")
        out_rows = []
        for slot, ((i, j, cos), q) in enumerate(zip(links, jac)):
            la, lb = layer_indices[slot], layer_indices[slot + 1]
            out_rows.append([[int(x), int(y), round(float(c), 3), round(float(z), 3)] for x, y, c, z in zip(i, j, cos, q)])
            same_idx = (i == j).float().mean().item() if len(i) else 0.0
            med_cos = float(cos.median()) if len(cos) else 0.0
            med_q = float(q.median()) if len(q) else 0.0
            print(f"L{la}->L{lb}: {len(i)} threads ({same_idx:.0%} same index), "
                  f"median cos {med_cos:.2f}, median co-firing {med_q:.2f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "threads.json"
    out_file.write_text(json.dumps(out_rows, separators=(",", ":")))
    print(f"wrote {out_file} ({out_file.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
