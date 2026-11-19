"""Collect per-feature firing rates, peaks, and top activating contexts for HF models.

Writes L{layer}.examples.json into --meta-dir (default: web/data/meta/) in the
format expected by export/layout.py.

    python export/examples.py --model gpt2 --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \\
        --sae-template 'blocks.{layer}.hook_resid_post' --layers 0,3,6,9,11 \\
        --corpus corpus.txt --tokens 100000
"""
from __future__ import annotations

import argparse
import heapq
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


@torch.no_grad()
def collect_examples(
    backend,
    layer_indices: list[int],
    saes,
    tokens: np.ndarray,
    n_tokens: int,
    batch_size: int,
    seq_len: int,
    n_examples: int = 8,
    ctx_left: int = 24,
    ctx_right: int = 12,
    seed: int = 7,
):
    if len(tokens) < seq_len:
        raise ValueError(f"Corpus has {len(tokens)} tokens, fewer than --seq-len {seq_len}")
    rng = np.random.default_rng(seed)
    skip = 1 if backend.skip_first else 0
    max_start = max(1, len(tokens) - seq_len)

    counts = [np.zeros(s.d_sae, dtype=np.int64) for s in saes]
    # Per layer, per feature: min-heap of (act, tie_breaker, start_offset, pos_in_chunk)
    heaps = [[[] for _ in range(s.d_sae)] for s in saes]
    seen = 0
    tie = 0
    t0 = time.time()

    while seen < n_tokens:
        starts = rng.integers(0, max_start, size=batch_size)
        X = torch.from_numpy(np.stack([tokens[s:s + seq_len].astype(np.int64) for s in starts]))
        resid, _ = backend.residual_stack(X, layer_indices)

        for slot, sae in enumerate(saes):
            x = resid[slot][:, skip:]  # (B, T - skip, C)
            vals, idx = sae.encode(x)
            vals_np = vals.cpu().numpy()
            idx_np = idx.cpu().numpy()
            layer_counts = counts[slot]
            layer_heaps = heaps[slot]

            B_sz, T_eff, K_sz = vals_np.shape
            for b in range(B_sz):
                s_off = int(starts[b])
                for t in range(T_eff):
                    tok_pos = t + skip
                    for j in range(K_sz):
                        v = float(vals_np[b, t, j])
                        if v <= 0.0:
                            continue
                        fid = int(idx_np[b, t, j])
                        layer_counts[fid] += 1
                        h = layer_heaps[fid]
                        if len(h) < n_examples:
                            tie += 1
                            heapq.heappush(h, (v, tie, s_off, tok_pos))
                        elif v > h[0][0]:
                            tie += 1
                            heapq.heapreplace(h, (v, tie, s_off, tok_pos))

        seen += batch_size * (seq_len - skip)
        print(f"\r{seen:,} / {n_tokens:,} tokens, {time.time() - t0:.0f}s", end="", flush=True)
    print()

    # Decode only the surviving top-N contexts
    results = []
    for slot, sae in enumerate(saes):
        feats = []
        for fid in range(sae.d_sae):
            entries = sorted(heaps[slot][fid], key=lambda e: -e[0])
            decoded = []
            for v, _, s_off, tok_pos in entries:
                abs_pos = s_off + tok_pos
                l_start = max(s_off + skip, abs_pos - ctx_left)
                r_end = min(s_off + seq_len, abs_pos + 1 + ctx_right)
                left_txt = backend.decode_tokens(tokens[l_start:abs_pos].tolist())
                tok_txt = backend.decode_token(int(tokens[abs_pos]))
                right_txt = backend.decode_tokens(tokens[abs_pos + 1:r_end].tolist())
                decoded.append([round(v, 3), left_txt[-80:], tok_txt, right_txt[:40]])
            feats.append(decoded)
        results.append({
            "seen": int(seen),
            "counts": counts[slot].tolist(),
            "features": feats,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    parser.add_argument("--corpus", required=True, help="token corpus (.npy, .txt, or .jsonl)")
    parser.add_argument("--tokens", type=int, default=100_000, help="tokens to scan (default: 100k)")
    parser.add_argument("--batch-size", type=int, default=None, help="batch size (default: 32 for tiny-lm, 8 for HF)")
    parser.add_argument("--seq-len", type=int, default=256, help="sequence length per chunk (default: 256)")
    parser.add_argument("--examples", type=int, default=8, help="top contexts kept per feature (default: 8)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for torch (default: 4)")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    backend, layer_indices, _ = backend_from_args(args)
    saes = [backend.load_sae(l) for l in layer_indices]
    tokens = load_token_corpus(args.corpus, backend)
    batch_size = args.batch_size if args.batch_size is not None else (32 if isinstance(backend, TinyLMBackend) else 8)
    seq_len = min(args.seq_len, backend.max_context)

    results = collect_examples(
        backend, layer_indices, saes, tokens,
        n_tokens=args.tokens,
        batch_size=batch_size,
        seq_len=seq_len,
        n_examples=args.examples,
    )
    for l, data in zip(layer_indices, results):
        out_path = backend.examples_path(l)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        alive = sum(1 for c in data["counts"] if c > 0)
        print(f"wrote {out_path} ({alive}/{len(data['counts'])} active features)")


if __name__ == "__main__":
    main()
