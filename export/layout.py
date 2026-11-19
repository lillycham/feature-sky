"""Lay out every SAE feature as a star: a 3-D UMAP of the decoder directions, per layer.

Layers are chained: each layer's UMAP starts from the position of each feature's
nearest decoder direction in the previous selected layer, so related features stay
in roughly the same part of the sky as you fly from one layer to the next.

Writes web/data/layout.json (positions, firing rates, labels, layer_indices) and
web/data/features_L{layer}.json (top contexts, for the hover card).

    python export/layout.py
    python export/layout.py --model gpt2 --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \\
        --sae-template 'blocks.{layer}.hook_resid_post' --layers 0,3,6,9,11
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
import umap

from sae_lib import add_model_args, backend_from_args

N_EXAMPLES = 4


def normalise(pos: np.ndarray) -> np.ndarray:
    """Centre, and scale so 95% of stars are within radius 1."""
    pos = pos - np.median(pos, axis=0)
    scale = np.percentile(np.linalg.norm(pos, axis=1), 95)
    return pos / max(float(scale), 1e-8)


def trim(ex):
    act, left, tok, right = ex
    return [round(float(act), 2), left[-60:], tok, right[:30]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    parser.add_argument("--examples", type=int, default=N_EXAMPLES, help="top contexts kept per feature (default: 4)")
    args = parser.parse_args()

    backend, layer_indices, out_dir = backend_from_args(args)
    out_dir.mkdir(parents=True, exist_ok=True)

    layers_out, prev_dirs, prev_raw = [], None, None
    sae_widths, sae_types = set(), set()

    for slot, l in enumerate(layer_indices):
        t = time.time()
        sae = backend.load_sae(l)
        sae_widths.add(sae.d_sae)
        sae_types.add(sae.sae_type)
        dirs = sae.decoder_dirs()  # (M, C), unit rows

        if prev_dirs is None or prev_dirs.shape[1] != dirs.shape[1]:
            init = "spectral"
        else:
            nearest = (dirs @ prev_dirs.T).argmax(1)
            init = prev_raw[nearest] + np.random.default_rng(l).normal(0, 0.05, (len(dirs), 3))

        reducer = umap.UMAP(
            n_components=3,
            n_neighbors=15,
            min_dist=0.15,
            metric="cosine",
            init=init,
            random_state=l,
            n_epochs=300 if slot else 500,
        )
        raw = reducer.fit_transform(dirs)
        prev_dirs, prev_raw = dirs, raw
        pos = normalise(raw)

        ex_path = backend.examples_path(l)
        if ex_path.exists():
            ex = json.loads(ex_path.read_text())
            seen = max(1, ex["seen"])
            rate = [c / seen for c in ex["counts"]]
            peak = [f[0][0] if f else 0.0 for f in ex["features"]]
            feat_examples = [[trim(e) for e in f[:args.examples]] for f in ex["features"]]
        else:
            print(f"  warning: {ex_path} not found; using empty rates/contexts (run export/examples.py to populate)",
                  file=sys.stderr)
            rate = [0.0] * len(dirs)
            peak = [0.0] * len(dirs)
            feat_examples = [[] for _ in range(len(dirs))]

        labels_path = backend.labels_path(l)
        labels = json.loads(labels_path.read_text()) if labels_path.exists() else {}

        layers_out.append({
            "layer": l,
            "pos": [round(float(v), 4) for v in pos.ravel()],
            "rate": [round(r, 6) for r in rate],
            "peak": [round(p, 3) for p in peak],
            "labels": labels,
        })
        (out_dir / f"features_L{l}.json").write_text(json.dumps(
            feat_examples, ensure_ascii=False, separators=(",", ":")
        ))
        print(f"L{l}: {len(dirs)} features, {len(labels)} labelled, {time.time() - t:.0f}s", flush=True)

    width_str = str(next(iter(sae_widths))) if len(sae_widths) == 1 else "var"
    type_str = next(iter(sae_types)) if len(sae_types) == 1 else "SAE"
    sae_summary = f"{len(layer_indices)}×{width_str} {type_str} SAE"

    (out_dir / "layout.json").write_text(json.dumps({
        "model": backend.name,
        "sae_summary": sae_summary,
        "layer_indices": layer_indices,
        "layers": layers_out,
    }, separators=(",", ":")))
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
