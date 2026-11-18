"""Lay out every SAE feature as a star: a 3-D UMAP of the decoder directions, per layer.

Layers are chained: layer L's UMAP starts from the position of each feature's
nearest decoder direction in layer L-1, so related features stay in roughly the
same part of the sky as you fly from one layer to the next.

Writes web/data/layout.json (positions, firing rates, labels) and
web/data/features_L{n}.json (top contexts, for the hover card).

    python export/layout.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import umap

from sae_lib import SAE_DIR, sae_path

OUT = Path(__file__).resolve().parent.parent / "web/data"
LAYERS = 6
N_EXAMPLES = 4


def decoder_dirs(layer):
    saved = torch.load(sae_path(layer), map_location="cpu")
    d = saved["weights"]["dec.weight"].T.numpy()            # (M, C), unit rows
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def normalise(pos):
    """Centre, and scale so 95% of stars are within radius 1."""
    pos = pos - np.median(pos, axis=0)
    return pos / np.percentile(np.linalg.norm(pos, axis=1), 95)


def trim(ex):
    act, left, tok, right = ex
    return [round(act, 2), left[-60:], tok, right[:30]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    layers, prev_dirs, prev_raw = [], None, None
    for l in range(LAYERS):
        t = time.time()
        dirs = decoder_dirs(l)
        if prev_dirs is None:
            init = "spectral"
        else:
            nearest = (dirs @ prev_dirs.T).argmax(1)
            init = prev_raw[nearest] + np.random.default_rng(l).normal(0, 0.05, (len(dirs), 3))
        reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.15, metric="cosine",
                            init=init, random_state=l, n_epochs=300 if l else 500)
        raw = reducer.fit_transform(dirs)
        prev_dirs, prev_raw = dirs, raw
        pos = normalise(raw)

        stem = sae_path(l).stem
        ex = json.loads((SAE_DIR / f"{stem}.examples.json").read_text())
        labels_file = SAE_DIR / f"{stem}.labels.json"
        labels = json.loads(labels_file.read_text()) if labels_file.exists() else {}
        seen = ex["seen"]
        rate = [c / seen for c in ex["counts"]]
        peak = [f[0][0] if f else 0.0 for f in ex["features"]]
        layers.append({
            "pos": [round(float(v), 4) for v in pos.ravel()],
            "rate": [round(r, 6) for r in rate],
            "peak": [round(p, 3) for p in peak],
            "labels": labels,
        })
        (OUT / f"features_L{l}.json").write_text(json.dumps(
            [[trim(e) for e in f[:N_EXAMPLES]] for f in ex["features"]],
            ensure_ascii=False, separators=(",", ":")))
        print(f"layer {l}: {len(dirs)} features, {len(labels)} labelled, {time.time() - t:.0f}s", flush=True)

    (OUT / "layout.json").write_text(json.dumps({"layers": layers}, separators=(",", ":")))
    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
