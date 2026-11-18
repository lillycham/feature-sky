# Feature Sky (prototype)

A planetarium for SAE features. Each of tiny-lm's six residual-stream SAEs
(stories_gpt_384w6l_full, 6,144 TopK features, k=32) is a galaxy: one star per
decoder direction, laid out by 3-D UMAP (cosine). Layers sit one after another
along the flight axis. Playing a prompt lights the stars that fire on each
token, and a path through each layer's activation-weighted centroid shows where
the token "is" as it moves through the model.

## Rebuild the data

`web/data/` is not in git. The scripts rebuild it from tiny-lm's checkpoints,
inside the flake's dev shell (torch, numpy, umap-learn):

    nix develop -c python export/layout.py     # star positions, labels, top contexts (~2 min)
    nix develop -c python export/trace.py      # activations for the prompts
    nix develop -c python export/threads.py    # cross-layer threads, co-firing on 500k tokens (a few min)

Set `TINY_LM` if the repo is somewhere other than /Volumes/Ext/tiny-lm.

## View

Serve `web/` over HTTP (it fetches JSON), e.g. `python -m http.server 8790 --directory web`.

- space play/pause, ←/→ step, F follow token, T cycle threads, Esc clear selection
- / or ⌘K opens the command bar: `L4 #6109` (or `l4 6109`) flies to a feature,
  `L4` to a layer, `#6109` lists that index in every layer, any other text
  searches the feature labels
- click a star or a row in "Brightest now" to see its top contexts; the transcript
  then shades each token by that feature's activation

## Notes

- Position 0 is `<|endoftext|>` and is hidden; the SAEs never trained on it.
- Brightness is activation / the feature's peak activation in 500k tokens.
- About a third of features have their nearest decoder direction in the next
  layer at the same index (chance is 1/6144), probably because every layer's SAE
  started from the same seeded init. So feature IDs are roughly comparable
  across layers.
- Threads (`export/threads.py`) are mutual nearest neighbours by decoder cosine
  (cos ≥ 0.5) between adjacent layers, about 2–3k per layer pair, half of them
  same-index. Each also has a co-firing score (Jaccard on 8k held-out tokens).
  The viewer weights threads by co-firing and drops any with an end firing on
  < 0.01% of tokens: the highest-cosine matches in L1–L3 are mostly near-dead
  features that never left the shared init, and they never co-fire.
