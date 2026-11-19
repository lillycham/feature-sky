# Feature Sky (prototype)

A planetarium for SAE features. Each of tiny-lm's six residual-stream SAEs
(stories_gpt_384w6l_full, 6,144 TopK features, k=32) is a galaxy: one star per
decoder direction, laid out by 3-D UMAP (cosine). Layers sit one after another
along the flight axis. Playing a prompt lights the stars that fire on each
token, and a path through each layer's activation-weighted centroid shows where
the token "is" as it moves through the model.

## Rebuild the data

`web/data/` is not in git. Inside the flake's dev shell (`torch`, `numpy`,
`umap-learn`, `transformers`, `safetensors`, `huggingface-hub`):

### tiny-lm (default)

    nix develop -c python export/layout.py     # star positions, labels, top contexts (~2 min)
    nix develop -c python export/trace.py      # activations for the prompts
    nix develop -c python export/threads.py    # cross-layer threads, co-firing on 500k tokens (a few min)

Set `TINY_LM` if the repo is somewhere other than `/Volumes/Ext/tiny-lm`.

### Hugging Face `transformers` models

Pass `--model <hf_id_or_path>`, `--sae-repo <hf_repo_or_dir>`, `--sae-template`,
and optionally `--layers` (e.g. `0,3,6,9,11` or `0-11:2`) to export a subset of
layers. Supports SAELens (`sae_weights.safetensors`), Gemma Scope (`params.npz`),
EleutherAI `sparsify` (`sae.safetensors`), and local `.pt` checkpoints.

    # Optional: collect firing rates and top contexts from a .txt / .jsonl / .npy corpus
    nix develop -c python export/examples.py --model gpt2 \
        --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \
        --sae-template 'blocks.{layer}.hook_resid_post' \
        --layers 0,3,6,9,11 --corpus corpus.txt --tokens 100000

    nix develop -c python export/layout.py --model gpt2 \
        --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \
        --sae-template 'blocks.{layer}.hook_resid_post' \
        --layers 0,3,6,9,11

    nix develop -c python export/trace.py --model gpt2 \
        --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \
        --sae-template 'blocks.{layer}.hook_resid_post' \
        --layers 0,3,6,9,11 --prompt "The capital of France is"

    nix develop -c python export/threads.py --model gpt2 \
        --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \
        --sae-template 'blocks.{layer}.hook_resid_post' \
        --layers 0,3,6,9,11 --corpus corpus.txt --tokens 50000

Add `--no-jacobians` to `trace.py` to skip Jacobian lenses on larger models, or
`--no-cofiring` to `threads.py` to weight threads by decoder cosine alone.

## View

Serve `web/` over HTTP (it fetches JSON), e.g. `python -m http.server 8790 --directory web`.

- space play/pause, ←/→ step, F follow token, T cycle threads, C toggle causal transcript shading, Esc clear selection
- / or ⌘K opens the command bar: `L4 #6109` (or `l4 6109`) flies to a feature,
  `L4` to a layer, `#6109` lists that index in every layer, any other text
  searches the feature labels
- click a star or a row in "Active features" to inspect it; the transcript shades
  each token by that feature's activation (`Act`), or press `C` (`Causal`) to
  shade earlier tokens by their signed causal push into the selected feature at
  the current token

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
