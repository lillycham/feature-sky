"""Record SAE activations for a few prompts, token by token.

For each prompt the model writes a continuation, then the whole text is run once
and every layer's SAE encodes the residual stream. Output: web/data/traces.json

    python export/trace.py
"""
import json
from pathlib import Path

import torch

from sae_lib import EOT_ID, load_model, load_sae, load_tokeniser, residual_stack

OUT = Path(__file__).resolve().parent.parent / "web/data/traces.json"
PROMPTS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside with her dog.",
    "Tom wanted to share his toys with his friend Sam, but",
    "The sun was hot. Ben and Mia went to the beach and",
    "\"Hi!\" said the little bird. \"Do you want to be my friend?\"",
    "One day, a big wind came and blew the kite away. Sue was sad.",
]
NEW_TOKENS = 48
LAYERS = 6


@torch.no_grad()
def continue_text(model, ids, n, temperature=0.8):
    for _ in range(n):
        logits = model(torch.tensor([ids[-model.block:]]), last_only=True)[0, -1]
        nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).item()
        if nxt == EOT_ID:
            break
        ids.append(nxt)
    return ids


def main():
    torch.manual_seed(0)
    model, tok = load_model(), load_tokeniser()
    saes = [load_sae(l) for l in range(LAYERS)]
    traces = []
    for prompt in PROMPTS:
        # Start with <|endoftext|>, as every story does in training: position 0 is
        # an outlier the SAEs never saw, so it is a sink we do not show.
        ids = [EOT_ID] + tok.encode(prompt)
        n_prompt = len(ids) - 1
        ids = continue_text(model, ids, NEW_TOKENS)
        resid, logits = residual_stack(model, torch.tensor([ids]))
        probs = torch.softmax(logits[0], -1)
        tokens = []
        for t in range(1, len(ids)):
            layers = []
            for l, sae in enumerate(saes):
                vals, idx = sae.encode(resid[l][0, t])
                keep = vals > 0
                layers.append([idx[keep].tolist(), [round(v, 3) for v in vals[keep].tolist()]])
            p, top = probs[t].topk(5)
            tokens.append({
                "text": tok.decode([ids[t]]),
                "next": [[tok.decode([i]), round(q, 3)] for i, q in zip(top.tolist(), p.tolist())],
                "acts": layers,
            })
        traces.append({"prompt": prompt, "n_prompt": n_prompt, "tokens": tokens})
        print(f"{len(tokens):3d} tokens: {tok.decode(ids[1:])!r}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(traces, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
