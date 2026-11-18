"""Record SAE activations and Jacobian lenses for a few prompts, token by token.

For each prompt the model writes a continuation, then the whole text is run once.
Alongside each layer's TopK SAE activations, we record two exact same-position
Jacobian lenses:
  1. Suffix logit Jacobians: for each active feature (l, i) at token t, its first-order
     push (d logit_v / d x_{l,t}) . (a_{l,i} d_{l,i}) on the top-5 predicted next tokens.
  2. Block-mediated feature Jacobians: for each adjacent layer pair l -> l+1, the strongest
     active causal edges a_{l,i} * e_{l+1,j}^T (d (x_{l+1,t} - x_{l,t}) / d x_{l,t}) d_{l,i}
     through block l+1's attention and MLP (excluding the identity skip connection).

Output: web/data/traces.json

    python export/trace.py
"""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sae_lib import EOT_ID, load_model, load_sae, load_tokeniser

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
TOP_JAC_EDGES = 16


@torch.no_grad()
def continue_text(model, ids, n, temperature=0.8):
    for _ in range(n):
        logits = model(torch.tensor([ids[-model.block:]]), last_only=True)[0, -1]
        nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).item()
        if nxt == EOT_ID:
            break
        ids.append(nxt)
    return ids


def block_same_pos(block, x):
    """Run a transformer block so output[:, t] has autograd edges only to input[:, t].

    By causal masking, no path from (l, t) to (l', t) can visit any position s != t.
    Detaching off-diagonal keys and values (s < t) preserves the exact same-position
    Jacobian d x_{l', t} / d x_{l, t} while decoupling all T tokens in backward passes.
    """
    B, T, C = x.shape
    h = block.ln1(x)
    q, k, v = block.attn.qkv(h).split(C, dim=-1)
    q = block.attn.split_heads(q)
    k = block.attn.split_heads(k)
    v = block.attn.split_heads(v)
    hs = C // block.attn.n_head
    scores = (q @ k.detach().transpose(-2, -1)) / math.sqrt(hs)
    idx = torch.arange(T, device=x.device)
    scores[:, :, idx, idx] = (q * k).sum(-1) / math.sqrt(hs)
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
    scores = scores.masked_fill(~mask, float("-inf"))
    w = F.softmax(scores, dim=-1)
    out = w @ v.detach() + w[:, :, idx, idx].unsqueeze(-1) * (v - v.detach())
    attn_out = block.attn.proj(block.attn.join_heads(out))
    y = x + attn_out
    return y + block.ffwd(block.ln2(y))


def trace_sequence(model, saes, ids):
    """Run ids through model + SAEs and compute exact logit and block Jacobians."""
    X = torch.tensor([ids])
    T = X.shape[1]
    k = saes[0].k

    x = (model.tok(X) + model.pos(torch.arange(T))).detach()
    xs = []
    for b in model.blocks:
        x = block_same_pos(b, x)
        x.retain_grad()
        xs.append(x)
    logits = model.out(model.ln(xs[-1]))
    probs = torch.softmax(logits[0].detach(), -1)
    top_p, top_i = probs.topk(5, dim=-1)  # (T, 5)

    # 1. Suffix logit Jacobians d z_{t, r} / d x_{l, t} for all T tokens in 5 backward passes
    z = logits[0] - logits[0].mean(dim=-1, keepdim=True)
    top_z = z.gather(1, top_i)  # (T, 5)
    logit_grads = torch.autograd.grad(
        top_z.sum(dim=0), xs, torch.eye(5), retain_graph=True, is_grads_batched=True
    )  # list of 6 tensors, each (5, 1, T, C)

    # Encode all tokens at each layer
    enc_vals, enc_idx = [], []
    for l, sae in enumerate(saes):
        vals, idx = sae.encode(xs[l][0].detach())
        enc_vals.append(vals)
        enc_idx.append(idx)

    # 2. Block-mediated feature-to-feature Jacobians for each adjacent layer pair l -> l+1
    eye_k = torch.eye(k)
    block_jacs = []
    for l in range(LAYERS - 1):
        x_in = xs[l].detach().requires_grad_(True)
        x_out = block_same_pos(model.blocks[l + 1], x_in)
        delta = (x_out - x_in)[0]  # (T, C): active update added by block l+1
        E_next = saes[l + 1].enc.weight[enc_idx[l + 1]] * saes[l + 1].scale  # (T, k, C)
        proj = (E_next * delta.unsqueeze(1)).sum(-1)  # (T, k)
        g_in = torch.autograd.grad(
            proj.sum(dim=0), x_in, eye_k, is_grads_batched=True
        )[0][:, 0]  # (k_next, T, C)
        D_l = saes[l].dec.weight[:, enc_idx[l]].permute(1, 0, 2) * enc_vals[l].unsqueeze(1)  # (T, C, k_l)
        J = torch.bmm(g_in.permute(1, 0, 2), D_l).detach()  # (T, k_next, k_l)
        block_jacs.append(J)

    return probs.detach(), top_p.detach(), top_i.detach(), enc_vals, enc_idx, logit_grads, block_jacs


def main():
    t0 = time.time()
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
        _, top_p, top_i, enc_vals, enc_idx, logit_grads, block_jacs = trace_sequence(model, saes, ids)

        tokens = []
        for t in range(1, len(ids)):
            layers = []
            for l, sae in enumerate(saes):
                vals = enc_vals[l][t]
                idx = enc_idx[l][t]
                keep = vals > 0
                idx_k = idx[keep]
                vals_k = vals[keep]
                # Feature-to-logit Jacobian attributions: (5, k_active) -> (k_active, 5)
                D_lt = (sae.dec.weight[:, idx_k] * vals_k.unsqueeze(0)).detach()  # (C, k_active)
                g_lt = logit_grads[l][:, 0, t, :].detach()  # (5, C)
                j_log = (g_lt @ D_lt).T  # (k_active, 5)
                layers.append([
                    idx_k.tolist(),
                    [round(v, 3) for v in vals_k.tolist()],
                    [[round(x, 2) for x in row] for row in j_log.tolist()],
                ])

            jac_layers = []
            for l in range(LAYERS - 1):
                J = block_jacs[l][t]  # (k_next, k_l)
                vals_l = enc_vals[l][t]
                vals_n = enc_vals[l + 1][t]
                idx_l = enc_idx[l][t]
                idx_n = enc_idx[l + 1][t]
                valid = (vals_n.unsqueeze(1) > 0) & (vals_l.unsqueeze(0) > 0)
                J_masked = J.masked_fill(~valid, 0.0)
                flat_abs = J_masked.abs().view(-1)
                top_vals, top_flat = flat_abs.topk(min(TOP_JAC_EDGES, flat_abs.numel()))
                edges = []
                k_sz = J.shape[1]
                for tv, fi in zip(top_vals.tolist(), top_flat.tolist()):
                    if tv < 0.05:
                        break
                    jn, il = divmod(fi, k_sz)
                    raw = float(J[jn, il].item())
                    edges.append([int(idx_l[il].item()), int(idx_n[jn].item()), round(raw, 2)])
                jac_layers.append(edges)

            tokens.append({
                "text": tok.decode([ids[t]]),
                "next": [[tok.decode([i]), round(q, 3)] for i, q in zip(top_i[t].tolist(), top_p[t].tolist())],
                "acts": layers,
                "jac": jac_layers,
            })
        traces.append({"prompt": prompt, "n_prompt": n_prompt, "tokens": tokens})
        print(f"{len(tokens):3d} tokens: {tok.decode(ids[1:])!r}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(traces, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
