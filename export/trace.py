"""Record SAE activations and Jacobian lenses for a few prompts, token by token.

For each prompt the model writes a continuation, then the whole text is run once.
Alongside each selected layer's SAE activations, we record two exact same-position
Jacobian lenses (unless --no-jacobians is passed):
  1. Suffix logit Jacobians: for each active feature (l, i) at token t, its first-order
     push (d logit_v / d x_{l,t}) . (a_{l,i} d_{l,i}) on the top-5 predicted next tokens.
  2. Block-mediated feature Jacobians: for each adjacent displayed layer pair a -> b,
     the strongest active causal edges a_{a,i} * e_{b,j}^T (d (x_{b,t} - x_{a,t}) / d x_{a,t}) d_{a,i}
     through blocks a+1..b (excluding the identity skip connection).

Output: web/data/traces.json

    python export/trace.py
    python export/trace.py --model gpt2 --sae-repo jbloom/GPT2-Small-SAEs-Reformatted \\
        --sae-template 'blocks.{layer}.hook_resid_post' --layers 0,3,6,9,11
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from sae_lib import (
    HFBackend,
    TinyLMBackend,
    add_model_args,
    backend_from_args,
    get_hf_layers,
)

DEFAULT_PROMPTS = [
    "Once upon a time, there was a little girl named Lily. She loved to play outside with her dog.",
    "Tom wanted to share his toys with his friend Sam, but",
    "The sun was hot. Ben and Mia went to the beach and",
    "\"Hi!\" said the little bird. \"Do you want to be my friend?\"",
    "One day, a big wind came and blew the kite away. Sue was sad.",
]
NEW_TOKENS = 48
TOP_JAC_EDGES = 16


# ---------- tiny-lm fast batched path ----------

def block_same_pos(block, x):
    """Run a tiny-lm block so output[:, t] has autograd edges only to input[:, t].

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


def _compute_cross_token_sources(
    x_emb: torch.Tensor,
    xs: list[torch.Tensor],
    saes,
    enc_vals: list[torch.Tensor],
    enc_idx: list[torch.Tensor],
    start_t: int,
    max_k: int = 12,
    top_src: int = 8,
) -> list[list[dict[int, list[list]]]]:
    """Compute cross-token causal attribution (d (e_{l,i}^T x_{l,t}) / d x_{emb,s}) . x_{emb,s}.

    Returns nested structure cross_src[slot][t] = {fid: [[s_disp, val], ...]} where s_disp = s - start_t
    ranges over 0..(t - start_t), sorted by |val| descending.
    """
    device = x_emb.device
    T = x_emb.shape[1]
    n_slots = len(xs)
    x_emb_f = x_emb[0].detach().float()  # (T, C)

    # Pre-collect all (slot, t, chosen_fids) jobs so we know exactly when to release the autograd graph
    jobs: list[tuple[int, int, torch.Tensor]] = []
    for slot in range(n_slots):
        for t in range(start_t, T):
            vals_t = enc_vals[slot][t]
            idx_t = enc_idx[slot][t]
            keep = vals_t > 0
            if not keep.any():
                continue
            v_act = vals_t[keep]
            i_act = idx_t[keep]
            if max_k > 0 and len(v_act) > max_k:
                order = v_act.topk(max_k).indices
                i_act = i_act[order]
            jobs.append((slot, t, i_act))

    out: list[list[dict[int, list[list]]]] = [[{} for _ in range(T)] for _ in range(n_slots)]
    for job_idx, (slot, t, fids) in enumerate(jobs):
        retain = job_idx < len(jobs) - 1
        E_t = saes[slot].encoder_rows(fids.to(device)).detach().float().to(device)  # (n_f, C)
        proj = E_t @ xs[slot][0, t].float()  # (n_f,)
        g = _grad_vector(proj, [x_emb], retain_graph=retain)[0]  # (n_f, 1, T, C)
        # Signed first-order input attribution for s in [start_t, t]
        g_slice = g[:, 0, start_t:t + 1, :].detach().float()  # (n_f, L, C)
        emb_slice = x_emb_f[start_t:t + 1].unsqueeze(0)        # (1, L, C)
        scores = (g_slice * emb_slice).sum(dim=-1).cpu()       # (n_f, L)

        L = scores.shape[1]
        k_src = min(top_src, L)
        for row_i, fid in enumerate(fids.tolist()):
            row_scores = scores[row_i]
            top_abs, top_pos = row_scores.abs().topk(k_src)
            entries = []
            for av, s_disp in zip(top_abs.tolist(), top_pos.tolist()):
                if av < 0.05:
                    break
                entries.append([int(s_disp), round(float(row_scores[s_disp].item()), 2)])
            out[slot][t][int(fid)] = entries
    return out


def _trace_tiny_lm(
    backend: TinyLMBackend,
    layer_indices: list[int],
    saes,
    ids: list[int],
    start_t: int,
    compute_jacobians: bool,
    compute_cross_token: bool,
    cross_token_k: int,
    top_src_tokens: int,
):
    model = backend.model
    X = torch.tensor([ids])
    T = X.shape[1]

    x = (model.tok(X) + model.pos(torch.arange(T))).detach()
    xs_all = []
    for b in model.blocks:
        x = block_same_pos(b, x) if compute_jacobians else b(x)
        if compute_jacobians:
            x.retain_grad()
        xs_all.append(x)
    xs = [xs_all[l] for l in layer_indices]
    logits = model.out(model.ln(xs_all[-1]))
    probs = torch.softmax(logits[0].detach(), -1)
    top_p, top_i = probs.topk(5, dim=-1)  # (T, 5)

    enc_vals, enc_idx = [], []
    for slot, sae in enumerate(saes):
        vals, idx = sae.encode(xs[slot][0].detach())
        enc_vals.append(vals)
        enc_idx.append(idx)

    if not compute_jacobians:
        return probs.detach(), top_p.detach(), top_i.detach(), enc_vals, enc_idx, None, None, None

    # 1. Suffix logit Jacobians d z_{t, r} / d x_{l, t} for all T tokens in 5 backward passes
    z = logits[0] - logits[0].mean(dim=-1, keepdim=True)
    top_z = z.gather(1, top_i)  # (T, 5)
    logit_grads = torch.autograd.grad(
        top_z.sum(dim=0), xs, torch.eye(5), retain_graph=True, is_grads_batched=True
    )  # list of len(layer_indices) tensors, each (5, 1, T, C)

    # 2. Block-mediated feature-to-feature Jacobians for each adjacent displayed layer pair a -> b
    block_jacs = []
    for slot in range(len(layer_indices) - 1):
        l_a, l_b = layer_indices[slot], layer_indices[slot + 1]
        k_next = enc_idx[slot + 1].shape[1]
        x_in = xs[slot].detach().requires_grad_(True)
        x_cur = x_in
        for blk_idx in range(l_a + 1, l_b + 1):
            x_cur = block_same_pos(model.blocks[blk_idx], x_cur)
        delta = (x_cur - x_in)[0]  # (T, C): active update added by blocks (l_a+1)..l_b
        E_next = saes[slot + 1].encoder_rows(enc_idx[slot + 1])  # (T, k_next, C)
        proj = (E_next * delta.unsqueeze(1)).sum(-1)  # (T, k_next)
        g_in = torch.autograd.grad(
            proj.sum(dim=0), x_in, torch.eye(k_next), is_grads_batched=True
        )[0][:, 0]  # (k_next, T, C)
        D_l = saes[slot].decoder_weight()[:, enc_idx[slot]].permute(1, 0, 2) * enc_vals[slot].unsqueeze(1)  # (T, C, k_l)
        J = torch.bmm(g_in.permute(1, 0, 2), D_l).detach()  # (T, k_next, k_l)
        block_jacs.append(J)

    # 3. Cross-token causal attribution through unmodified blocks (preserving s < t attention)
    cross_src = None
    if compute_cross_token:
        x_emb = (model.tok(X) + model.pos(torch.arange(T))).detach().requires_grad_(True)
        x_full = x_emb
        xs_full_all = []
        max_l = max(layer_indices)
        for blk_idx, b in enumerate(model.blocks):
            x_full = b(x_full)
            xs_full_all.append(x_full)
            if blk_idx >= max_l:
                break
        xs_full = [xs_full_all[l] for l in layer_indices]
        cross_src = _compute_cross_token_sources(
            x_emb, xs_full, saes, enc_vals, enc_idx, start_t,
            max_k=cross_token_k, top_src=top_src_tokens,
        )

    return probs.detach(), top_p.detach(), top_i.detach(), enc_vals, enc_idx, logit_grads, block_jacs, cross_src


# ---------- Architecture-agnostic Hugging Face transformers path ----------

def _grad_vector(vec: torch.Tensor, inputs: list[torch.Tensor], retain_graph: bool) -> list[torch.Tensor]:
    """Differentiate a 1-D vector `vec` (N,) w.r.t. `inputs`, returning tensors of shape (N, *inp.shape)."""
    n = vec.shape[0]
    eye = torch.eye(n, device=vec.device, dtype=vec.dtype)
    try:
        grads = torch.autograd.grad(
            vec, inputs, eye, retain_graph=retain_graph, is_grads_batched=True, allow_unused=True
        )
        return [
            torch.zeros((n, *inp.shape), device=inp.device, dtype=inp.dtype) if g is None else g
            for g, inp in zip(grads, inputs)
        ]
    except RuntimeError:
        # Fallback if an architecture's op does not support vmap/batched grads
        rows = [[] for _ in inputs]
        for r in range(n):
            keep = retain_graph or (r < n - 1)
            gs = torch.autograd.grad(vec[r], inputs, retain_graph=keep, allow_unused=True)
            for idx, (g, inp) in enumerate(zip(gs, inputs)):
                rows[idx].append(torch.zeros_like(inp) if g is None else g)
        return [torch.stack(r_list, dim=0) for r_list in rows]


def _trace_hf(
    backend: HFBackend,
    layer_indices: list[int],
    saes,
    ids: list[int],
    start_t: int,
    compute_jacobians: bool,
    compute_cross_token: bool = True,
    cross_token_k: int = 12,
    top_src_tokens: int = 8,
):
    model = backend.model
    device = backend.device
    X = torch.tensor([ids], dtype=torch.long, device=device)
    T = X.shape[1]

    if not compute_jacobians:
        with torch.no_grad():
            xs, logits = backend.residual_stack(X, layer_indices)
            probs = torch.softmax(logits[0].float(), -1).cpu()
            top_p, top_i = probs.topk(5, dim=-1)
            enc_vals, enc_idx = [], []
            for slot, sae in enumerate(saes):
                vals, idx = sae.encode(xs[slot][0])
                enc_vals.append(vals.cpu())
                enc_idx.append(idx.cpu())
        return probs, top_p, top_i, enc_vals, enc_idx, None, None, None

    # 1. Full forward pass with requires_grad on input embeddings for suffix logit Jacobians & cross-token sources
    inputs_embeds = model.get_input_embeddings()(X).detach().requires_grad_(True)
    out = model(inputs_embeds=inputs_embeds, output_hidden_states=True, use_cache=False)
    xs = [out.hidden_states[l + 1] for l in layer_indices]
    logits = out.logits[0].float()  # (T, V)
    probs = torch.softmax(logits.detach(), -1).cpu()
    top_p, top_i = probs.topk(5, dim=-1)  # (T, 5) on CPU
    top_i_dev = top_i.to(device)

    enc_vals, enc_idx = [], []
    for slot, sae in enumerate(saes):
        vals, idx = sae.encode(xs[slot][0].detach())
        enc_vals.append(vals.cpu())
        enc_idx.append(idx.cpu())

    z = logits - logits.mean(dim=-1, keepdim=True)
    top_z = z.gather(1, top_i_dev)  # (T, 5)
    logit_grads = [
        torch.zeros(5, 1, T, xs[slot].shape[-1], dtype=torch.float32)
        for slot in range(len(layer_indices))
    ]
    for t in range(start_t, T):
        keep_graph = compute_cross_token or (t < T - 1)
        gs = _grad_vector(top_z[t], xs, retain_graph=keep_graph)
        for slot, g in enumerate(gs):
            logit_grads[slot][:, 0, t, :] = g[:, 0, t, :].detach().float().cpu()

    # 1b. Cross-token causal attribution reusing the same unmodified forward graph
    cross_src = None
    if compute_cross_token:
        cross_src = _compute_cross_token_sources(
            inputs_embeds, xs, saes, enc_vals, enc_idx, start_t,
            max_k=cross_token_k, top_src=top_src_tokens,
        )

    # Release first graph before the block-Jacobian pass
    del out, xs, logits, z, top_z, inputs_embeds

    # 2. Single hooked forward pass to decouple adjacent displayed layer pairs for block Jacobians
    block_jacs = []
    if len(layer_indices) >= 2:
        hf_layers = get_hf_layers(model)
        x_in: dict[int, torch.Tensor] = {}
        x_out: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(slot: int):
            def hook(_module, _inp, output):
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                if slot > 0:
                    x_out[slot] = h
                if slot < len(layer_indices) - 1:
                    h_det = h.detach().requires_grad_(True)
                    x_in[slot] = h_det
                    return (h_det, *output[1:]) if is_tuple else h_det
                return output
            return hook

        for slot, l in enumerate(layer_indices):
            handles.append(hf_layers[l].register_forward_hook(make_hook(slot)))
        try:
            _ = model(X, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        for slot in range(len(layer_indices) - 1):
            k_next = enc_idx[slot + 1].shape[1]
            k_prev = enc_idx[slot].shape[1]
            J = torch.zeros(T, k_next, k_prev, dtype=torch.float32)
            delta = (x_out[slot + 1] - x_in[slot])[0].float()  # (T, C)
            sae_prev = saes[slot]
            sae_next = saes[slot + 1]
            dec_prev = sae_prev.decoder_weight().detach().float().to(device)  # (C, M_prev)

            active_ts = [
                t for t in range(start_t, T)
                if (enc_vals[slot + 1][t] > 0).any() and (enc_vals[slot][t] > 0).any()
            ]
            for pos_i, t in enumerate(active_ts):
                active_n = enc_vals[slot + 1][t] > 0
                idx_n_act = enc_idx[slot + 1][t][active_n].to(device)
                E_next_t = sae_next.encoder_rows(idx_n_act).detach().float().to(device)  # (n_act, C)
                proj_t = E_next_t @ delta[t]  # (n_act,)
                g_t = _grad_vector(
                    proj_t, [x_in[slot]], retain_graph=(pos_i < len(active_ts) - 1)
                )[0][:, 0, t, :].detach().float()  # (n_act, C)
                idx_l_t = enc_idx[slot][t].to(device)
                vals_l_t = enc_vals[slot][t].to(device)
                D_l_t = dec_prev[:, idx_l_t] * vals_l_t.unsqueeze(0)  # (C, k_prev)
                J[t, active_n, :] = (g_t @ D_l_t).cpu()
            block_jacs.append(J)

    return probs, top_p, top_i, enc_vals, enc_idx, logit_grads, block_jacs, cross_src


def load_prompts(args) -> list[str]:
    if args.prompt:
        return list(args.prompt)
    if args.prompts_file:
        lines = [ln.strip() for ln in Path(args.prompts_file).read_text().splitlines()]
        return [ln for ln in lines if ln and not ln.startswith("#")]
    return list(DEFAULT_PROMPTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(parser)
    parser.add_argument("--prompt", action="append", default=None,
                        help="Prompt to trace (repeatable; overrides built-in prompts)")
    parser.add_argument("--prompts-file", default=None,
                        help="Text file with one prompt per line")
    parser.add_argument("--new-tokens", type=int, default=NEW_TOKENS,
                        help=f"Tokens to generate per prompt (default: {NEW_TOKENS})")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature for continuation (default: 0.8)")
    parser.add_argument("--no-jacobians", action="store_true",
                        help="Skip logit, block, and cross-token Jacobian computation (faster on larger models)")
    parser.add_argument("--no-cross-token", action="store_true",
                        help="Skip cross-token causal source attribution")
    parser.add_argument("--cross-token-k", type=int, default=12,
                        help="Top active features per (layer, token) for cross-token attribution (0 = all, default: 12)")
    parser.add_argument("--top-src-tokens", type=int, default=8,
                        help="Top source tokens kept per feature for cross-token attribution (default: 8)")
    parser.add_argument("--skip-first", dest="skip_first", action="store_true", default=None,
                        help="Hide position 0 (BOS/EOT token)")
    parser.add_argument("--no-skip-first", dest="skip_first", action="store_false",
                        help="Include position 0 in the trace")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(0)
    backend, layer_indices, out_dir = backend_from_args(args)
    saes = [backend.load_sae(l) for l in layer_indices]
    prompts = load_prompts(args)
    compute_jacobians = not args.no_jacobians
    compute_cross_token = compute_jacobians and (not args.no_cross_token)
    skip_first = backend.skip_first if args.skip_first is None else args.skip_first

    traces = []
    for prompt in prompts:
        raw_ids = backend.encode_text(prompt)
        if backend.bos_id is not None and (not raw_ids or raw_ids[0] != backend.bos_id):
            ids = [backend.bos_id] + raw_ids
        else:
            ids = raw_ids
        start_t = 1 if (skip_first and len(ids) > 1) else 0
        n_prompt = len(ids) - start_t
        ids = backend.generate(ids, args.new_tokens, temperature=args.temperature)

        if isinstance(backend, TinyLMBackend):
            _, top_p, top_i, enc_vals, enc_idx, logit_grads, block_jacs, cross_src = _trace_tiny_lm(
                backend, layer_indices, saes, ids, start_t,
                compute_jacobians, compute_cross_token, args.cross_token_k, args.top_src_tokens,
            )
        else:
            _, top_p, top_i, enc_vals, enc_idx, logit_grads, block_jacs, cross_src = _trace_hf(
                backend, layer_indices, saes, ids, start_t,
                compute_jacobians, compute_cross_token, args.cross_token_k, args.top_src_tokens,
            )

        tokens = []
        for t in range(start_t, len(ids)):
            layers_data = []
            for slot, sae in enumerate(saes):
                vals = enc_vals[slot][t]
                idx = enc_idx[slot][t]
                keep = vals > 0
                idx_k = idx[keep]
                vals_k = vals[keep]
                row = [
                    idx_k.tolist(),
                    [round(v, 3) for v in vals_k.tolist()],
                ]
                if logit_grads is not None:
                    dec_w = sae.decoder_weight().detach().float().cpu()
                    D_lt = dec_w[:, idx_k] * vals_k.unsqueeze(0)  # (C, k_active)
                    g_lt = logit_grads[slot][:, 0, t, :].detach().float().cpu()  # (5, C)
                    j_log = (g_lt @ D_lt).T  # (k_active, 5)
                    row.append([[round(x, 2) for x in r] for r in j_log.tolist()])
                if cross_src is not None:
                    src_map = cross_src[slot][t]
                    row.append([src_map.get(int(fid)) for fid in idx_k.tolist()])
                layers_data.append(row)

            tok_entry = {
                "text": backend.decode_token(ids[t]),
                "next": [[backend.decode_token(i), round(q, 3)] for i, q in zip(top_i[t].tolist(), top_p[t].tolist())],
                "acts": layers_data,
            }

            if block_jacs is not None:
                jac_layers = []
                for slot in range(len(layer_indices) - 1):
                    J = block_jacs[slot][t]  # (k_next, k_l)
                    vals_l = enc_vals[slot][t]
                    vals_n = enc_vals[slot + 1][t]
                    idx_l = enc_idx[slot][t]
                    idx_n = enc_idx[slot + 1][t]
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
                tok_entry["jac"] = jac_layers

            tokens.append(tok_entry)
        traces.append({"prompt": prompt, "n_prompt": n_prompt, "tokens": tokens})
        print(f"{len(tokens):3d} tokens: {backend.decode_tokens(ids[start_t:])!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "traces.json"
    out_file.write_text(json.dumps(traces, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {out_file} ({out_file.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
