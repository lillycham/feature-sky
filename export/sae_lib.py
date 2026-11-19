"""Model and SAE loaders supporting both tiny-lm and Hugging Face transformers.

When --model is omitted, falls back to tiny-lm (preserving the original workflow).
When --model <hf_id_or_path> is given, loads any AutoModelForCausalLM and per-layer
SAEs from Hugging Face Hub or local directories (SAELens, Gemma Scope, EleutherAI
sparsify, or tiny-lm .pt checkpoints).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TINY_LM = Path(os.environ.get("TINY_LM", "/Volumes/Ext/tiny-lm"))
DEFAULT_TINY_LAYERS = 6


# ---------- CLI & layer subset helpers ----------

def add_model_args(parser):
    """Add shared model, SAE, and layer-subset arguments to an export script."""
    g = parser.add_argument_group("model & SAE")
    g.add_argument("--model", default=None,
                   help="Hugging Face model ID or local path (omit for tiny-lm)")
    g.add_argument("--revision", default=None,
                   help="Optional Hugging Face revision for --model")
    g.add_argument("--layers", default=None,
                   help="Layer subset, e.g. '0,4,8,11' or '0-11:2' (default: all layers)")
    g.add_argument("--sae-repo", default=None,
                   help="HF repo ID or local directory containing per-layer SAEs")
    g.add_argument("--sae-template", default=None,
                   help="Path template inside --sae-repo with {layer}, e.g. "
                        "'blocks.{layer}.hook_resid_post' or 'layer_{layer}/width_16k/average_l0_71'")
    g.add_argument("--sae-revision", default=None,
                   help="Optional Hugging Face revision for --sae-repo")
    g.add_argument("--sae-top-k", type=int, default=32,
                   help="Max active features kept per token for non-TopK SAEs (default: 32)")
    g.add_argument("--device", default="cpu",
                   help="Torch device: cpu, mps, cuda (default: cpu)")
    g.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"],
                   help="Model weight dtype for HF models (default: float32)")
    g.add_argument("--meta-dir", default=None,
                   help="Directory for cached *.examples.json / *.labels.json files")
    g.add_argument("--out", default=None,
                   help="Output directory (default: web/data)")
    return parser


def parse_layers(spec: str | None, num_layers: int) -> list[int]:
    """Parse a layer subset spec like '0,4,8,11' or '0-11:2' into sorted unique indices."""
    if not spec:
        return list(range(num_layers))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            rng, *step_parts = part.split(":")
            if len(step_parts) > 1:
                raise ValueError(f"invalid layer range {part!r}")
            step = int(step_parts[0]) if step_parts else 1
            if step <= 0:
                raise ValueError(f"layer step must be positive in {part!r}")
            a_str, b_str = rng.split("-", 1)
            a, b = int(a_str), int(b_str)
            if a > b:
                raise ValueError(f"invalid layer range {part!r}: start > end")
            out.update(range(a, b + 1, step))
        else:
            out.add(int(part))
    layers = sorted(out)
    if not layers:
        raise ValueError("layer subset is empty")
    for l in layers:
        if l < 0 or l >= num_layers:
            raise ValueError(f"layer {l} out of range [0, {num_layers - 1}]")
    return layers


def resolve_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


# ---------- Unified SAE interface ----------

class BaseSAE(nn.Module):
    d_in: int
    d_sae: int
    k: int
    sae_type: str

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def decoder_weight(self) -> torch.Tensor:
        """Return (d_in, d_sae) decoder matrix matching tiny-lm's dec.weight shape."""
        raise NotImplementedError

    def decoder_dirs(self) -> np.ndarray:
        """Return unit-normalized (d_sae, d_in) float32 numpy array."""
        d = self.decoder_weight().detach().float().cpu().T.numpy()
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        return d / np.maximum(norms, 1e-12)

    def encoder_rows(self, idx: torch.Tensor) -> torch.Tensor:
        """Return effective encoder rows e_j (shape (*idx.shape, d_in)) for Jacobian projection."""
        raise NotImplementedError


class SAE(BaseSAE):
    """tiny-lm TopK SAE."""
    def __init__(self, C: int, M: int, k: int):
        super().__init__()
        self.d_in = C
        self.d_sae = M
        self.k = k
        self.sae_type = "TopK"
        self.enc = nn.Linear(C, M)
        self.dec = nn.Linear(M, C)
        self.register_buffer("scale", torch.tensor(1.0))

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pre = F.relu(self.enc(x * self.scale - self.dec.bias))
        values, indices = pre.topk(self.k, dim=-1)
        return values, indices

    def decoder_weight(self) -> torch.Tensor:
        return self.dec.weight

    def encoder_rows(self, idx: torch.Tensor) -> torch.Tensor:
        return self.enc.weight[idx] * self.scale


class GenericSAE(BaseSAE):
    """Unified SAE supporting SAELens, Gemma Scope (JumpReLU), and EleutherAI sparsify."""
    def __init__(
        self,
        W_enc: torch.Tensor,      # (d_in, d_sae)
        b_enc: torch.Tensor,      # (d_sae,)
        W_dec: torch.Tensor,      # (d_sae, d_in)
        b_dec: torch.Tensor,      # (d_in,)
        *,
        activation: str = "relu",
        apply_b_dec_to_input: bool = True,
        threshold: torch.Tensor | None = None,
        top_k: int = 32,
        sae_type: str | None = None,
    ):
        super().__init__()
        self.d_in, self.d_sae = W_enc.shape
        self.activation = activation
        self.apply_b_dec_to_input = apply_b_dec_to_input
        self.k = min(top_k, self.d_sae)
        self.sae_type = sae_type or {"topk": "TopK", "jumprelu": "JumpReLU", "relu": "ReLU"}.get(activation, activation)
        self.register_buffer("W_enc", W_enc.float())
        self.register_buffer("b_enc", b_enc.float())
        self.register_buffer("W_dec", W_dec.float())
        self.register_buffer("b_dec", b_dec.float())
        if threshold is not None:
            self.register_buffer("threshold", threshold.float())
        else:
            self.threshold = None

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_f = x.float()
        x_in = (x_f - self.b_dec) if self.apply_b_dec_to_input else x_f
        pre = x_in @ self.W_enc + self.b_enc
        if self.activation == "jumprelu" and self.threshold is not None:
            acts = torch.where(pre > self.threshold, F.relu(pre), torch.zeros_like(pre))
        else:
            acts = F.relu(pre)
        values, indices = acts.topk(self.k, dim=-1)
        return values, indices

    def decoder_weight(self) -> torch.Tensor:
        return self.W_dec.T

    def encoder_rows(self, idx: torch.Tensor) -> torch.Tensor:
        return self.W_enc.T[idx]


def _load_sae_from_weights(weights: dict[str, torch.Tensor], cfg: dict, top_k: int) -> BaseSAE:
    """Build a GenericSAE (or tiny-lm SAE) from loaded tensors and optional config."""
    # tiny-lm .pt checkpoint format
    if "enc.weight" in weights and "dec.weight" in weights:
        C, M = weights["dec.weight"].shape
        k = int(cfg.get("k", top_k))
        sae = SAE(C, M, k)
        sae.load_state_dict(weights)
        return sae.eval()

    # EleutherAI sparsify format
    if "encoder.weight" in weights:
        W_enc = weights["encoder.weight"].T.contiguous()  # (d_in, d_sae)
        b_enc = weights["encoder.bias"]
        W_dec = weights["W_dec"]                          # (d_sae, d_in)
        b_dec = weights["b_dec"]
        k = int(cfg.get("k", cfg.get("top_k", top_k)))
        return GenericSAE(
            W_enc, b_enc, W_dec, b_dec,
            activation="topk",
            apply_b_dec_to_input=True,
            top_k=k,
            sae_type="TopK",
        ).eval()

    # SAELens / Gemma Scope format: W_enc (d_in, d_sae), W_dec (d_sae, d_in)
    if "W_enc" in weights and "W_dec" in weights:
        W_enc = weights["W_enc"]
        b_enc = weights.get("b_enc", torch.zeros(W_enc.shape[1]))
        W_dec = weights["W_dec"]
        b_dec = weights.get("b_dec", torch.zeros(W_enc.shape[0]))
        threshold = weights.get("threshold")
        if threshold is None and "log_threshold" in weights:
            threshold = torch.exp(weights["log_threshold"].float())

        act_str = str(cfg.get("activation_fn_str", cfg.get("activation_fn", ""))).lower()
        arch = str(cfg.get("architecture", "")).lower()
        if threshold is not None or "jumprelu" in act_str or "jumprelu" in arch:
            activation = "jumprelu"
            k = top_k
            apply_b_dec = bool(cfg.get("apply_b_dec_to_input", False))
        elif "topk" in act_str or "topk" in arch:
            activation = "topk"
            act_kwargs = cfg.get("activation_fn_kwargs", {}) or {}
            k = int(act_kwargs.get("k", cfg.get("k", top_k)))
            apply_b_dec = bool(cfg.get("apply_b_dec_to_input", True))
        else:
            activation = "relu"
            k = top_k
            apply_b_dec = bool(cfg.get("apply_b_dec_to_input", True))

        return GenericSAE(
            W_enc, b_enc, W_dec, b_dec,
            activation=activation,
            apply_b_dec_to_input=apply_b_dec,
            threshold=threshold,
            top_k=k,
        ).eval()

    raise ValueError(f"Unrecognized SAE weight keys: {sorted(weights.keys())}")


def _load_sae_file(path: Path, cfg_path: Path | None, top_k: int) -> BaseSAE:
    cfg = json.loads(cfg_path.read_text()) if (cfg_path and cfg_path.exists()) else {}
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        weights = load_file(str(path), device="cpu")
        return _load_sae_from_weights(weights, cfg, top_k)
    if path.suffix == ".npz":
        data = np.load(path)
        weights = {k: torch.from_numpy(data[k]) for k in data.files}
        return _load_sae_from_weights(weights, cfg, top_k)
    if path.suffix in (".pt", ".pth", ".bin"):
        saved = torch.load(path, map_location="cpu")
        if isinstance(saved, dict) and "weights" in saved and "config" in saved:
            return _load_sae_from_weights(saved["weights"], saved["config"], top_k)
        if isinstance(saved, dict):
            return _load_sae_from_weights(saved, cfg, top_k)
    raise ValueError(f"Unsupported SAE file format: {path}")


def load_hf_sae(
    repo_or_dir: str,
    template: str | None,
    layer: int,
    *,
    top_k: int = 32,
    revision: str | None = None,
) -> BaseSAE:
    """Load a single layer's SAE from a local path or Hugging Face Hub repo."""
    subpath = template.format(layer=layer) if template else f"layer_{layer}"
    local_root = Path(repo_or_dir)

    if local_root.exists():
        target = local_root / subpath
        if target.is_file():
            cfg_path = target.with_name("cfg.json")
            return _load_sae_file(target, cfg_path if cfg_path.exists() else None, top_k)
        if target.is_dir():
            for fname in ("sae_weights.safetensors", "sae.safetensors", "params.npz"):
                cand = target / fname
                if cand.exists():
                    cfg_path = target / "cfg.json"
                    return _load_sae_file(cand, cfg_path if cfg_path.exists() else None, top_k)
        raise FileNotFoundError(f"No SAE checkpoint found at {target}")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    def try_download(filename: str) -> Path | None:
        try:
            return Path(hf_hub_download(repo_id=repo_or_dir, filename=filename, revision=revision))
        except EntryNotFoundError:
            return None

    # Direct file path inside repo
    if Path(subpath).suffix in (".safetensors", ".npz", ".pt", ".pth", ".bin"):
        w_path = try_download(subpath)
        if w_path is None:
            raise FileNotFoundError(f"{subpath} not found in HF repo {repo_or_dir}")
        parent = str(Path(subpath).parent)
        cfg_name = "cfg.json" if parent in ("", ".") else f"{parent}/cfg.json"
        cfg_path = try_download(cfg_name)
        return _load_sae_file(w_path, cfg_path, top_k)

    # Directory inside repo: probe standard SAE layouts
    prefix = subpath.rstrip("/")
    for fname in ("sae_weights.safetensors", "sae.safetensors", "params.npz"):
        w_path = try_download(f"{prefix}/{fname}")
        if w_path is not None:
            cfg_path = try_download(f"{prefix}/cfg.json")
            return _load_sae_file(w_path, cfg_path, top_k)

    raise FileNotFoundError(
        f"Could not find sae_weights.safetensors, sae.safetensors, or params.npz "
        f"under {prefix!r} in HF repo {repo_or_dir!r}"
    )


# ---------- Model backends ----------

class ModelBackend:
    name: str
    num_layers: int
    max_context: int
    bos_id: int | None
    skip_first: bool
    device: torch.device

    def load_sae(self, layer: int) -> BaseSAE:
        raise NotImplementedError

    def examples_path(self, layer: int) -> Path:
        raise NotImplementedError

    def labels_path(self, layer: int) -> Path:
        raise NotImplementedError

    def encode_text(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode_token(self, token_id: int) -> str:
        raise NotImplementedError

    def decode_tokens(self, ids: Sequence[int]) -> str:
        raise NotImplementedError

    def generate(self, ids: list[int], max_new_tokens: int, temperature: float = 0.8) -> list[int]:
        raise NotImplementedError

    @torch.no_grad()
    def residual_stack(self, X: torch.Tensor, layers: Sequence[int]) -> tuple[list[torch.Tensor], torch.Tensor]:
        raise NotImplementedError


class TinyLMBackend(ModelBackend):
    def __init__(self, meta_dir: str | None = None):
        self.name = "stories_gpt_384w6l_full"
        self.num_layers = DEFAULT_TINY_LAYERS
        self.device = torch.device("cpu")
        self.skip_first = True
        self._meta_dir = Path(meta_dir) if meta_dir else (TINY_LM / "checkpoints/sae")
        self._model = None
        self._tok = None
        self._eot_id = None

    def _ensure_tiny_lm_imported(self):
        if str(TINY_LM) not in sys.path:
            sys.path.insert(0, str(TINY_LM))
        os.chdir(TINY_LM)

    @property
    def model(self):
        if self._model is None:
            self._ensure_tiny_lm_imported()
            from core import gpt
            self._model = gpt.load("cpu", TINY_LM / "checkpoints/stories/stories_gpt_384w6l_full.pt")
        return self._model

    @property
    def tok(self):
        if self._tok is None:
            self._ensure_tiny_lm_imported()
            from core.word_bpe import EOT_ID, WordBPE
            self._tok = WordBPE.load(TINY_LM / "checkpoints/stories/stories_bpe.json")
            self._eot_id = EOT_ID
        return self._tok

    @property
    def bos_id(self) -> int:
        _ = self.tok
        return self._eot_id

    @property
    def max_context(self) -> int:
        return int(self.model.block)

    def sae_path(self, layer: int) -> Path:
        return TINY_LM / "checkpoints/sae" / f"stories_gpt_384w6l_full_L{layer}_x16_k32.pt"

    def load_sae(self, layer: int) -> BaseSAE:
        saved = torch.load(self.sae_path(layer), map_location="cpu")
        sae = SAE(**saved["config"])
        sae.load_state_dict(saved["weights"])
        return sae.eval()

    def examples_path(self, layer: int) -> Path:
        return self._meta_dir / f"{self.sae_path(layer).stem}.examples.json"

    def labels_path(self, layer: int) -> Path:
        return self._meta_dir / f"{self.sae_path(layer).stem}.labels.json"

    def encode_text(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def decode_token(self, token_id: int) -> str:
        return self.tok.decode([token_id])

    def decode_tokens(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids))

    @torch.no_grad()
    def generate(self, ids: list[int], max_new_tokens: int, temperature: float = 0.8) -> list[int]:
        out = list(ids)
        m = self.model
        eot = self.bos_id
        for _ in range(max_new_tokens):
            logits = m(torch.tensor([out[-m.block:]]), last_only=True)[0, -1]
            nxt = torch.multinomial(torch.softmax(logits / temperature, -1), 1).item()
            if nxt == eot:
                break
            out.append(nxt)
        return out

    @torch.no_grad()
    def residual_stack(self, X: torch.Tensor, layers: Sequence[int]) -> tuple[list[torch.Tensor], torch.Tensor]:
        m = self.model
        x = m.tok(X) + m.pos(torch.arange(X.shape[1], device=X.device))
        all_h = []
        for block in m.blocks:
            x = block(x)
            all_h.append(x)
        return [all_h[l] for l in layers], m.out(m.ln(x))


def get_hf_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer decoder block ModuleList on a Hugging Face causal LM."""
    candidates = [
        ("model", "layers"),            # Llama, Gemma, Gemma2, Qwen2, Mistral, Phi3, SmolLM
        ("transformer", "h"),           # GPT-2, GPT-J, Falcon, Qwen1
        ("gpt_neox", "layers"),         # Pythia / GPT-NeoX
        ("model", "decoder", "layers"), # OPT
        ("transformer", "blocks"),      # MPT
    ]
    for path in candidates:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj

    n_expected = getattr(model.config, "num_hidden_layers", None) or getattr(model.config, "n_layer", None)
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and (n_expected is None or len(module) == n_expected):
            return module
    raise RuntimeError(f"Could not locate decoder layers ModuleList on {type(model).__name__}")


class HFBackend(ModelBackend):
    def __init__(
        self,
        model_id: str,
        *,
        sae_repo: str | None = None,
        sae_template: str | None = None,
        sae_top_k: int = 32,
        revision: str | None = None,
        sae_revision: str | None = None,
        device: str = "cpu",
        dtype: str = "float32",
        meta_dir: str | None = None,
    ):
        self.name = model_id
        self.sae_repo = sae_repo
        self.sae_template = sae_template
        self.sae_top_k = sae_top_k
        self.revision = revision
        self.sae_revision = sae_revision
        self.device = torch.device(device)
        self.dtype = resolve_dtype(dtype)
        default_meta = Path(__file__).resolve().parent.parent / "web/data/meta"
        self._meta_dir = Path(meta_dir) if meta_dir else default_meta
        self._model = None
        self._tok = None
        self._num_layers = None

    @property
    def tok(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.name, revision=self.revision)
        return self._tok

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM
            kwargs = {"revision": self.revision, "dtype": self.dtype}
            try:
                m = AutoModelForCausalLM.from_pretrained(self.name, attn_implementation="eager", **kwargs)
            except (TypeError, ValueError):
                m = AutoModelForCausalLM.from_pretrained(self.name, **kwargs)
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self._model = m.to(self.device)
        return self._model

    @property
    def num_layers(self) -> int:
        if self._num_layers is None:
            if self._model is not None:
                self._num_layers = len(get_hf_layers(self._model))
            else:
                from transformers import AutoConfig
                cfg = AutoConfig.from_pretrained(self.name, revision=self.revision)
                self._num_layers = int(getattr(cfg, "num_hidden_layers", None) or getattr(cfg, "n_layer"))
        return self._num_layers

    @property
    def max_context(self) -> int:
        cfg = self.model.config
        return int(getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", 1024))

    @property
    def bos_id(self) -> int | None:
        return self.tok.bos_token_id

    @property
    def skip_first(self) -> bool:
        return self.bos_id is not None

    def load_sae(self, layer: int) -> BaseSAE:
        if not self.sae_repo:
            raise ValueError("--sae-repo is required when using --model")
        return load_hf_sae(
            self.sae_repo,
            self.sae_template,
            layer,
            top_k=self.sae_top_k,
            revision=self.sae_revision,
        ).to(self.device)

    def examples_path(self, layer: int) -> Path:
        return self._meta_dir / f"L{layer}.examples.json"

    def labels_path(self, layer: int) -> Path:
        return self._meta_dir / f"L{layer}.labels.json"

    def encode_text(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode_token(self, token_id: int) -> str:
        return self.tok.decode([token_id])

    def decode_tokens(self, ids: Sequence[int]) -> str:
        return self.tok.decode(list(ids))

    @torch.no_grad()
    def generate(self, ids: list[int], max_new_tokens: int, temperature: float = 0.8) -> list[int]:
        if max_new_tokens <= 0:
            return list(ids)
        inp = torch.tensor([ids[-self.max_context:]], dtype=torch.long, device=self.device)
        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        out = self.model.generate(
            inp,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            pad_token_id=pad_id,
        )
        new_ids = out[0, inp.shape[1]:].tolist()
        return list(ids) + new_ids

    @torch.no_grad()
    def residual_stack(self, X: torch.Tensor, layers: Sequence[int]) -> tuple[list[torch.Tensor], torch.Tensor]:
        out = self.model(X.to(self.device), output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embeddings; hidden_states[l + 1] is post-block l residual stream
        return [out.hidden_states[l + 1] for l in layers], out.logits


def load_token_corpus(path: str | Path, backend: ModelBackend, max_tokens: int | None = None) -> np.ndarray:
    """Load a 1-D token ID array from .npy, .txt, or .jsonl (with 'text'/'content' field)."""
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p, mmap_mode="r")
    sep = [backend.bos_id] if backend.bos_id is not None else []
    ids: list[int] = []
    if p.suffix == ".jsonl":
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                txt = obj.get("text") or obj.get("content") or obj.get("prompt") or ""
                if not txt:
                    continue
                if sep:
                    ids.extend(sep)
                ids.extend(backend.encode_text(txt))
                if max_tokens is not None and len(ids) >= max_tokens:
                    break
    else:
        txt = p.read_text(encoding="utf-8")
        if sep:
            ids.extend(sep)
        ids.extend(backend.encode_text(txt))
    return np.asarray(ids, dtype=np.int64)


def backend_from_args(args) -> tuple[ModelBackend, list[int], Path]:
    """Instantiate the selected backend, resolved layer subset, and output directory."""
    out_dir = Path(args.out) if args.out else (Path(__file__).resolve().parent.parent / "web/data")
    if args.model:
        backend: ModelBackend = HFBackend(
            args.model,
            sae_repo=args.sae_repo,
            sae_template=args.sae_template,
            sae_top_k=args.sae_top_k,
            revision=args.revision,
            sae_revision=args.sae_revision,
            device=args.device,
            dtype=args.dtype,
            meta_dir=args.meta_dir,
        )
    else:
        backend = TinyLMBackend(meta_dir=args.meta_dir)
    layers = parse_layers(args.layers, backend.num_layers)
    return backend, layers, out_dir
