"""Load tiny-lm's story model, tokeniser and per-layer SAEs.

The SAE class is copied from tiny-lm's feat/sae branch (tools/sae.py), so this
does not depend on that branch being checked out.
"""
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TINY_LM = Path(os.environ.get("TINY_LM", "/Volumes/Ext/tiny-lm"))
sys.path.insert(0, str(TINY_LM))
os.chdir(TINY_LM)  # tiny-lm opens its data files with paths relative to the repo

from core import gpt  # noqa: E402
from core.word_bpe import EOT_ID, WordBPE  # noqa: E402

MODEL = TINY_LM / "checkpoints/stories/stories_gpt_384w6l_full.pt"
TOKENISER = TINY_LM / "checkpoints/stories/stories_bpe.json"
SAE_DIR = TINY_LM / "checkpoints/sae"


def sae_path(layer):
    return SAE_DIR / f"stories_gpt_384w6l_full_L{layer}_x16_k32.pt"


class SAE(nn.Module):
    def __init__(self, C, M, k):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(C, M)
        self.dec = nn.Linear(M, C)
        self.register_buffer("scale", torch.tensor(1.0))

    def encode(self, x):
        pre = F.relu(self.enc(x * self.scale - self.dec.bias))
        values, indices = pre.topk(self.k, dim=-1)
        return values, indices


def load_sae(layer):
    saved = torch.load(sae_path(layer), map_location="cpu")
    sae = SAE(**saved["config"])
    sae.load_state_dict(saved["weights"])
    return sae.eval()


def load_model():
    return gpt.load("cpu", MODEL)


def load_tokeniser():
    return WordBPE.load(TOKENISER)


@torch.no_grad()
def residual_stack(model, X):
    """Residual stream after every block: list of (B, T, C), one per layer."""
    x = model.tok(X) + model.pos(torch.arange(X.shape[1]))
    out = []
    for block in model.blocks:
        x = block(x)
        out.append(x)
    return out, model.out(model.ln(x))
