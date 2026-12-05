"""Model components.

* SmilesEncoder  - ChemBERTa (RoBERTa) backbone with LoRA / full / frozen adaptation
* SpectrumEncoder - transformer over wavenumber-window tokens with a selectable position
                    encoding (physical Fourier features of the wavenumber, index sinusoid,
                    learned) and a masked-spectral-modelling (MSM) head
* GINE           - edge-aware graph isomorphism network in plain PyTorch (CPU friendly)
* SpectrumHead   - representation -> area-normalised spectrum
* CLIPModel      - symmetric InfoNCE alignment of SMILES and spectra
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================================== SMILES side
SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])")


class RegexSmilesTokenizer:
    """Offline fallback tokenizer (used only for tests / when HF weights are unavailable).
    Real experiments use the ChemBERTa tokenizer from the Hugging Face hub."""

    def __init__(self, corpus: list[str] | None = None, max_len: int = 128):
        specials = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]
        toks = sorted({t for s in (corpus or []) for t in SMILES_REGEX.findall(s)})
        self.vocab = {t: i for i, t in enumerate(specials + toks)}
        self.pad_token_id, self.max_len = 1, max_len

    def __call__(self, smiles: list[str], **kw):
        ids = []
        for s in smiles:
            t = [0] + [self.vocab.get(x, 3) for x in SMILES_REGEX.findall(s)][: self.max_len - 2] + [2]
            ids.append(t)
        L = max(map(len, ids))
        inp = torch.full((len(ids), L), self.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(ids), L), dtype=torch.long)
        for i, t in enumerate(ids):
            inp[i, : len(t)] = torch.tensor(t)
            att[i, : len(t)] = 1
        return {"input_ids": inp, "attention_mask": att}

    def __len__(self):
        return len(self.vocab)


def load_tokenizer(backbone: str, corpus: list[str] | None = None, offline_tiny: bool = False):
    if offline_tiny:
        return RegexSmilesTokenizer(corpus)
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(backbone)


class SmilesEncoder(nn.Module):
    """mode: 'lora' | 'full' | 'frozen'.  pooling: 'mean' | 'cls'."""

    def __init__(self, backbone: str = "DeepChem/ChemBERTa-77M-MLM", mode: str = "lora",
                 lora_r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1,
                 target_modules=("query", "key", "value", "dense"), pooling: str = "mean",
                 offline_tiny_vocab: int | None = None):
        super().__init__()
        from transformers import AutoModel, RobertaConfig, RobertaModel
        if offline_tiny_vocab is not None:
            # same architecture as ChemBERTa-77M-MLM, random weights (tests only)
            cfg = RobertaConfig(vocab_size=offline_tiny_vocab, hidden_size=384, num_hidden_layers=3,
                                num_attention_heads=12, intermediate_size=464,
                                max_position_embeddings=515, pad_token_id=1)
            base = RobertaModel(cfg, add_pooling_layer=False)
        else:
            base = AutoModel.from_pretrained(backbone, add_pooling_layer=False)
        self.out_dim = base.config.hidden_size
        self.mode, self.pooling = mode, pooling
        if mode == "lora":
            from peft import LoraConfig, get_peft_model
            cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                             target_modules=list(target_modules), bias="none")
            base = get_peft_model(base, cfg)
        elif mode == "frozen":
            for p in base.parameters():
                p.requires_grad_(False)
        elif mode != "full":
            raise ValueError(mode)
        self.backbone = base

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            return h[:, 0]
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


def count_parameters(module: nn.Module) -> dict:
    tot = sum(p.numel() for p in module.parameters())
    tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {"total": tot, "trainable": tr, "trainable_pct": 100.0 * tr / max(tot, 1)}


# =========================================================================== spectrum side
class PhysicalPE(nn.Module):
    """Random-free Fourier features of the physical wavenumber (cm^-1) of each token.
    Wavelengths are log-spaced between lam_min and lam_max, so the encoding resolves both
    fine (~tens of cm^-1) and coarse (~thousands of cm^-1) spectral position."""

    def __init__(self, d: int, n_freq: int = 32, lam_min: float = 10.0, lam_max: float = 8000.0):
        super().__init__()
        lam = torch.logspace(math.log10(lam_min), math.log10(lam_max), n_freq)
        self.register_buffer("omega", 2 * math.pi / lam)
        self.proj = nn.Linear(2 * n_freq, d)

    def forward(self, centres, index=None):           # centres: [B, T] in cm^-1
        a = centres.unsqueeze(-1) * self.omega
        return self.proj(torch.cat([torch.sin(a), torch.cos(a)], -1))


class IndexPE(nn.Module):
    """Standard sinusoidal encoding of the token index (ignores physical wavenumber)."""

    def __init__(self, d: int, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, centres, index):
        return self.pe[index]


class LearnedPE(nn.Module):
    def __init__(self, d: int, max_len: int = 1024):
        super().__init__()
        self.emb = nn.Embedding(max_len, d)

    def forward(self, centres, index):
        return self.emb(index)


class SpectrumEncoder(nn.Module):
    """Inputs (per batch): values [B,T,P] (max-normalised intensities, P points per window),
    centres [B,T] (cm^-1), index [B,T] (token index on the canonical axis or re-indexed),
    modality [B,T] (0 = IR, 1 = Raman), pad_mask [B,T] (True = padding)."""

    def __init__(self, points_per_window: int = 5, d: int = 256, layers: int = 4, heads: int = 8,
                 ff: int = 512, dropout: float = 0.1, pe: str = "physical", n_modalities: int = 2):
        super().__init__()
        self.value = nn.Sequential(nn.Linear(2 * points_per_window, d), nn.GELU(), nn.Linear(d, d))
        self.pe_kind = pe
        self.pe = {"physical": PhysicalPE, "index": IndexPE, "learned": LearnedPE}[pe](d)
        self.modality = nn.Embedding(n_modalities, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.msm_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, points_per_window))
        self.out_dim = 3 * d

    def forward(self, values, centres, index, modality, pad_mask, msm_mask=None):
        # value features: raw + sqrt (compresses the large dynamic range of Raman activity)
        v = self.value(torch.cat([values, torch.sqrt(values.clamp_min(0))], -1))
        if msm_mask is not None:
            v = torch.where(msm_mask.unsqueeze(-1), self.mask_token.expand_as(v), v)
        h = v + self.pe(centres, index) + self.modality(modality)
        B = h.shape[0]
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        pm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=h.device), pad_mask], 1)
        if self.training and getattr(self, "grad_checkpoint", False):
            # activation checkpointing (same function, less memory): recompute each layer in backward
            from torch.utils.checkpoint import checkpoint
            for layer in self.encoder.layers:
                h = checkpoint(layer, h, None, pm, use_reentrant=False)
            h = self.norm(h)
        else:
            h = self.norm(self.encoder(h, src_key_padding_mask=pm))
        tok = h[:, 1:]
        valid = (~pad_mask).unsqueeze(-1).to(tok.dtype)
        mean = (tok * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        # intensity-weighted pooling: windows that carry bands dominate. Without it the pooled
        # vector is dominated by the (input-independent) position code at initialisation.
        w = values.sum(-1, keepdim=True).clamp_min(0) * valid
        wmean = (tok * w).sum(1) / w.sum(1).clamp_min(1e-6)
        return torch.cat([h[:, 0], mean, wmean], -1), tok   # pooled = [CLS ; mean ; band-weighted]

    def msm_loss(self, tokens_out, values, msm_mask):
        pred = self.msm_head(tokens_out)
        m = msm_mask.unsqueeze(-1).to(pred.dtype)
        return ((pred - values) ** 2 * m).sum() / (m.sum() * values.shape[-1]).clamp_min(1.0)


def span_mask(pad_mask: torch.Tensor, ratio: float = 0.3, span: tuple[int, int] = (2, 6),
              generator: torch.Generator | None = None) -> torch.Tensor:
    """Contiguous-span masking over non-padded tokens (peaks are several tokens wide, so
    single-token masking would be trivially solved by interpolation)."""
    B, T = pad_mask.shape
    out = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        n_valid = int((~pad_mask[b]).sum())
        target = int(round(ratio * n_valid))
        while int(out[b].sum()) < target and n_valid > 0:
            L = int(torch.randint(span[0], span[1] + 1, (1,), generator=generator))
            s = int(torch.randint(0, max(n_valid - L, 1), (1,), generator=generator))
            out[b, s: s + L] = True
        out[b] &= ~pad_mask[b]
    return out.to(pad_mask.device)


# =========================================================================== graph side
class GINELayer(nn.Module):
    def __init__(self, d: int, edge_dim: int):
        super().__init__()
        self.edge = nn.Linear(edge_dim, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.BatchNorm1d(2 * d), nn.ReLU(), nn.Linear(2 * d, d))
        self.eps = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm1d(d)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        msg = F.relu(h[src] + self.edge(edge_attr))
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        return F.relu(self.bn(self.mlp((1 + self.eps) * h + agg))) + h


class GINE(nn.Module):
    """`layers` sets the receptive field (number of bond hops) - the locality probe."""

    def __init__(self, atom_dim: int, edge_dim: int, d: int = 256, layers: int = 4):
        super().__init__()
        self.inp = nn.Linear(atom_dim, d)
        self.layers = nn.ModuleList([GINELayer(d, edge_dim) for _ in range(layers)])
        self.out_dim = 2 * d

    def forward(self, x, edge_index, edge_attr, batch, n_graphs):
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        s = torch.zeros(n_graphs, h.shape[1], device=h.device).index_add_(0, batch, h)
        c = torch.zeros(n_graphs, device=h.device).index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
        return torch.cat([s, s / c.clamp_min(1).unsqueeze(1)], 1)   # sum ++ mean readout


def collate_graphs(graphs):
    xs, eis, eas, batch, off = [], [], [], [], 0
    for g, (x, ei, ea) in enumerate(graphs):
        xs.append(torch.from_numpy(x))
        eis.append(torch.from_numpy(ei) + off)
        eas.append(torch.from_numpy(ea))
        batch.append(torch.full((x.shape[0],), g, dtype=torch.long))
        off += x.shape[0]
    return (torch.cat(xs), torch.cat(eis, 1), torch.cat(eas), torch.cat(batch), len(graphs))


# =========================================================================== heads
class FeatureProjector(nn.Module):
    """Optional explicit features (ECFP counts or RDKit descriptors) -> dense vector."""

    def __init__(self, in_dim: int, d: int = 256, log1p: bool = True):
        super().__init__()
        self.log1p = log1p
        self.net = nn.Sequential(nn.Linear(in_dim, d), nn.ReLU(), nn.Dropout(0.1))
        self.out_dim = d

    def forward(self, f):
        return self.net(torch.log1p(f.clamp_min(0)) if self.log1p else f)


class SpectrumHead(nn.Module):
    def __init__(self, in_dim: int, n_bins: int, hidden: int = 1024, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, n_bins))

    def forward(self, z):
        y = F.softplus(self.net(z)) + 1e-8
        return y / y.sum(-1, keepdim=True)


class CLIPModel(nn.Module):
    def __init__(self, mol_enc: nn.Module, spec_enc: SpectrumEncoder, dim: int = 256,
                 init_temp: float = 0.07):
        super().__init__()
        self.mol_enc, self.spec_enc = mol_enc, spec_enc
        # BatchNorm in the projectors removes the large batch-common component of pooled
        # transformer outputs (anisotropy); without it both towers start almost collapsed
        # (mean pairwise cosine > 0.9) and InfoNCE stalls at log(batch size).
        self.mol_proj = nn.Sequential(nn.Linear(mol_enc.out_dim, dim), nn.BatchNorm1d(dim), nn.GELU(),
                                      nn.Linear(dim, dim, bias=False))
        self.spec_proj = nn.Sequential(nn.Linear(spec_enc.out_dim, dim), nn.BatchNorm1d(dim), nn.GELU(),
                                       nn.Linear(dim, dim, bias=False))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp)))

    def embed_mol(self, input_ids, attention_mask):
        return F.normalize(self.mol_proj(self.mol_enc(input_ids, attention_mask)), dim=-1)

    def embed_spec(self, **spec):
        cls, tok = self.spec_enc(**spec)
        return F.normalize(self.spec_proj(cls), dim=-1), tok


def info_nce(zm: torch.Tensor, zs: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP). Rows of zm and zs are matched pairs."""
    s = logit_scale.clamp(max=math.log(100.0)).exp()
    logits = s * zm @ zs.t()
    y = torch.arange(len(zm), device=zm.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y))


def sid_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Spectral information divergence (Chemprop-IR), per sample; inputs area-normalised."""
    p = pred.clamp_min(eps)
    q = target.clamp_min(eps)
    p, q = p / p.sum(-1, keepdim=True), q / q.sum(-1, keepdim=True)
    return (p * torch.log(p / q) + q * torch.log(q / p)).sum(-1)
