#!/usr/bin/env python3
"""Calibrated OntoSpan training engine (v3, Access-2026-53226).

Wraps unmodified v16_core model & ontology code without altering historical
files. Key v3 design guarantees:
  1. Exact historical optimizer parity by default (flat AdamW lr=2e-5, no
     unrequested warmup/grad_clip/lr_head) so Stage 1 single-factor ablations
     have zero hidden confounders.
  2. Unbiased full-span MLE (w_null=1.0, rho=0) alongside legacy biased mode
     (w_null=0.1, rho=5) for exact v16 reproduction (Rung 0) and dev tau*
     calibration (Rung 1).
  3. Vectorized fast span scoring for OntoSpan, GlobalPointerNER, and
     BiaffineNER (mathematically identical to baselines.py, >20x faster on
     full CMeEE), plus native BertCRF support for same-split SOTA anchors.
  4. Mechanistic switches cleanly controlled per job:
       - mode="explicit_onto": Algorithm 1 joint SignedGAT + lambda*L_onto
       - score_anchors=True:   instance-to-span scoring path (R3-C1)
       - scale_logits=True:    1/sqrt(d) bilinear scaling diagnostic
       - identity_wbi=True:    frozen W_bi = I/sqrt(d) to test W_bi gauge
                               absorption (R3-C2)
  5. Logs raw prototype cosine, post-GNN effective cosine, AND effective
     decision-direction cosine cos(W_bi h_a, W_bi h_b) on every run.
  6. Exact two-sided sign-flip test (n<=16, e.g. n=12 -> p_min=0.00049),
     bootstrap & Student-t CIs, MDE (80% power), and TOST equivalence stats.
"""
import copy
import itertools
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
for _cand in [
    _HERE / "v16_core",
    _HERE.parent / "v16_core",
    _HERE.parent / "02_Code_and_Data_Refs" / "v16_core",
]:
    if (_cand / "adapter.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        if str(_cand / "vendor") not in sys.path:
            sys.path.insert(0, str(_cand / "vendor"))
        break

import adapter  # noqa: E402
import baselines  # noqa: E402
import data_policy  # noqa: E402
import metrics  # noqa: E402
import ontospan_experiment as legacy  # noqa: E402


DEFAULT_TAU_GRID = [
    0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
]

# Exact two-sided Student-t critical values (t_0.975, t_0.95, t_0.80) for df = n - 1
_T_CRIT = {
    3:  (4.302653, 2.919986, 1.060660),
    5:  (2.776445, 2.131847, 0.940965),
    10: (2.262157, 1.833113, 0.883404),
    12: (2.200985, 1.795885, 0.875530),
    15: (2.144787, 1.761310, 0.868055),
    20: (2.093024, 1.729133, 0.860951),
    24: (2.068658, 1.713872, 0.857521),
}


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def dump_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class ConfigurableHFEncoder(nn.Module):
    """Drop-in replacement for legacy.HFEncoder with configurable max_length."""

    def __init__(self, name_or_path: str, max_length: int = 256, local_files_only: bool = False):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.max_length = int(max_length)
        self.tok = AutoTokenizer.from_pretrained(name_or_path, use_fast=True, local_files_only=local_files_only)
        try:
            self.model = AutoModel.from_pretrained(name_or_path, local_files_only=local_files_only, use_kernels=False)
        except TypeError:
            self.model = AutoModel.from_pretrained(name_or_path, local_files_only=local_files_only)
        self.hidden = self.model.config.hidden_size

    @torch.no_grad()
    def embed_text_static(self, text: str):
        enc = self.tok(text or "未", return_tensors="pt", truncation=True, max_length=64)
        dev = next(self.model.parameters()).device
        out = self.model(**{k: v.to(dev) for k, v in enc.items()}).last_hidden_state[0]
        return out[1:-1].mean(0) if out.size(0) > 2 else out.mean(0)

    def forward(self, texts):
        enc = self.tok(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offsets = enc.pop("offset_mapping")
        dev = next(self.model.parameters()).device
        out = self.model(**{k: v.to(dev) for k, v in enc.items()}).last_hidden_state
        reps, offs = [], []
        for b in range(len(texts)):
            om = offsets[b].tolist()
            idx = [i for i, (s, e) in enumerate(om) if e > s]
            reps.append(out[b, idx])
            offs.append([tuple(om[i]) for i in idx])
        return reps, offs


def load_hf_encoder(encoder_name: str, revision: str | None = None, max_length: int = 256) -> ConfigurableHFEncoder:
    if revision:
        from huggingface_hub import snapshot_download
        try:
            src = snapshot_download(encoder_name, revision=revision, local_files_only=True)
        except Exception as exc:
            raise RuntimeError(
                f"Pinned encoder revision {encoder_name}@{revision} not found in local HF cache; "
                f"refusing silent unpinned fallback."
            ) from exc
        enc = ConfigurableHFEncoder(src, max_length=max_length, local_files_only=True)
        enc.resolved_snapshot = str(src)
        return enc
    try:
        enc = ConfigurableHFEncoder(encoder_name, max_length=max_length, local_files_only=True)
        enc.resolved_snapshot = encoder_name
        return enc
    except Exception:
        enc = ConfigurableHFEncoder(encoder_name, max_length=max_length, local_files_only=False)
        enc.resolved_snapshot = encoder_name
        return enc


def prepare_splits(data_dir: Path, domain: str, train_cap: int, dev_cap: int, test_cap: int, frac: float, seed: int):
    folder = Path(data_dir) / domain
    pool, dev_pool, test_pool = [data_policy.read(folder / f"{s}.jsonl") for s in ("train", "dev", "test")]
    capped = data_policy.subsample(pool, train_cap)
    order = list(range(len(capped)))
    random.Random(seed).shuffle(order)
    train = [capped[i] for i in order[: max(1, int(len(capped) * frac))]]
    dev = data_policy.subsample(dev_pool, dev_cap)
    test = data_policy.subsample(test_pool, test_cap)
    capped300_idx = (
        sorted(random.Random(42).sample(range(len(test)), 300))
        if (not test_cap and len(test) > 300)
        else None
    )
    audit = dict(
        domain=domain,
        train_source=len(pool),
        train_count=len(train),
        capped_count=len(capped),
        dev_count=len(dev),
        test_count=len(test),
        test_source=len(test_pool),
        train_cap=train_cap,
        dev_cap=dev_cap,
        test_cap=test_cap,
        frac=frac,
        seed=seed,
        has_capped300_slice=bool(capped300_idx is not None),
    )
    if capped300_idx is not None:
        audit["_capped300_indices"] = capped300_idx
    return train, dev, test, capped + dev, audit


# -----------------------------------------------------------------------------
# Vectorized span scoring (bit-equivalent to baselines.py, >20x faster)
# -----------------------------------------------------------------------------

def score_spans_fast(model, reps: torch.Tensor, a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, treps):
    """Computes (N_spans, K) logits for indices (a, b, w) in vectorized form."""
    mode = getattr(model, "mode", None)
    if mode == "global_pointer":
        T = reps.size(0)
        qk = model.dense(reps).view(T, model.K, 2, model.head)
        q, k = qk[:, :, 0, :], qk[:, :, 1, :]
        if model.rope:
            pos = torch.arange(T, device=reps.device)
            q, k = baselines._rope(q, pos), baselines._rope(k, pos)
        return (q[a] * k[b]).sum(-1) / math.sqrt(model.head)
    if mode == "biaffine":
        s = model.start(reps)
        e = model.end(reps)
        one = torch.ones(reps.size(0), 1, device=reps.device, dtype=reps.dtype)
        s1 = torch.cat([s, one], dim=1)
        e1 = torch.cat([e, one], dim=1)
        return torch.einsum("np,kpq,nq->nk", s1[a], model.U, e1[b])
    sr = adapter.features(model, reps, a, b, w)
    return model.score_with(sr, treps)


def _scaled_score_with(self, span_rep, treps):
    scale = 1.0 / math.sqrt(float(span_rep.size(-1)))
    if getattr(self, "_identity_wbi", False):
        base = (span_rep @ treps.t()) * scale + self.type_bias
    else:
        base = ((span_rep @ self.Wbi) @ treps.t()) * scale + self.type_bias
    if (
        self.score_anchors
        and self.parent_idx is not None
        and self._anchor_reps is not None
        and self._anchor_reps.size(0) > 0
    ):
        if getattr(self, "_identity_wbi", False):
            anc = (span_rep @ self._anchor_reps.t()) * scale + self.type_bias[self.parent_idx]
        else:
            anc = ((span_rep @ self.Wbi) @ self._anchor_reps.t()) * scale + self.type_bias[self.parent_idx]
        amax = anc.max(dim=1).values
        delta = torch.clamp(amax - base[:, self.parent_idx], min=0.0)
        onehot = F.one_hot(torch.tensor(self.parent_idx, device=base.device), num_classes=base.size(1)).to(base.dtype)
        base = base + delta.unsqueeze(1) * onehot.unsqueeze(0)
    return base


def joint_explicit_ontology_loss(model, gamma: float = 1.0):
    """Algorithm 1 signed-Laplacian loss applied to explicit SignedGAT output
    type_representations() and anchors."""
    E = F.normalize(model.type_representations(), dim=1)
    reg = torch.zeros((), device=E.device)
    for a, b, w in model.type_attract:
        reg = reg + w * (E[a] - E[b]).pow(2).sum()
    for a, b in model.type_mutex:
        reg = reg + legacy.W_MUTEX * (E[a] + E[b]).pow(2).sum()
    if model.anchor is not None:
        C = F.normalize(model.anchor, dim=1)
        inst = torch.zeros((), device=E.device)
        for a, b in model.inst_mutex:
            inst = inst + legacy.W_MUTEX * (C[a] + C[b]).pow(2).sum()
        if model.parent_idx is not None:
            inst = inst + legacy.W_ISA * (C - E[model.parent_idx]).pow(2).sum(1).mean()
        reg = reg + gamma * inst
    return reg


def make_calibrated_model(job: dict, types: list[str], onto: dict, encoder):
    """Builds OntoSpan (none / implicit / explicit / explicit_onto / sgcn / sigat)
    or external baselines (global_pointer / biaffine / bert_crf).
    Enforces strict assertions on every graph perturbation and records
    `model._perturbation_audit` so no perturbation can silently fall back to `real`."""
    orig_tmutex_names = list(onto.get("tmutex", []))
    orig_imutex_names = list(onto.get("imutex", []))

    j_build = dict(job)
    is_explicit_onto = job["mode"] == "explicit_onto"
    if is_explicit_onto:
        j_build["mode"] = "explicit"
    req_perturb = job.get("perturb", "real")
    if req_perturb in ("flipped_sign", "anchors_only_no_me"):
        j_build["perturb"] = "real"
    model = adapter.make_model(j_build, types, onto, encoder)
    if not hasattr(model, "mode"):
        model.mode = j_build["mode"]
    model._use_joint_onto_loss = is_explicit_onto

    # Keep original type_mutex index list for geometry logging even when edges are perturbed
    ti = getattr(model, "t2i", {})
    model._orig_type_mutex = [(ti[a], ti[b]) for a, b in orig_tmutex_names if a in ti and b in ti]

    flipped_edges = 0
    removed_neg_edges = 0
    if req_perturb == "flipped_sign":
        assert hasattr(model, "type_mutex") and hasattr(model, "type_attract"), "flipped_sign requires OntoSpan type graph"
        assert hasattr(model, "pos_nbr") and hasattr(model, "neg_nbr"), "flipped_sign requires pos_nbr/neg_nbr"
        pairs = list(model.type_mutex)
        assert len(pairs) > 0, f"flipped_sign requested on domain={job.get('domain')} with zero type_mutex edges"
        for a, b in pairs:
            if b in model.neg_nbr[a]:
                model.neg_nbr[a].remove(b)
            if a in model.neg_nbr[b]:
                model.neg_nbr[b].remove(a)
            if b not in model.pos_nbr[a]:
                model.pos_nbr[a].append(b)
            if a not in model.pos_nbr[b]:
                model.pos_nbr[b].append(a)
            flipped_edges += 1
        # Also flip inside type_mutex / type_attract so `implicit` ontology_loss flips sign too!
        if job["mode"] in ("implicit", "explicit_onto"):
            existing_att = {(min(a, b), max(a, b)) for a, b, _ in model.type_attract}
            for a, b in pairs:
                if (min(a, b), max(a, b)) not in existing_att:
                    model.type_attract.append((a, b, legacy.W_MUTEX))
            model.type_mutex = []
        assert flipped_edges == len(pairs) and flipped_edges > 0
    elif req_perturb == "anchors_only_no_me":
        assert hasattr(model, "anchor") and model.anchor is not None and getattr(model, "M", 0) > 0, (
            "anchors_only_no_me requires concept anchors to remain present"
        )
        assert hasattr(model, "neg_nbr"), "anchors_only_no_me requires neg_nbr"
        removed_neg_edges = sum(len(x) for x in model.neg_nbr) // 2
        assert removed_neg_edges > 0, "anchors_only_no_me found zero negative edges to remove"
        model.neg_nbr = [[] for _ in model.neg_nbr]
        if hasattr(model, "inst_mutex"):
            model.inst_mutex = []
    elif req_perturb == "removed" and hasattr(model, "neg_nbr"):
        assert len(getattr(model, "type_mutex", [])) == 0, "removed perturbation failed to clear type_mutex"
        assert len(getattr(model, "inst_mutex", [])) == 0, "removed perturbation failed to clear inst_mutex"
        assert sum(len(x) for x in model.neg_nbr) == 0, "removed perturbation failed to clear neg_nbr"
        removed_neg_edges = len(orig_tmutex_names) + len(orig_imutex_names)

    model._perturbation_audit = dict(
        requested=req_perturb,
        mode=job["mode"],
        orig_tmutex=len(orig_tmutex_names),
        orig_imutex=len(orig_imutex_names),
        active_tmutex=len(getattr(model, "type_mutex", [])),
        active_imutex=len(getattr(model, "inst_mutex", [])),
        active_pos_edges=sum(len(x) for x in getattr(model, "pos_nbr", [])) // 2,
        active_neg_edges=sum(len(x) for x in getattr(model, "neg_nbr", [])) // 2,
        flipped_edges=flipped_edges,
        removed_neg_edges=removed_neg_edges,
        anchor_count=getattr(model, "M", 0),
        score_anchors=bool(job.get("score_anchors", False)),
    )

    if job.get("score_anchors", False) and hasattr(model, "score_anchors"):
        model.score_anchors = True

    identity_wbi = bool(job.get("identity_wbi", False))
    scale_logits = bool(job.get("scale_logits", False))
    if identity_wbi and hasattr(model, "Wbi"):
        model._identity_wbi = True
        model.Wbi.requires_grad_(False)
        with torch.no_grad():
            model.Wbi.copy_(torch.eye(model.Wbi.size(0), device=model.Wbi.device, dtype=model.Wbi.dtype))
        model.score_with = MethodType(_scaled_score_with, model)
    elif scale_logits and hasattr(model, "Wbi"):
        model._identity_wbi = False
        model.score_with = MethodType(_scaled_score_with, model)

    if job.get("freeze_span_proj", False) and hasattr(model, "span_proj"):
        d_out = model.Wbi.size(0)
        class _IdentitySpanSlice(nn.Module):
            def __init__(self, d: int):
                super().__init__()
                self.d = d
            def forward(self, x):
                return x[..., : self.d]
        model.span_proj = _IdentitySpanSlice(d_out)

    return model


# -----------------------------------------------------------------------------
# Evaluation & decoding (span models + BertCRF)
# -----------------------------------------------------------------------------

@torch.no_grad()
def compute_span_centroid_geometry(model, rows, types: list[str], onto: dict, device: str, bs: int) -> dict | None:
    """Measure empirical Transformer span-representation geometry (centroid cosine)
    between live type-level ME pairs (e.g., 犯罪嫌疑人 vs 受害人) and vs non-entity null."""
    tmutex_pairs = list(onto.get("tmutex", [])) if onto else []
    if not tmutex_pairs or getattr(model, "mode", None) in ("bert_crf", "global_pointer", "biaffine") or not hasattr(model, "Wbi"):
        return None
    target_types = {t for pair in tmutex_pairs for t in pair}
    sums = {t: None for t in target_types}
    counts = {t: 0 for t in target_types}
    norm_sums = {t: None for t in target_types}
    null_sum = None
    null_cnt = 0

    model.eval()
    for start in range(0, len(rows), bs):
        batch = rows[start : start + bs]
        reps_list, offs_list = model.encoder([t for t, _ in batch])
        for (_, gold), reps, offs in zip(batch, reps_list, offs_list):
            if len(reps) == 0:
                continue
            a, b, w = adapter.indices(model, len(reps), reps.device)
            if not len(a):
                continue
            spans = [(offs[i][0], offs[q][1]) for i, q in zip(a.tolist(), b.tolist())]
            s2idx = {sp: idx for idx, sp in enumerate(spans)}
            gold_span_set = {(s, e) for s, e, _ in gold}
            sreps = adapter.features(model, reps, a, b, w)
            for s, e, t in gold:
                if t in target_types and (s, e) in s2idx:
                    v = sreps[s2idx[(s, e)]].detach().cpu().float()
                    sums[t] = v.clone() if sums[t] is None else (sums[t] + v)
                    vn = F.normalize(v.unsqueeze(0), dim=1).squeeze(0)
                    norm_sums[t] = vn.clone() if norm_sums[t] is None else (norm_sums[t] + vn)
                    counts[t] += 1
            # Sample up to 16 non-entity spans per sentence for null centroid
            null_idxs = [i for i, sp in enumerate(spans) if sp not in gold_span_set][:16]
            if null_idxs:
                nv = sreps[null_idxs].detach().cpu().float().sum(dim=0)
                null_sum = nv.clone() if null_sum is None else (null_sum + nv)
                null_cnt += len(null_idxs)

    null_c = (null_sum / null_cnt) if (null_sum is not None and null_cnt > 0) else None
    out = {}
    for a_t, b_t in tmutex_pairs:
        if counts[a_t] > 0 and counts[b_t] > 0:
            ca = sums[a_t] / counts[a_t]
            cb = sums[b_t] / counts[b_t]
            c_cos = float(F.cosine_similarity(ca.unsqueeze(0), cb.unsqueeze(0)))
            na = norm_sums[a_t] / counts[a_t]
            nb = norm_sums[b_t] / counts[b_t]
            mp_cos = float(torch.dot(na, nb))
            entry = dict(
                pair=[a_t, b_t],
                n_a=counts[a_t],
                n_b=counts[b_t],
                centroid_cos=round(c_cos, 4),
                mean_pairwise_cos=round(mp_cos, 4),
            )
            if null_c is not None:
                entry["a_vs_null_cos"] = round(float(F.cosine_similarity(ca.unsqueeze(0), null_c.unsqueeze(0))), 4)
                entry["b_vs_null_cos"] = round(float(F.cosine_similarity(cb.unsqueeze(0), null_c.unsqueeze(0))), 4)
            out[f"{a_t}__vs__{b_t}"] = entry
    return out or None


@torch.no_grad()
def predict_probs(model, rows, device: str, bs: int):
    model.eval()
    if getattr(model, "mode", None) == "bert_crf":
        outputs = []
        for start in range(0, len(rows), bs):
            batch = rows[start : start + bs]
            emissions, mask, offs_list, _ = model._emit([t for t, _ in batch])
            if emissions.size(0) == 0:
                continue
            mask[:, 0] = True
            paths = model.crf.decode(emissions, mask=mask)
            for (text, gold), offs, path in zip(batch, offs_list, paths):
                pred = model.decode_spans(path[: len(offs)], offs)
                outputs.append((text, gold, offs, pred))
        return outputs

    treps = model.type_representations()
    outputs = []
    for start in range(0, len(rows), bs):
        batch = rows[start : start + bs]
        reps_list, offs_list = model.encoder([t for t, _ in batch])
        for (text, gold), reps, offs in zip(batch, reps_list, offs_list):
            if len(reps) == 0:
                outputs.append((text, gold, [], [], [], [], []))
                continue
            a, b, w = adapter.indices(model, len(reps), reps.device)
            if not len(a):
                outputs.append((text, gold, [], [], [], [], []))
                continue
            spans = [(offs[i][0], offs[q][1]) for i, q in zip(a.tolist(), b.tolist())]
            logits = score_spans_fast(model, reps, a, b, w, treps)
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite evaluation logits")
            probs = F.softmax(logits, dim=1)
            argm = probs.argmax(dim=1)
            top_prob = probs.gather(1, argm.unsqueeze(1)).squeeze(1)
            ent_probs = probs[:, 1:]
            ent_max_p, ent_max_idx = ent_probs.max(dim=1)
            outputs.append(
                (
                    text,
                    gold,
                    spans,
                    argm.cpu().tolist(),
                    top_prob.cpu().tolist(),
                    (ent_max_idx + 1).cpu().tolist(),
                    ent_max_p.cpu().tolist(),
                )
            )
    return outputs


def decode_from_cached(cached_outputs, types, tau: float = 0.0, mode: str = "argmax_thresh", is_crf: bool = False):
    std_records = []
    reach_records = []
    gold_total = 0
    gold_reachable = 0

    if is_crf:
        for text, gold, offs, pred in cached_outputs:
            gold_set = set(map(tuple, gold))
            starts = {s for s, _ in offs}
            ends = {e for _, e in offs}
            reach_gold = {(a, b, l) for (a, b, l) in gold_set if a in starts and b in ends}
            gold_total += len(gold_set)
            gold_reachable += len(reach_gold)
            std_records.append(metrics.record(text, gold_set, pred))
            reach_records.append(metrics.record(text, reach_gold, pred))
    else:
        for text, gold, spans, argm, top_p, ent_idx, ent_p in cached_outputs:
            pred = set()
            if mode == "argmax_thresh":
                for (a, b), lab, p in zip(spans, argm, top_p):
                    if lab != 0 and p >= tau:
                        pred.add((a, b, types[lab]))
            elif mode == "entity_prob":
                for (a, b), lab, p in zip(spans, ent_idx, ent_p):
                    if p >= tau:
                        pred.add((a, b, types[lab]))
            else:
                raise ValueError(f"Unknown decode mode: {mode}")

            gold_set = set(map(tuple, gold))
            cand_set = set(spans)
            reach_gold = {(a, b, l) for (a, b, l) in gold_set if (a, b) in cand_set}
            gold_total += len(gold_set)
            gold_reachable += len(reach_gold)

            std_records.append(metrics.record(text, gold_set, pred))
            reach_records.append(metrics.record(text, reach_gold, pred))

    std_m = metrics.summarize(std_records)
    reach_m = metrics.summarize(reach_records)
    cov = dict(
        gold=gold_total,
        candidate_reachable=gold_reachable,
        unreachable=gold_total - gold_reachable,
        reachable_pct=round(100.0 * gold_reachable / max(1, gold_total), 2),
    )
    return std_m, reach_m, std_records, cov


def calibrate_tau_on_dev(cached_dev, types, tau_grid=None, is_crf: bool = False):
    """Bidirectional threshold calibration over max entity probability
    (1 - p_null proxy via max_{k>=1} p(k|s)): handles BOTH over-prediction
    (tau > 0.5) and low-resource under-recall (tau < 0.5)."""
    if is_crf:
        std_m, reach_m, _, _ = decode_from_cached(cached_dev, types, tau=0.0, is_crf=True)
        return 0.0, std_m["F1"], [dict(tau=0.0, F1=round(std_m["F1"], 5), P=round(std_m["P"], 5), R=round(std_m["R"], 5), reach_F1=round(reach_m["F1"], 5))]
    tau_grid = tau_grid or DEFAULT_TAU_GRID
    best_tau = 0.50
    best_f1 = -1.0
    curve = []
    for tau in tau_grid:
        std_m, reach_m, _, _ = decode_from_cached(cached_dev, types, tau=tau, mode="entity_prob")
        curve.append(dict(tau=tau, F1=round(std_m["F1"], 5), P=round(std_m["P"], 5), R=round(std_m["R"], 5), reach_F1=round(reach_m["F1"], 5)))
        if std_m["F1"] > best_f1:
            best_f1 = std_m["F1"]
            best_tau = tau
    return best_tau, best_f1, curve


def compute_error_breakdown(records: list[dict], onto: dict | None = None) -> dict:
    """Decompose span-level errors into TP, FP, FN, boundary-right/type-wrong,
    and directional live ME-pair confusion (e.g. 犯罪嫌疑人 <-> 受害人)."""
    tp = fp = fn = br_tw = 0
    tmutex_pairs = list(onto.get("tmutex", [])) if onto else []
    pair_stats = {
        f"{a}__vs__{b}": dict(pair=[a, b], gold_a=0, gold_b=0, a_to_b=0, b_to_a=0, fn_a=0, fn_b=0, other_type_err_a=0, other_type_err_b=0)
        for a, b in tmutex_pairs
    }
    for r in records:
        gold = set(tuple(e) for e in r["gold"])
        pred = set(tuple(e) for e in r["predicted"])
        tp += len(gold & pred)
        fp_set = pred - gold
        fn_set = gold - pred
        fp += len(fp_set)
        fn += len(fn_set)
        gold_spans = {(s, e) for s, e, _ in gold}
        br_tw += sum(1 for s, e, _ in fp_set if (s, e) in gold_spans)

        if tmutex_pairs:
            pred_by_span = {}
            for s, e, t in pred:
                pred_by_span.setdefault((s, e), set()).add(t)
            for a, b in tmutex_pairs:
                ps = pair_stats[f"{a}__vs__{b}"]
                for s, e, t in gold:
                    if t == a:
                        ps["gold_a"] += 1
                        if (s, e, a) not in pred:
                            ptypes = pred_by_span.get((s, e), set())
                            if b in ptypes:
                                ps["a_to_b"] += 1
                            elif ptypes:
                                ps["other_type_err_a"] += 1
                            else:
                                ps["fn_a"] += 1
                    elif t == b:
                        ps["gold_b"] += 1
                        if (s, e, b) not in pred:
                            ptypes = pred_by_span.get((s, e), set())
                            if a in ptypes:
                                ps["b_to_a"] += 1
                            elif ptypes:
                                ps["other_type_err_b"] += 1
                            else:
                                ps["fn_b"] += 1
    out = dict(
        tp=tp,
        fp=fp,
        fn=fn,
        boundary_right_type_wrong=br_tw,
        type_error_share_of_fp=round(100.0 * br_tw / max(1, fp), 2),
    )
    if pair_stats:
        out["live_me_confusion"] = {k: v for k, v in pair_stats.items() if (v["gold_a"] + v["gold_b"]) > 0}
    return out


# -----------------------------------------------------------------------------
# Training loop (span models + BertCRF)
# -----------------------------------------------------------------------------

def _train_epoch_crf(model, data, optim, scheduler, device: str, bs: int, accum: int, grad_clip: float):
    model.train()
    order = list(range(len(data)))
    random.shuffle(order)
    n_batches = (len(data) + bs - 1) // bs
    total_loss = 0.0
    pending = 0
    optim.zero_grad()

    for bi, k in enumerate(range(0, len(data), bs)):
        batch = [data[i] for i in order[k : k + bs]]
        emissions, mask, offs_list, _ = model._emit([t for t, _ in batch])
        if emissions.size(0) == 0 or not mask.any():
            continue
        Tmax = emissions.size(1)
        tags = torch.zeros(len(batch), Tmax, dtype=torch.long, device=device)
        for b_idx, ((_, gold), offs) in enumerate(zip(batch, offs_list)):
            for i, v in enumerate(model.bio_labels(offs, gold)):
                tags[b_idx, i] = v
        mask[:, 0] = True
        loss = -model.crf(emissions, tags, mask=mask, reduction="mean")
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite CRF loss")
        total_loss += float(loss.detach())
        (loss / accum).backward()
        pending += 1

        if ((bi + 1) % accum == 0 or bi + 1 == n_batches) and pending:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optim.step()
            if scheduler is not None:
                scheduler.step()
            optim.zero_grad()
            pending = 0

    return total_loss / max(1, n_batches)


def train_epoch_calibrated(
    model,
    data,
    optim,
    scheduler,
    device: str,
    w_null: float = 1.0,
    rho: int = 0,
    lam: float = 0.1,
    gamma: float = 1.0,
    bs: int = 8,
    accum: int = 1,
    grad_clip: float = 0.0,
):
    if getattr(model, "mode", None) == "bert_crf":
        return _train_epoch_crf(model, data, optim, scheduler, device=device, bs=bs, accum=accum, grad_clip=grad_clip)

    model.train()
    cew = torch.ones(model.K, device=device)
    cew[0] = float(w_null)
    order = list(range(len(data)))
    random.shuffle(order)
    n_batches = (len(data) + bs - 1) // bs
    total_loss = 0.0
    pending = 0
    optim.zero_grad()

    for bi, k in enumerate(range(0, len(data), bs)):
        batch = [data[i] for i in order[k : k + bs]]
        reps_list, offs_list = model.encoder([t for t, _ in batch])
        treps = model.type_representations()
        logits_all, ys = [], []

        for (text, gold), reps, offs in zip(batch, reps_list, offs_list):
            if len(reps) == 0:
                continue
            a, b, w = adapter.indices(model, len(reps), device)
            if not len(a):
                continue
            spans = [(offs[i][0], offs[q][1]) for i, q in zip(a.tolist(), b.tolist())]
            y = legacy.gold_token_spans(spans, gold, model.t2i).to(device)
            if rho and rho > 0:
                pos = (y != 0).nonzero(as_tuple=True)[0]
                neg = (y == 0).nonzero(as_tuple=True)[0]
                n_keep = max(1, int(rho * max(1, len(pos))))
                keep = neg[torch.randperm(len(neg), device=device)[:n_keep]]
                sel = torch.cat([pos, keep])
                logits_all.append(score_spans_fast(model, reps, a[sel], b[sel], w[sel], treps))
                ys.append(y[sel])
            else:
                logits_all.append(score_spans_fast(model, reps, a, b, w, treps))
                ys.append(y)

        if logits_all:
            loss = F.cross_entropy(torch.cat(logits_all), torch.cat(ys), weight=cew)
            if getattr(model, "mode", None) == "implicit":
                loss = loss + lam * model.ontology_loss(gamma=gamma)
            elif getattr(model, "_use_joint_onto_loss", False):
                loss = loss + lam * joint_explicit_ontology_loss(model, gamma=gamma)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite epoch loss")
            total_loss += float(loss.detach())
            (loss / accum).backward()
            pending += 1

        if ((bi + 1) % accum == 0 or bi + 1 == n_batches) and pending:
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optim.step()
            if scheduler is not None:
                scheduler.step()
            optim.zero_grad()
            pending = 0

    return total_loss / max(1, n_batches)


def prototype_geometry(model):
    """Logs raw prototype cosine, post-GNN effective cosine, AND effective
    decision-direction cosine cos(W_bi h_a, W_bi h_b) to directly monitor
    W_bi gauge absorption (R3-C2)."""
    if not hasattr(model, "type_emb"):
        return {}
    was = model.training
    model.eval()
    with torch.no_grad():
        raw_w = model.type_emb.weight
        h_w = model.type_representations()
        raw = F.normalize(raw_w, dim=1)
        h = F.normalize(h_w, dim=1)
        if hasattr(model, "Wbi") and not getattr(model, "_identity_wbi", False):
            # score(s, t) = s^T (W_bi h_t) + b_t -> effective decision direction is W_bi @ h_t
            eff_dir = F.normalize(h_w @ model.Wbi.t(), dim=1)
        else:
            eff_dir = h
        pair_list = getattr(model, "_orig_type_mutex", model.type_mutex)
        pairs = [
            dict(
                pair=[model.types[a], model.types[b]],
                raw_cos=round(float((raw[a] * raw[b]).sum()), 5),
                effective_cos=round(float((h[a] * h[b]).sum()), 5),
                scorer_cos=round(float((eff_dir[a] * eff_dir[b]).sum()), 5),
            )
            for a, b in pair_list
        ]
        reg = float(joint_explicit_ontology_loss(model)) if getattr(model, "_use_joint_onto_loss", False) else float(model.ontology_loss())
    model.train(was)
    return dict(type_pairs=pairs, ontology_regularizer=round(reg, 5))


def build_optimizer_and_scheduler(
    model,
    lr: float,
    lr_head: float | None = None,
    lr_type: float | None = None,
    total_steps: int = 0,
    warmup_ratio: float = 0.0,
):
    """Default matches v16 worker.py:128 exactly: AdamW(params, lr=2e-5, wd=0.01),
    no scheduler unless warmup_ratio > 0."""
    enc_ids = {id(p) for p in model.encoder.parameters()}
    type_params = []
    if lr_type is not None and hasattr(model, "type_emb"):
        type_params.append(model.type_emb.weight)
        if getattr(model, "anchor", None) is not None:
            type_params.append(model.anchor)
    type_ids = {id(p) for p in type_params}

    enc_params = [p for p in model.parameters() if p.requires_grad and id(p) in enc_ids and id(p) not in type_ids]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in enc_ids and id(p) not in type_ids]
    type_params = [p for p in type_params if p.requires_grad]

    if lr_head is None and not type_params:
        # Exact single-group AdamW matching v16 worker.py
        optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    else:
        groups = []
        if enc_params:
            groups.append({"params": enc_params, "lr": lr})
        if head_params:
            groups.append({"params": head_params, "lr": lr_head if lr_head is not None else lr})
        if type_params:
            groups.append({"params": type_params, "lr": lr_type})
        optim = torch.optim.AdamW(groups, weight_decay=0.01)

    if warmup_ratio and warmup_ratio > 0 and total_steps > 0:
        warmup_steps = max(1, int(total_steps * warmup_ratio))

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    else:
        scheduler = None
    return optim, scheduler


def compute_anchor_mention_metrics(records, onto: dict):
    """Computes exact-match micro-F1 restricted strictly to ontology-defined
    instance-level anchor concepts under their parent type (H4 endpoint,
    eliminating dilution from 95% non-anchor spans)."""
    imutex = onto.get("imutex", [])
    parent = onto.get("parent")
    if not imutex or not parent:
        return None
    anchor_set = {x for p in imutex for x in p}
    tp = fp = fn = gold_cnt = 0
    for r in records:
        text = r["text"]
        g_anc = {(a, b, l) for a, b, l in r["gold"] if l == parent and text[a:b] in anchor_set}
        p_anc = {(a, b, l) for a, b, l in r["predicted"] if l == parent and text[a:b] in anchor_set}
        gold_cnt += len(g_anc)
        tp += len(g_anc & p_anc)
        fp += len(p_anc - g_anc)
        fn += len(g_anc - p_anc)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
    return dict(P=p, R=rec, F1=f1, tp=tp, fp=fp, fn=fn, gold_anchors=gold_cnt)


def _split_content_digest(train_rows, dev_rows, eval_rows) -> str:
    import hashlib
    h = hashlib.sha256()
    for tag, rows in (("train", train_rows), ("dev", dev_rows), ("eval", eval_rows)):
        h.update(f"=={tag}:{len(rows)}==\n".encode("utf-8"))
        for txt, ents in rows:
            h.update(txt.encode("utf-8"))
            h.update(b"\t")
            h.update(json.dumps(ents, ensure_ascii=False).encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def _job_fingerprint(job: dict, split_audit: dict, is_stub: bool, data_digest: str, exec_device: str = "cuda") -> str:
    import hashlib
    payload = dict(
        job=job,
        splits={k: v for k, v in split_audit.items() if not k.startswith("_")},
        is_stub=is_stub,
        data_digest=data_digest,
        exec_device=exec_device,
    )
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def verify_completed_run(
    run_dir: Path,
    expected_encoder: str | None = None,
    expected_revision: str | None = None,
    allow_stub: bool = False,
    expected_data_digest: str | None = None,
    expected_job_fields: dict | None = None,
) -> dict | None:
    """Shared completion verifier for resume, Stage 1 lock, and Stage 2/3 analysis.
    Verifies COMPLETE.json + result.json integrity, job_fingerprint parity, mandatory
    result_sha256, data_digest consistency, non-stub provenance (unless allow_stub=True),
    pinned encoder + revision, and expected job hyperparameters."""
    import hashlib
    comp_path = run_dir / "COMPLETE.json"
    res_path = run_dir / "result.json"
    if not comp_path.exists() or not res_path.exists():
        return None
    try:
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        res_bytes = res_path.read_bytes()
        res = json.loads(res_bytes.decode("utf-8"))
    except Exception:
        return None
    fp_comp = comp.get("job_fingerprint")
    fp_res = res.get("runtime", {}).get("job_fingerprint")
    if not fp_comp or fp_comp != fp_res:
        return None
    res_sha = comp.get("result_sha256")
    if not res_sha or hashlib.sha256(res_bytes).hexdigest() != res_sha:
        return None
    dd_comp = comp.get("data_digest")
    dd_res = res.get("runtime", {}).get("data_digest")
    if not dd_comp or dd_comp != dd_res:
        return None
    if expected_data_digest is not None and dd_comp != expected_data_digest:
        return None
    if not allow_stub:
        if comp.get("is_stub", False) or res.get("runtime", {}).get("resolved_snapshot") == "stub":
            return None
    if expected_encoder is not None and res.get("job", {}).get("encoder") != expected_encoder:
        return None
    if expected_revision is not None and res.get("job", {}).get("encoder_revision") != expected_revision:
        return None
    if expected_job_fields:
        job_dict = res.get("job", {})
        for k, v in expected_job_fields.items():
            if job_dict.get(k) != v:
                return None
    return res


def run_single_job(
    job: dict,
    out_dir: Path,
    device: str = "cuda",
    data_tuple=None,
    onto_override=None,
    encoder_factory=None,
):
    import hashlib
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows, dev_rows, eval_rows, type_rows, split_audit = data_tuple
    is_stub = encoder_factory is not None
    exec_dev = "cuda" if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    data_digest = _split_content_digest(train_rows, dev_rows, eval_rows)
    fp = _job_fingerprint(job, split_audit, is_stub=is_stub, data_digest=data_digest, exec_device=exec_dev)
    cached = verify_completed_run(out_dir, allow_stub=is_stub, expected_data_digest=data_digest)
    if cached is not None and cached.get("runtime", {}).get("job_fingerprint") == fp:
        return cached

    t0 = time.perf_counter()
    if device == "cuda" and torch.cuda.is_available():
        # Enforce strict IEEE-754 fp32 on Ada/Ampere GPUs (disable TF32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")
    onto = copy.deepcopy(onto_override) if onto_override is not None else legacy.load_ontology(job["domain"])
    types = legacy.build_types(type_rows, onto)

    legacy.set_seed(job["seed"])
    if encoder_factory is not None:
        encoder = encoder_factory().to(device)
    else:
        encoder = load_hf_encoder(
            job["encoder"],
            revision=job.get("encoder_revision"),
            max_length=job.get("max_length", 256),
        ).to(device)

    model = make_calibrated_model(job, types, onto, encoder).to(device)
    is_crf = getattr(model, "mode", None) == "bert_crf"
    initial_geom = prototype_geometry(model)

    steps_per_epoch = math.ceil(math.ceil(len(train_rows) / job["batch_size"]) / job["accum"])
    total_steps = steps_per_epoch * job["max_epochs"]
    optim, scheduler = build_optimizer_and_scheduler(
        model,
        lr=job["lr"],
        lr_head=job.get("lr_head"),
        lr_type=job.get("lr_type"),
        total_steps=total_steps,
        warmup_ratio=job.get("warmup_ratio", 0.0),
    )

    fixed_tau = job.get("fixed_tau", 0.0)
    best_dev_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    stopped_early = False
    history = []

    for ep in range(1, job["max_epochs"] + 1):
        ep_t0 = time.perf_counter()
        loss = train_epoch_calibrated(
            model,
            train_rows,
            optim,
            scheduler,
            device=device,
            w_null=job["w_null"],
            rho=job["rho"],
            lam=job["lam"],
            gamma=job["gamma"],
            bs=job["batch_size"],
            accum=job["accum"],
            grad_clip=job.get("grad_clip", 0.0),
        )
        if device == "cuda":
            torch.cuda.synchronize()
        train_secs = time.perf_counter() - ep_t0

        eval_t0 = time.perf_counter()
        cached_dev = predict_probs(model, dev_rows, device=device, bs=job["batch_size"])
        dev_m_fixed, dev_reach_fixed, _, _ = decode_from_cached(cached_dev, types, tau=fixed_tau, is_crf=is_crf)
        if job.get("tune_tau_during_es", False) and not is_crf:
            ep_tau, ep_f1, _ = calibrate_tau_on_dev(cached_dev, types)
            monitored = ep_f1
        else:
            ep_tau = fixed_tau
            monitored = dev_m_fixed["F1"]
        eval_secs = time.perf_counter() - eval_t0

        history.append(
            dict(
                epoch=ep,
                loss=round(loss, 5),
                dev_fixed=dev_m_fixed,
                dev_reach_fixed=dev_reach_fixed,
                dev_monitored_f1=round(monitored, 5),
                dev_ep_tau=ep_tau,
                train_secs=round(train_secs, 2),
                eval_secs=round(eval_secs, 2),
            )
        )
        print(
            f"[{now()}] {job['id']} ep {ep}/{job['max_epochs']} "
            f"loss={loss:.4f} dev_F1={dev_m_fixed['F1']:.4f} (P={dev_m_fixed['P']:.3f} R={dev_m_fixed['R']:.3f}) "
            f"({train_secs:.1f}s)",
            flush=True,
        )

        if monitored > best_dev_f1 + 1e-6 or best_state is None:
            best_dev_f1 = monitored
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if job.get("patience") and no_improve >= job["patience"]:
                stopped_early = True
                break

    model.load_state_dict(best_state)
    best_geom = prototype_geometry(model)
    span_centroid_geom = compute_span_centroid_geometry(model, eval_rows, types, onto, device=device, bs=job["batch_size"])

    cached_dev = predict_probs(model, dev_rows, device=device, bs=job["batch_size"])
    cached_test = predict_probs(model, eval_rows, device=device, bs=job["batch_size"])

    dev_fixed, dev_reach_fixed, _, dev_cov = decode_from_cached(cached_dev, types, tau=fixed_tau, is_crf=is_crf)
    tau_star, _, tau_curve = calibrate_tau_on_dev(cached_dev, types, is_crf=is_crf)
    dev_cal, _, _, _ = decode_from_cached(cached_dev, types, tau=tau_star, mode="entity_prob", is_crf=is_crf)

    test_fixed, test_reach_fixed, test_fixed_records, test_cov = decode_from_cached(cached_test, types, tau=fixed_tau, is_crf=is_crf)
    test_cal, test_reach_cal, test_cal_records, _ = decode_from_cached(cached_test, types, tau=tau_star, mode="entity_prob", is_crf=is_crf)
    anchor_metrics = compute_anchor_mention_metrics(test_fixed_records, onto)
    error_breakdown = compute_error_breakdown(test_fixed_records, onto=onto)

    # Zero-cost train+dev overlap-free test slice (excludes exact train-test AND dev-test text overlaps)
    train_text_set = {txt for txt, _ in train_rows}
    train_dev_text_set = train_text_set | {txt for txt, _ in dev_rows}
    n_train_overlap = sum(1 for txt, _ in eval_rows if txt in train_text_set)
    dedup_idx = [i for i, (txt, _) in enumerate(eval_rows) if txt not in train_dev_text_set]
    n_overlap = len(eval_rows) - len(dedup_idx)
    if n_overlap > 0 and dedup_idx:
        cached_dedup = [cached_test[i] for i in dedup_idx]
        test_dedup_raw, _, _, _ = decode_from_cached(cached_dedup, types, tau=fixed_tau, is_crf=is_crf)
    else:
        test_dedup_raw = test_fixed

    capped300_idx = split_audit.get("_capped300_indices")
    if capped300_idx is not None:
        cached_300 = [cached_test[i] for i in capped300_idx]
        test_c300_raw, test_c300_reach, _, _ = decode_from_cached(cached_300, types, tau=fixed_tau, is_crf=is_crf)
    else:
        test_c300_raw, test_c300_reach = None, None

    clean_split_audit = {k: v for k, v in split_audit.items() if not k.startswith("_")}
    result = dict(
        job=job,
        splits=clean_split_audit,
        perturbation_audit=getattr(model, "_perturbation_audit", {}),
        types=types,
        best_epoch=best_epoch,
        epochs_run=len(history),
        stopped_early=stopped_early,
        fixed_tau=fixed_tau,
        tau_star=tau_star,
        dev_raw=dev_fixed,
        dev_calibrated=dev_cal,
        dev_tau_curve=tau_curve,
        dev_coverage=dev_cov,
        test_raw=test_fixed,
        test_reach_raw=test_reach_fixed,
        test_per_type_raw=metrics.per_type(test_fixed_records),
        test_error_breakdown_raw=error_breakdown,
        test_anchor_mentions_raw=anchor_metrics,
        test_dedup_raw=test_dedup_raw,
        n_train_test_overlap=n_train_overlap,
        n_train_dev_test_overlap=n_overlap,
        test_capped300_raw=test_c300_raw,
        test_capped300_reach=test_c300_reach,
        test_calibrated=test_cal,
        test_reach_calibrated=test_reach_cal,
        test_per_type_calibrated=metrics.per_type(test_cal_records),
        test_coverage=test_cov,
        geometry=dict(initial=initial_geom, best=best_geom, test_span_centroids=span_centroid_geom),
        history=history,
        runtime=dict(
            total_seconds=round(time.perf_counter() - t0, 2),
            python=platform.python_version(),
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "cpu",
            resolved_snapshot=Path(str(getattr(encoder, "resolved_snapshot", "stub"))).name,
            job_fingerprint=fp,
            data_digest=data_digest,
            is_stub=is_stub,
        ),
    )

    dump_json(out_dir / "result.json", result)
    res_sha = hashlib.sha256((out_dir / "result.json").read_bytes()).hexdigest()
    dump_json(
        out_dir / "COMPLETE.json",
        dict(
            id=job["id"],
            done_at=now(),
            best_epoch=best_epoch,
            tau_star=tau_star,
            encoder=job.get("encoder"),
            encoder_revision=job.get("encoder_revision"),
            is_stub=is_stub,
            data_digest=data_digest,
            job_fingerprint=fp,
            result_sha256=res_sha,
        ),
    )
    print(
        f"[{now()}] DONE {job['id']}: best_ep={best_epoch}/{job['max_epochs']} "
        f"F1={test_fixed['F1']:.4f} (reach={test_reach_fixed['F1']:.4f}, P={test_fixed['P']:.3f}, R={test_fixed['R']:.3f}) | "
        f"dev-tau*={tau_star:.2f}->cal_F1={test_cal['F1']:.4f}",
        flush=True,
    )
    return result


# -----------------------------------------------------------------------------
# Seed-level paired statistical inference (exact sign-flip, CI, MDE, TOST)
# -----------------------------------------------------------------------------

def exact_sign_flip_p(diffs) -> float:
    n = len(diffs)
    obs = abs(sum(diffs))
    if n <= 16:
        ge = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = abs(sum(s * d for s, d in zip(signs, diffs)))
            if val >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(2026)
    ge = 0
    reps = 10000
    for _ in range(reps):
        val = abs(sum((1.0 if rng.random() < 0.5 else -1.0) * d for d in diffs))
        if val >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (reps + 1)


def summarize_paired_diffs(diffs_pts, tost_delta: float = 2.0):
    n = len(diffs_pts)
    mean = statistics.mean(diffs_pts)
    sd = statistics.stdev(diffs_pts) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    wins = sum(1 for d in diffs_pts if d > 0)
    p_raw = exact_sign_flip_p(diffs_pts)

    rng = random.Random(20261204)
    boots = sorted(sum(diffs_pts[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))
    ci95_boot = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]
    ci90_boot = [boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots))]]

    t95, t90, t80 = _T_CRIT.get(n, (1.96, 1.645, 0.842))
    ci95_t = [mean - t95 * se, mean + t95 * se]
    ci90_t = [mean - t90 * se, mean + t90 * se]
    mde80 = (t95 + t80) * se
    tost_margin = max(abs(ci90_t[0]), abs(ci90_t[1]))

    # Exact TOST p-value = max(p_lower, p_upper) using Student-t (no silent normal fallback)
    if se > 0 and n > 1:
        t_lo = (mean - (-tost_delta)) / se
        t_hi = (tost_delta - mean) / se
        from scipy import stats as _sp_stats
        p_lo = float(_sp_stats.t.sf(t_lo, df=n - 1))
        p_hi = float(_sp_stats.t.sf(t_hi, df=n - 1))
        tost_p = max(p_lo, p_hi)
    else:
        tost_p = 0.0 if abs(mean) < tost_delta else 1.0

    return dict(
        n=n,
        mean=round(mean, 2),
        mean_raw=mean,
        sd=round(sd, 2),
        se=round(se, 2),
        wins=f"{wins}/{n}",
        p_signflip=round(p_raw, 5),
        p_signflip_raw=p_raw,
        ci95_boot=[round(x, 2) for x in ci95_boot],
        ci90_boot=[round(x, 2) for x in ci90_boot],
        ci95_t=[round(x, 2) for x in ci95_t],
        ci90_t=[round(x, 2) for x in ci90_t],
        mde_80pct=round(mde80, 2),
        tost_min_margin_t=round(tost_margin, 2),
        tost_min_margin_t_raw=tost_margin,
        tost_p=round(tost_p, 5),
        tost_p_raw=tost_p,
        tost_equiv_at_delta=bool(tost_margin < tost_delta),
    )


def holm_adjust(rows, p_key="p_signflip", out_key="p_holm"):
    m = len(rows)
    running = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda r: r[p_key])):
        running = max(running, min(1.0, row[p_key] * (m - rank)))
        row[f"{out_key}_raw"] = running
        row[out_key] = round(running, 5)
    return rows
