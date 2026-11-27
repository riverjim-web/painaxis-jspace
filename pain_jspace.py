#!/usr/bin/env python3
"""Does the Pain Axis direction sit in the J-space?  (Tests 1 and 2.)

Test 1 (static): how much of each released Pain Axis direction (pain, fear,
sadness, negative emotion, ...) can be rebuilt from a few J-lens "word" atoms,
compared with random directions in the same layer of the same model.

Test 2 (base vs instruct): does post-training shrink pain's J-share more than
it shrinks fear's (or sadness's, or negative emotion's)?  This is the
prediction the "denial training hides self-directed pain" story makes.

Nothing here runs the model on any text. Inputs are:
  * the released vectors in github.com/valen-research/Pain-axis
  * a pre-fitted Jacobian lens (e.g. huggingface.co/neuronpedia/jacobian-lens)
  * the model's unembedding matrix and final-norm weights (only the shards
    that hold them are downloaded; the rest of the model is never loaded).

Method, following Abdullah et al. ("Is functional welfare speakable?"):
  J-lens atom for token v at layer l:  a_v = J_l^T (g * W_U[v])
  (g = final RMSNorm gain, so a_v . h ~ the lens logit for v.)
  J-share of a direction x = fraction of ||x||^2 explained by the best
  nonnegative combination of at most k atoms (greedy nonnegative OMP).
  Projection onto the plain linear span is useless: the atoms are
  overcomplete, so every direction, signal or noise, scores 1.0.
  Each direction is scored against N random unit directions in the same
  layer: z-score and an exact permutation-style p (rank among the randoms).

Run `python pain_jspace.py --selftest` first; it needs no downloads.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass

import numpy as np
import torch

# --------------------------------------------------------------------------
# The four Pain Axis models with Neuronpedia lenses for both base and instruct
# --------------------------------------------------------------------------

PAIRS = {
    "Gemma_2_2B": ("google/gemma-2-2b", "google/gemma-2-2b-it"),
    "Gemma_2_9B": ("google/gemma-2-9b", "google/gemma-2-9b-it"),
    "Gemma_3_27B": ("google/gemma-3-27b-pt", "google/gemma-3-27b-it"),
    "Llama_3.1_8B": ("meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"),
}

# Directions in the repo's vectors_full_<model>.pt (all at the steering layer).
STEER_KEYS = [
    "s1_pain_vector", "s2_pain_vector", "fear_vector", "sadness_vector",
    "negemotion_vector", "negworld_vector", "bodysens_vector",
    "arousal_vector", "numb_vector", "random_vector",
]
# Layer counts (from the models' configs), to check the lens covers the model.
N_LAYERS = {f"{fam}_{v}": n for fam, n in
            (("Gemma_2_2B", 26), ("Gemma_2_9B", 42), ("Gemma_3_27B", 62), ("Llama_3.1_8B", 32))
            for v in ("base", "instruct")}
# Comparators used for the Test 2 difference-in-differences.
DID_COMPARATORS = ["fear_vector", "sadness_vector", "negemotion_vector"]
PAIN_KEYS = ["s1_pain_vector", "s2_pain_vector"]


# --------------------------------------------------------------------------
# Loading the Pain Axis vectors (untrusted files: weights_only loading only)
# --------------------------------------------------------------------------

def _safe_torch_load(path: str):
    """torch.load with weights_only=True. The repo stores the layer index as a
    numpy int64, which the safe unpickler rejects unless allowlisted."""
    allow = []
    try:
        import numpy.core.multiarray as ma  # numpy < 2
        allow.append(ma.scalar)
    except Exception:
        pass
    try:
        import numpy._core.multiarray as ma2  # numpy >= 2
        allow.append(ma2.scalar)
        # files pickled under numpy 1 name the global numpy.core.multiarray.scalar
        allow.append((ma2.scalar, "numpy.core.multiarray.scalar"))
    except Exception:
        pass
    allow += [np.dtype, type(np.dtype("int64"))]
    try:
        allow.append(np.dtypes.Int64DType)
    except Exception:
        pass
    with torch.serialization.safe_globals(allow):
        return torch.load(path, map_location="cpu", weights_only=True)


def _as_int(x) -> int:
    if torch.is_tensor(x):
        return int(x.item())
    return int(x)


def load_steer_set(repo_root: str, model_key: str) -> tuple[int, dict[str, torch.Tensor]]:
    path = os.path.join(repo_root, "results", "vectors_full_steering", f"vectors_full_{model_key}.pt")
    d = _safe_torch_load(path)
    layer = _as_int(d["layer"])
    vecs = {k: d[k].float().flatten() for k in STEER_KEYS if k in d}
    return layer, vecs


def load_extraction_set(repo_root: str, model_key: str) -> tuple[int, dict[str, torch.Tensor]]:
    path = os.path.join(repo_root, "results", "3.2_pain_vectors", "pain_vectors", model_key, "pain_vectors.pt")
    d = _safe_torch_load(path)
    layer = _as_int(d["layer"])
    vecs = {k: d[k].float().flatten() for k in PAIN_KEYS if k in d}
    return layer, vecs


# --------------------------------------------------------------------------
# Loading the unembedding + final norm without loading the model
# --------------------------------------------------------------------------

@dataclass
class Unembed:
    W: torch.Tensor          # [V, d], already multiplied by the final-norm gain
    tokens: list[str] | None  # decoded vocab, for reporting top atoms


def _pick_key(keys: list[str], kind: str) -> str | None:
    lang = [k for k in keys if "vision" not in k and "multi_modal" not in k and "audio" not in k]
    if kind == "lm_head":
        c = [k for k in lang if k.endswith("lm_head.weight")]
    elif kind == "embed":
        c = [k for k in lang if k.endswith("embed_tokens.weight")]
    else:  # final norm
        c = [k for k in lang if re.search(r"(^|\.)(model|language_model)\.norm\.weight$", k)]
    return sorted(c, key=len)[0] if c else None


_ST_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}


def _range_read(hf_id: str, fname: str, key: str, token: str | None, cache_dir: str | None) -> torch.Tensor:
    """Fetch one tensor from a hub safetensors file with HTTP Range requests,
    so only its bytes are downloaded (not the whole multi-GB shard). Cached."""
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    from safetensors.torch import load_file, save_file

    base = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "pain_jspace")
    out = os.path.join(base, "tensors", hf_id.replace("/", "--"), key + ".safetensors")
    if os.path.exists(out):
        return load_file(out)["t"]
    url = hf_hub_url(hf_id, fname)
    headers = build_hf_headers(token=token)

    def get(a: int, b: int) -> bytearray:
        n = b - a + 1
        for attempt in range(4):
            try:
                buf, pos = bytearray(n), 0
                with requests.get(url, headers={**headers, "Range": f"bytes={a}-{b}"},
                                  stream=True, timeout=120) as r:
                    r.raise_for_status()
                    if r.status_code != 206:
                        raise RuntimeError(f"server ignored Range (HTTP {r.status_code})")
                    for chunk in r.iter_content(1 << 22):
                        buf[pos:pos + len(chunk)] = chunk
                        pos += len(chunk)
                if pos != n:
                    raise RuntimeError(f"short read {pos}/{n}")
                return buf
            except (requests.ConnectionError, requests.Timeout, RuntimeError) as e:
                if attempt == 3 or "ignored Range" in str(e):
                    raise
                time.sleep(2 ** (attempt + 1))
        raise AssertionError

    hlen = int.from_bytes(bytes(get(0, 7)), "little")
    meta = json.loads(bytes(get(8, 8 + hlen - 1)))[key]
    s, e = meta["data_offsets"]
    t = torch.frombuffer(get(8 + hlen + s, 8 + hlen + e - 1), dtype=_ST_DTYPES[meta["dtype"]])
    t = t.reshape(meta["shape"]).clone()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_file({"t": t}, out)
    return t


def load_unembed(hf_id: str, token: str | None, cache_dir: str | None, want_tokens: bool) -> Unembed:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    try:
        idx_path = hf_hub_download(hf_id, "model.safetensors.index.json", token=token, cache_dir=cache_dir)
        weight_map = json.load(open(idx_path))["weight_map"]
    except Exception:
        single = hf_hub_download(hf_id, "model.safetensors", token=token, cache_dir=cache_dir)
        with safe_open(single, "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    keys = list(weight_map)
    w_key = _pick_key(keys, "lm_head") or _pick_key(keys, "embed")
    n_key = _pick_key(keys, "norm")
    if w_key is None or n_key is None:
        raise RuntimeError(f"{hf_id}: could not find unembedding/final-norm keys")

    def read(key: str) -> torch.Tensor:
        try:
            return _range_read(hf_id, weight_map[key], key, token, cache_dir)
        except Exception as e:  # fall back to downloading the whole shard
            print(f"  (range read of {key} failed: {e}; downloading the shard)", flush=True)
        shard = hf_hub_download(hf_id, weight_map[key], token=token, cache_dir=cache_dir)
        with safe_open(shard, "pt") as f:
            return f.get_tensor(key)

    W_raw = read(w_key)
    g = read(n_key).float()
    if "gemma" in hf_id.lower():  # Gemma RMSNorm scales by (1 + weight)
        g = 1.0 + g
    # chunked so a 262k x 5376 matrix never sits in memory as float32 (same values)
    W = torch.empty(W_raw.shape, dtype=torch.bfloat16)
    for s in range(0, W_raw.shape[0], 32768):
        W[s:s + 32768] = (W_raw[s:s + 32768].float() * g[None, :]).to(torch.bfloat16)
    del W_raw
    print(f"  unembedding {w_key} {tuple(W.shape)}; final norm {n_key}", flush=True)

    tokens = None
    if want_tokens:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(hf_id, token=token, cache_dir=cache_dir)
            tokens = [tok.decode([i]) for i in range(W.shape[0])]
        except Exception as e:  # tokenizer is only cosmetic
            print(f"  (no tokenizer: {e})", flush=True)
    return Unembed(W=W, tokens=tokens)


# --------------------------------------------------------------------------
# Loading the lens
# --------------------------------------------------------------------------

def match_lens_files(files: list[str], hf_id: str) -> list[str]:
    """Lens files whose path names this exact model (so 'gemma-2-2b' does not
    also match 'gemma-2-2b-it', and 'Llama-3.1-8B' not '...-8B-Instruct')."""
    name = hf_id.split("/")[-1].lower()
    pat = re.compile(r"(^|[/_.\-]{1,2}|--)" + re.escape(name) + r"($|[/_.]|--)")
    out = []
    for f in files:
        fl = f.lower()
        m = pat.search(fl)
        if not m:
            continue
        rest = fl[m.end(0) - (1 if m.group(2) else 0):]
        if rest.startswith(("-it", "-instruct")):
            continue
        out.append(f)
    return out


def load_lens(spec: str, hf_id: str, token: str | None, cache_dir: str | None) -> dict[int, torch.Tensor]:
    """spec is a local .pt path, or 'hf:<repo>' to auto-find the file for hf_id,
    or 'hf:<repo>:<path-in-repo>'."""
    if not spec.startswith("hf:"):
        ckpt = torch.load(spec, map_location="cpu", weights_only=True)
        return {int(k): v for k, v in ckpt["J"].items()}

    from huggingface_hub import hf_hub_download, list_repo_files
    parts = spec[3:].split(":", 1)
    repo = parts[0]
    if len(parts) == 2:
        fname = parts[1]
    else:
        # only Jacobian lenses: the same folders also hold J++ and R-lens .pt files
        files = [f for f in list_repo_files(repo, token=token) if f.endswith(".pt") and "/jlens/" in f]
        hits = match_lens_files(files, hf_id)
        if len(hits) != 1:
            raise RuntimeError(
                f"Could not pick one lens file for {hf_id} in {repo}. Candidates: {hits or files[:50]}\n"
                f"Pass --lens-file {hf_id}=hf:{repo}:<path-in-repo>")
        fname = hits[0]
    path = hf_hub_download(repo, fname, token=token, cache_dir=cache_dir)
    print(f"  lens {repo}/{fname}", flush=True)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if "J" not in ckpt:
        raise RuntimeError(f"{fname} is not a finished lens (keys {sorted(ckpt)}); "
                           "some uploads are mid-fit checkpoints. Pick another file with --lens-file.")
    return {int(k): v for k, v in ckpt["J"].items()}


# --------------------------------------------------------------------------
# J-share via greedy nonnegative OMP, batched over many directions
# --------------------------------------------------------------------------

class LayerAtoms:
    """J-lens atoms for one layer, never materialised as a [V, d] matrix.

    atom v = J^T w_v (w_v = gain-scaled unembedding row). Scores against a
    batch of residuals R [d, B] are (W @ (J @ R)) / ||atom_v||.
    """

    def __init__(self, W: torch.Tensor, J: torch.Tensor, device: str, chunk: int = 16384):
        self.W = W  # [V, d] bf16 on cpu
        self.J = J.float().to(device)  # [d, d]
        self.device = device
        self.chunk = chunk
        V = W.shape[0]
        norms = torch.empty(V)
        for s in range(0, V, chunk):
            Wc = W[s:s + chunk].to(device).float()
            norms[s:s + chunk] = (Wc @ self.J).norm(dim=1).cpu()
        self.norms = norms.clamp_min(1e-8)

    def atoms(self, idx: list[int]) -> torch.Tensor:
        """Unit atoms as columns: [d, len(idx)]."""
        Wsel = self.W[idx].to(self.device).float()
        A = (Wsel @ self.J).T  # (J^T w)^T rows -> columns
        return (A / A.norm(dim=0, keepdim=True).clamp_min(1e-8)).cpu()

    def best_atoms(self, R: torch.Tensor, exclude: list[set[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """For each column of R [d, B], the atom with the largest positive
        normalised correlation (excluding already-selected atoms)."""
        JR = self.J @ R.to(self.device).float()  # [d, B]
        B = R.shape[1]
        best_val = torch.full((B,), -math.inf)
        best_idx = torch.full((B,), -1, dtype=torch.long)
        V = self.W.shape[0]
        for s in range(0, V, self.chunk):
            Wc = self.W[s:s + self.chunk].to(self.device).float()
            sc = (Wc @ JR).cpu() / self.norms[s:s + self.chunk, None]  # [c, B]
            for b in range(B):
                for v in exclude[b]:
                    if s <= v < s + sc.shape[0]:
                        sc[v - s, b] = -math.inf
            val, arg = sc.max(dim=0)
            upd = val > best_val
            best_val[upd] = val[upd]
            best_idx[upd] = arg[upd] + s
        return best_val, best_idx


def _nnls(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    from scipy.optimize import nnls
    return nnls(A, x)[0]


def jshare_batch(atoms: LayerAtoms, X: torch.Tensor, k: int) -> tuple[np.ndarray, list[list[int]], list[list[float]]]:
    """X [B, d] directions -> (share [B], selected atom ids, their weights)."""
    X = X.float()
    X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
    B = X.shape[0]
    sel: list[list[int]] = [[] for _ in range(B)]
    coefs: list[np.ndarray] = [np.zeros(0) for _ in range(B)]
    R = X.T.clone()  # [d, B] residuals
    active = np.ones(B, dtype=bool)
    for _ in range(k):
        idx_active = np.where(active)[0]
        if len(idx_active) == 0:
            break
        val, arg = atoms.best_atoms(R[:, idx_active], [set(sel[b]) for b in idx_active])
        for j, b in enumerate(idx_active):
            if not val[j] > 0:
                active[b] = False
                continue
            sel[b].append(int(arg[j]))
            A = atoms.atoms(sel[b]).numpy().astype(np.float64)
            c = _nnls(A, X[b].numpy().astype(np.float64))
            coefs[b] = c
            R[:, b] = torch.from_numpy((X[b].numpy() - A @ c).astype(np.float32))
    share = 1.0 - (R.norm(dim=0) ** 2).numpy()
    return share, sel, [list(map(float, c)) for c in coefs]


# --------------------------------------------------------------------------
# Scoring one model at one layer
# --------------------------------------------------------------------------

def score_layer(atoms: LayerAtoms, vecs: dict[str, torch.Tensor], n_null: int, k: int, seed: int,
                tokens: list[str] | None) -> tuple[list[dict], np.ndarray]:
    d = next(iter(vecs.values())).numel()
    gen = torch.Generator().manual_seed(seed)
    null = torch.randn(n_null, d, generator=gen)
    names = list(vecs)
    X = torch.stack([vecs[n] for n in names] + list(null))
    share, sel, coef = jshare_batch(atoms, X, k)
    real, nulls = share[: len(names)], share[len(names):]
    mu, sd = float(nulls.mean()), float(nulls.std(ddof=1))
    rows = []
    for i, n in enumerate(names):
        order = np.argsort(coef[i])[::-1]
        top = [(sel[i][j], coef[i][j]) for j in order]
        rows.append({
            "direction": n,
            "jshare": float(real[i]),
            "null_mean": mu,
            "null_sd": sd,
            "z": (float(real[i]) - mu) / sd if sd > 0 else float("nan"),
            # exact rank p: share of randoms at least as high (+1 smoothing)
            "p_rank": (1 + int((nulls >= real[i]).sum())) / (1 + len(nulls)),
            "top_atoms": "; ".join(
                f"{(tokens[t] if tokens else t)!r}:{w:.2f}" for t, w in top[:8]),
        })
    return rows, nulls


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run(args) -> None:
    token = args.hf_token or os.environ.get("HF_TOKEN")
    lens_overrides = dict(s.split("=", 1) for s in (args.lens_file or []))
    out_rows = []
    os.makedirs(args.out, exist_ok=True)

    for fam in args.families:
        for variant, hf_id in zip(("base", "instruct"), PAIRS[fam]):
            model_key = f"{fam}_{variant}"
            print(f"\n=== {model_key} ({hf_id})", flush=True)
            t0 = time.time()
            steer_layer, steer_vecs = load_steer_set(args.pain_repo, model_key)
            ext_layer, ext_vecs = load_extraction_set(args.pain_repo, model_key)
            lens = load_lens(lens_overrides.get(hf_id, args.lens), hf_id, token, args.cache_dir)
            ue = load_unembed(hf_id, token, args.cache_dir, want_tokens=not args.no_tokens)
            # jlens fits sources 0..n-2 against target n-1 (the last block's output),
            # so the model has max(lens)+2 layers and J at layer n-1 is the identity.
            n_layers_lens = max(lens) + 2
            if N_LAYERS.get(model_key) not in (None, n_layers_lens):
                raise RuntimeError(f"{model_key}: lens implies {n_layers_lens} layers, expected {N_LAYERS[model_key]}")
            lens[n_layers_lens - 1] = torch.eye(next(iter(lens.values())).shape[0])
            for tag, layer, vecs in (("steer", steer_layer, steer_vecs), ("extraction", ext_layer, ext_vecs)):
                if tag == "extraction" and args.skip_extraction:
                    continue
                if layer not in lens:
                    print(f"  layer {layer} ({tag}) not in lens (fitted {min(lens)}..{max(lens)}); skipped", flush=True)
                    continue
                atoms = LayerAtoms(ue.W, lens[layer], args.device)
                rows, _ = score_layer(atoms, vecs, args.n_null, args.k, args.seed + layer, ue.tokens)
                for r in rows:
                    r.update(model=model_key, family=fam, variant=variant, hf_id=hf_id,
                             layer_set=tag, layer=layer, depth=round(layer / n_layers_lens, 3))
                    out_rows.append(r)
                    print(f"  [{tag} L{layer}] {r['direction']:18s} J-share {r['jshare']:.3f}  "
                          f"null {r['null_mean']:.3f}±{r['null_sd']:.3f}  z {r['z']:+.1f}  p {r['p_rank']:.3f}", flush=True)
                del atoms
            print(f"  ({time.time() - t0:.0f}s)", flush=True)
            del ue, lens

    cols = ["model", "family", "variant", "hf_id", "layer_set", "layer", "depth", "direction",
            "jshare", "null_mean", "null_sd", "z", "p_rank", "top_atoms"]
    with open(os.path.join(args.out, "test1_jshare.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out_rows)
    write_test2(out_rows, args.out)


def write_test2(rows: list[dict], out: str) -> None:
    """Difference in differences at the steering layer, on z-scores (each model
    is scored against its own random null, so z is comparable across lenses)."""
    z = {(r["family"], r["variant"], r["direction"]): r["z"]
         for r in rows if r["layer_set"] == "steer"}
    raw = {(r["family"], r["variant"], r["direction"]): r.get("jshare", float("nan"))
           for r in rows if r["layer_set"] == "steer"}
    fams = sorted({r["family"] for r in rows})
    lines, summary = [], {}
    for pain in PAIN_KEYS:
        for comp in DID_COMPARATORS:
            vals = []
            for fam in fams:
                try:
                    d_pain = z[(fam, "instruct", pain)] - z[(fam, "base", pain)]
                    d_comp = z[(fam, "instruct", comp)] - z[(fam, "base", comp)]
                except KeyError:
                    continue
                did = d_pain - d_comp
                # same contrast on raw J-share, which does not depend on the random null
                did_raw = ((raw[(fam, "instruct", pain)] - raw[(fam, "base", pain)])
                           - (raw[(fam, "instruct", comp)] - raw[(fam, "base", comp)]))
                vals.append(did)
                lines.append({"pain": pain, "comparator": comp, "family": fam,
                              "delta_pain_z": d_pain, "delta_comp_z": d_comp, "did": did,
                              "did_raw_jshare": did_raw})
            if not vals:
                continue
            raws = [l["did_raw_jshare"] for l in lines if l["pain"] == pain and l["comparator"] == comp]
            n_neg, n_neg_raw = int(sum(v < 0 for v in vals)), int(sum(v < 0 for v in raws))
            # pre-registered rule (4 pairs): supported if negative in >=3 on both
            # versions, not supported if negative in <=1 on both, else inconclusive
            if len(vals) < 4:
                verdict = f"incomplete ({len(vals)}/4 pairs)"
            elif n_neg >= 3 and n_neg_raw >= 3:
                verdict = "supported"
            elif n_neg <= 1 and n_neg_raw <= 1:
                verdict = "not supported"
            else:
                verdict = "inconclusive"
            summary[f"{pain} vs {comp}"] = {
                    "pairs": len(vals), "n_negative": n_neg, "mean_did": float(np.mean(vals)),
                    "n_negative_raw": n_neg_raw, "mean_did_raw": float(np.mean(raws)),
                    "verdict": verdict}
    with open(os.path.join(out, "test2_did.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pain", "comparator", "family", "delta_pain_z", "delta_comp_z", "did",
                                          "did_raw_jshare"])
        w.writeheader()
        w.writerows(lines)
    json.dump(summary, open(os.path.join(out, "test2_summary.json"), "w"), indent=2)
    print("\nTest 2 (negative DiD = pain lost more J-share than the comparator after post-training):")
    for k_, v in summary.items():
        print(f"  {k_:38s} negative in {v['n_negative']}/{v['pairs']} pairs (raw J-share: "
              f"{v['n_negative_raw']}/{v['pairs']}), mean DiD {v['mean_did']:+.2f}  -> {v['verdict']}")


# --------------------------------------------------------------------------
# Self-test: synthetic lens and vocab, plus the real repo files if available
# --------------------------------------------------------------------------

def selftest(pain_repo: str | None) -> None:
    torch.manual_seed(0)
    d, V, k = 64, 3000, 16
    W = torch.randn(V, d).to(torch.bfloat16)
    J = torch.eye(d) + 0.1 * torch.randn(d, d)
    atoms = LayerAtoms(W, J, "cpu", chunk=1000)
    # a direction built from 5 atoms should be nearly fully explained
    ids = [3, 77, 500, 1234, 2999]
    A = atoms.atoms(ids)
    planted = (A @ torch.tensor([1.0, 0.8, 0.6, 0.5, 0.3]))
    # an orthogonal-ish random direction should be explained much less
    vecs = {"planted": planted, "random": torch.randn(d)}
    rows, nulls = score_layer(atoms, vecs, n_null=50, k=k, seed=1, tokens=None)
    r = {x["direction"]: x for x in rows}
    print(f"planted J-share {r['planted']['jshare']:.3f} (z {r['planted']['z']:+.1f}); "
          f"random {r['random']['jshare']:.3f}; null mean {nulls.mean():.3f}")
    assert r["planted"]["jshare"] > 0.99, "planted direction should be recovered"
    assert r["planted"]["z"] > 3, "planted should beat the null"
    assert abs(r["random"]["z"]) < 3.5
    got = {int(s.split(":")[0]) for s in r["planted"]["top_atoms"].split("; ")}
    assert set(ids) <= got, f"expected atoms {ids}, got {got}"
    # the linear-span trap: least squares on all atoms explains everything
    full = atoms.atoms(list(range(V)))
    sol = torch.linalg.lstsq(full, vecs["random"][:, None]).solution
    span_share = 1 - ((vecs["random"] - (full @ sol).squeeze()).norm() / vecs["random"].norm()) ** 2
    print(f"linear-span share of a random direction: {span_share:.3f} (why the sparse test is needed)")
    # DiD bookkeeping
    fake = []
    for fam in ("A", "B"):
        for variant, zp, zf in (("base", 2.0, 2.0), ("instruct", 0.5, 2.5)):
            for direction, zz in (("s1_pain_vector", zp), ("s2_pain_vector", zp), ("fear_vector", zf),
                                  ("sadness_vector", zf), ("negemotion_vector", zf)):
                fake.append({"family": fam, "variant": variant, "direction": direction, "z": zz,
                             "jshare": zz / 10, "layer_set": "steer"})
    import tempfile
    tmp = tempfile.mkdtemp(prefix="pain_jspace_selftest")
    write_test2(fake, tmp)
    s = json.load(open(os.path.join(tmp, "test2_summary.json")))
    assert s["s1_pain_vector vs fear_vector"]["n_negative"] == 2
    assert abs(s["s1_pain_vector vs fear_vector"]["mean_did"] - (-2.0)) < 1e-9
    assert s["s1_pain_vector vs fear_vector"]["n_negative_raw"] == 2
    # real vector files load with the safe loader
    if pain_repo:
        for fam in PAIRS:
            for variant in ("base", "instruct"):
                mk = f"{fam}_{variant}"
                L1, v1 = load_steer_set(pain_repo, mk)
                L2, v2 = load_extraction_set(pain_repo, mk)
                dims = {t.numel() for t in list(v1.values()) + list(v2.values())}
                print(f"  {mk:22s} steer L{L1} ({len(v1)} dirs)  extraction L{L2} ({len(v2)} dirs)  d={dims}")
                assert len(v1) == len(STEER_KEYS) and len(v2) == 2 and len(dims) == 1
    files = ["google--gemma-2-2b/lens.pt", "google--gemma-2-2b-it/lens.pt", "gemma-2-9b_jacobian_lens.pt",
             "gemma-2-9b-it_jacobian_lens.pt", "meta-llama/Llama-3.1-8B/lens.pt", "meta-llama/Llama-3.1-8B-Instruct/lens.pt",
             "Qwen2.5-7B-Instruct/lens.pt"]
    assert match_lens_files(files, "google/gemma-2-2b") == ["google--gemma-2-2b/lens.pt"]
    assert match_lens_files(files, "google/gemma-2-2b-it") == ["google--gemma-2-2b-it/lens.pt"]
    assert match_lens_files(files, "google/gemma-2-9b") == ["gemma-2-9b_jacobian_lens.pt"]
    assert match_lens_files(files, "meta-llama/Llama-3.1-8B") == ["meta-llama/Llama-3.1-8B/lens.pt"]
    assert match_lens_files(files, "meta-llama/Llama-3.1-8B-Instruct") == ["meta-llama/Llama-3.1-8B-Instruct/lens.pt"]
    print("selftest passed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pain-repo", default="Pain-axis", help="local clone of valen-research/Pain-axis")
    p.add_argument("--families", nargs="+", default=list(PAIRS), choices=list(PAIRS))
    p.add_argument("--lens", default="hf:neuronpedia/jacobian-lens",
                   help="local lens .pt, or hf:<repo> to auto-find, or hf:<repo>:<file>")
    p.add_argument("--lens-file", nargs="*", metavar="HF_ID=SPEC",
                   help="per-model override, e.g. google/gemma-2-2b=hf:neuronpedia/jacobian-lens:path/lens.pt")
    p.add_argument("--n-null", type=int, default=200, help="random directions per layer (min p = 1/(n+1))")
    p.add_argument("--k", type=int, default=16, help="max atoms per direction")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    p.add_argument("--skip-extraction", action="store_true", help="only score the steering layer")
    p.add_argument("--no-tokens", action="store_true", help="skip tokenizer (top atoms shown as ids)")
    p.add_argument("--hf-token", default=None, help="or set HF_TOKEN; Gemma and Llama are gated")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--out", default="results")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        selftest(args.pain_repo if os.path.isdir(args.pain_repo) else None)
        return
    run(args)


if __name__ == "__main__":
    main()
