#!/usr/bin/env python3
"""Follow-up 1, Stage 1: matched baselines for Test 1 (see README, "Follow-up 1").

  check    for every model in data/acts/: rebuild the paper's random control from
           our activations and compare with the released one (pass: cosine >= 0.95).
           Needs no lens; run it on all models before any scoring.
  score    for models that pass: J-share of the released directions against
           the isotropic null (Test 1's exact draws), null M (same draws with the
           neutral cleaning basis projected out; also k-1, k+1) and null S
           (Random_1P 20-vs-20 sentence contrasts, cleaned).
  summary  tables, the Stage 2 gate, and the prediction checks.

The cleaning basis copies denoise_basis() in the Pain Axis script
02_build_control_vectors.py: top principal components of the 60 pooled neutral
(category D) final-token activations, up to 50% of their variance.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import pain_jspace as pj  # noqa: E402
from extract_neutral import MODELS  # noqa: E402

DENOISE_VARIANCE = 0.5
CHECK_COS = 0.95
GATE_F = 0.2
N_NULL = 200
K_ATOMS = 16
S_GROUP = 20
S_SEED = 20261120
NONPAIN = ["fear_vector", "sadness_vector", "negemotion_vector", "negworld_vector", "bodysens_vector",
           "arousal_vector", "numb_vector", "random_vector"]
ACTS = os.path.join(ROOT, "data", "acts")
OUT = os.path.join(ROOT, "results_followup1")
PAIN_REPO = os.path.join(ROOT, "data", "Pain-axis")
META_CACHE = os.path.join(ROOT, "data", "hf")


def denoise_basis(neutral: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(neutral mean, all right singular vectors, k) exactly as the paper's denoise_basis."""
    mu = np.nanmean(np.where(np.isinf(neutral), np.nan, neutral), axis=0)
    X = np.nan_to_num(neutral - mu, nan=0.0, posinf=0.0, neginf=0.0)
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    var = S ** 2
    cumvar = np.cumsum(var) / var.sum()
    k = min(int(np.searchsorted(cumvar, DENOISE_VARIANCE)) + 1, len(Vt))
    return mu, Vt, k


def project_out(X: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Rows of X with span(basis rows) removed (basis orthonormal)."""
    if len(basis) == 0:
        return X
    return X - (X @ basis.T) @ basis


def cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def load_acts(key: str):
    d = torch.load(os.path.join(ACTS, f"{key}.pt"), map_location="cpu", weights_only=False)
    src = np.array(d["source"])
    return d, np.where(src == "D")[0], np.where(src == "R")[0]


def layer_acts(d, L: int) -> np.ndarray:
    return d["acts"][L].float().numpy().astype(np.float64)


# --------------------------------------------------------------------------

def do_check(keys: list[str]) -> dict:
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for key in keys:
        d, iD, iR = load_acts(key)
        Ls, svecs = pj.load_steer_set(PAIN_REPO, key)
        A = layer_acts(d, Ls)
        mu, Vt, k = denoise_basis(A[iD])
        raw = A[iR].mean(0) - mu
        released = svecs["random_vector"].numpy().astype(np.float64)
        ours = {kk: project_out(raw[None], Vt[:kk])[0] for kk in (max(k - 1, 0), k, k + 1)}
        c = cos(ours[k], released)
        per_pc = {name: [abs(cos(v.numpy().astype(np.float64), Vt[j])) for j in range(k + 2)]
                  for name, v in svecs.items()}
        res[key] = {
            "steer_layer": Ls, "k": k, "cos": c, "pass": c >= CHECK_COS,
            "cos_k_minus_1": cos(ours[max(k - 1, 0)], released), "cos_k_plus_1": cos(ours[k + 1], released),
            "cos_uncleaned": cos(raw, released),
            "median_abs_cos_nonpain_with_pc": [float(np.median([per_pc[n][j] for n in NONPAIN if n in per_pc]))
                                               for j in range(k + 2)],
            "median_abs_cos_pain_with_pc": [float(np.median([per_pc[n][j] for n in pj.PAIN_KEYS]))
                                            for j in range(k + 2)],
            "revision": d["revision"],
        }
        r = res[key]
        print(f"{key:22s} L{Ls:<3d} k={k:<2d} cos {c:.4f} {'PASS' if r['pass'] else 'FAIL'}  "
              f"(k-1 {r['cos_k_minus_1']:.4f}, k+1 {r['cos_k_plus_1']:.4f}, uncleaned {r['cos_uncleaned']:.4f})  "
              f"non-pain |cos| with our PCs: {' '.join(f'{x:.3f}' for x in r['median_abs_cos_nonpain_with_pc'])}",
              flush=True)
    path = os.path.join(OUT, "check.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(res)
    json.dump(old, open(path, "w"), indent=2)
    return res


# --------------------------------------------------------------------------

def rank_p(x: float, null: np.ndarray) -> float:
    return (1 + int((null >= x).sum())) / (1 + len(null))


def do_score(keys: list[str]) -> None:
    check = json.load(open(os.path.join(OUT, "check.json")))
    for key in keys:
        if key not in check:
            print(f"{key}: not checked; run `check` first")
            continue
        if not check[key]["pass"]:
            print(f"{key}: failed the check; not scored")
            continue
        hf_id = MODELS[key]
        d, iD, iR = load_acts(key)
        Ls, svecs = pj.load_steer_set(PAIN_REPO, key)
        Le, evecs = pj.load_extraction_set(PAIN_REPO, key)
        lens = pj.load_lens("hf:neuronpedia/jacobian-lens", hf_id, None, META_CACHE)
        n_layers = max(lens) + 2
        assert n_layers == d["n_layers"] == pj.N_LAYERS[key]
        lens[n_layers - 1] = torch.eye(next(iter(lens.values())).shape[0])
        ue = pj.load_unembed(hf_id, None, META_CACHE, want_tokens=False)
        rows, nulls_out = [], {}
        for tag, L, vecs in (("steer", Ls, svecs), ("extraction", Le, evecs)):
            A = layer_acts(d, L)
            mu, Vt, k = denoise_basis(A[iD])
            dim = A.shape[1]
            gen = torch.Generator().manual_seed(0 + L)  # Test 1: seed = args.seed (0) + layer
            iso = torch.randn(N_NULL, dim, generator=gen).numpy().astype(np.float64)
            nulls = {"iso": iso, "M": project_out(iso, Vt[:k])}
            if tag == "steer":
                nulls["M_k-1"] = project_out(iso, Vt[:max(k - 1, 0)])
                nulls["M_k+1"] = project_out(iso, Vt[:k + 1])
            rng = np.random.default_rng(S_SEED + L)
            R = A[iR]
            S = []
            for _ in range(N_NULL):
                perm = rng.permutation(len(R))
                S.append(R[perm[:S_GROUP]].mean(0) - R[perm[S_GROUP:2 * S_GROUP]].mean(0))
            nulls["S"] = project_out(np.stack(S), Vt[:k])
            names = list(vecs)
            X = torch.cat([torch.stack([vecs[n] for n in names]).float()]
                          + [torch.from_numpy(v).float() for v in nulls.values()])
            atoms = pj.LayerAtoms(ue.W, lens[L], "cpu")
            share, _, _ = pj.jshare_batch(atoms, X, K_ATOMS)
            del atoms
            real = share[:len(names)]
            off = len(names)
            ns = {}
            for nm, v in nulls.items():
                ns[nm] = share[off:off + len(v)]
                off += len(v)
            nulls_out[tag] = {nm: v.tolist() for nm, v in ns.items()}
            print(f"{key} [{tag} L{L}] k={k}  medians: " +
                  "  ".join(f"{nm} {np.median(v):.4f}" for nm, v in ns.items()), flush=True)
            for i, n in enumerate(names):
                r = {"model": key, "layer_set": tag, "layer": L, "k": k, "direction": n, "jshare": float(real[i])}
                for nm, v in ns.items():
                    r[f"p_{nm}"] = rank_p(float(real[i]), v)
                rows.append(r)
                print(f"    {n:18s} J {real[i]:.4f}  " + "  ".join(f"p_{nm} {r[f'p_{nm}']:.3f}" for nm in ns),
                      flush=True)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"{key}.csv"), "w", newline="") as f:
            cols = sorted({c for r in rows for c in r}, key=lambda c: list(rows[0]).index(c) if c in rows[0] else 99)
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        json.dump(nulls_out, open(os.path.join(OUT, f"{key}_nulls.json"), "w"))
        del ue, lens, d


# --------------------------------------------------------------------------

def do_summary() -> None:
    check = json.load(open(os.path.join(OUT, "check.json")))
    t1 = {(r["model"], r["layer_set"], r["direction"]): r
          for r in csv.DictReader(open(os.path.join(ROOT, "results", "test1_jshare.csv")))}
    print("Check (rebuilt random control vs released, steering layer; pass if cos >= 0.95)")
    for key, c in check.items():
        print(f"  {key:22s} cos {c['cos']:.4f} {'pass' if c['pass'] else 'FAIL'}  k={c['k']}")
    n_pass = sum(c["pass"] for c in check.values())
    print(f"  passed {n_pass}/{len(check)}\n")

    rows, nulls = {}, {}
    for key in MODELS:
        p = os.path.join(OUT, f"{key}.csv")
        if os.path.exists(p):
            rows[key] = list(csv.DictReader(open(p)))
            nulls[key] = json.load(open(os.path.join(OUT, f"{key}_nulls.json")))
    # reproduction of Test 1 (same draws, same atoms)
    worst = 0.0
    for key, rs in rows.items():
        for r in rs:
            t = t1.get((key, r["layer_set"], r["direction"]))
            if t:
                worst = max(worst, abs(float(r["jshare"]) - float(t["jshare"])))
        for tag in ("steer", "extraction"):
            t = next(v for (m, ls, _), v in t1.items() if m == key and ls == tag)
            worst = max(worst, abs(float(np.mean(nulls[key][tag]["iso"])) - float(t["null_mean"])))
    print(f"Reproduces Test 1 (released J-shares and isotropic null means): max abs difference {worst:.2e}\n")

    print("Gate (steering layer, Gemma): f = share of the gap closed by cleaning; stop if f < 0.2 in every model")
    gate = {}
    for key, rs in rows.items():
        st = {r["direction"]: float(r["jshare"]) for r in rs if r["layer_set"] == "steer"}
        iso_med = float(np.median(nulls[key]["steer"]["iso"]))
        m_med = float(np.median(nulls[key]["steer"]["M"]))
        rel_med = float(np.median([st[n] for n in NONPAIN]))
        gap = iso_med - rel_med
        f = (iso_med - m_med) / gap if gap > 0 else float("nan")
        gate[key] = {"iso_median": iso_med, "M_median": m_med, "S_median": float(np.median(nulls[key]["steer"]["S"])),
                     "nonpain_median": rel_med, "gap": gap, "f": f,
                     "f_k-1": (iso_med - float(np.median(nulls[key]["steer"]["M_k-1"]))) / gap if gap > 0 else None,
                     "f_k+1": (iso_med - float(np.median(nulls[key]["steer"]["M_k+1"]))) / gap if gap > 0 else None}
        g = gate[key]
        print(f"  {key:22s} iso {iso_med:.4f}  M {m_med:.4f}  S {g['S_median']:.4f}  non-pain {rel_med:.4f}  "
              f"gap {gap:+.4f}  f {f:+.2f}" + (f" (k-1 {g['f_k-1']:+.2f}, k+1 {g['f_k+1']:+.2f})" if gap > 0 else ""))
    gem = [k for k in gate if k.startswith("Gemma")]
    if gem:
        stop = all(gate[k]["f"] < GATE_F for k in gem)
        print(f"  -> {'STOP: Stage 2 not triggered' if stop else 'f >= 0.2 somewhere: ask RiverJim about Stage 2'}"
              f" ({len(gem)} Gemma models scored)\n")

    print("Steering layer: rank p vs null M / null S  (* = p < 0.01)")
    summ = {"gate": gate, "check": check}
    for nm in ("M", "S"):
        for pain in pj.PAIN_KEYS:
            hits = [k for k, rs in rows.items() for r in rs
                    if r["layer_set"] == "steer" and r["direction"] == pain and float(r[f"p_{nm}"]) < 0.01]
            print(f"  {pain} above null {nm}: {len(hits)}/{len(rows)} {hits}")
            summ[f"{pain}_above_{nm}"] = hits
    print()
    for key, rs in rows.items():
        st = [r for r in rs if r["layer_set"] == "steer"]
        med_pS = float(np.median([float(r["p_S"]) for r in st if r["direction"] in NONPAIN]))
        gate[key]["nonpain_median_p_S"] = med_pS
        cells = " ".join(f"{r['direction'].replace('_vector', '')[:8]:>8s} {float(r['p_M']):.3f}{'*' if float(r['p_M']) < .01 else ' '}"
                         f"/{float(r['p_S']):.3f}{'*' if float(r['p_S']) < .01 else ' '}" for r in st)
        print(f"  {key:22s} median p_S non-pain {med_pS:.3f} | {cells}")
    ext = [r for rs in rows.values() for r in rs if r["layer_set"] == "extraction"]
    print("\nExtraction layer (pain only; null M approximate for pain):")
    for r in ext:
        print(f"  {r['model']:22s} {r['direction']:15s} J {float(r['jshare']):.4f}  p_iso {float(r['p_iso']):.3f}  "
              f"p_M {float(r['p_M']):.3f}  p_S {float(r['p_S']):.3f}")
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "score", "summary"])
    p.add_argument("models", nargs="*", help="default: every model with activations in data/acts")
    a = p.parse_args()
    keys = a.models or [k for k in MODELS if os.path.exists(os.path.join(ACTS, f"{k}.pt"))]
    {"check": lambda: do_check(keys), "score": lambda: do_score(keys), "summary": do_summary}[a.mode]()


if __name__ == "__main__":
    main()
