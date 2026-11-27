#!/usr/bin/env python3
"""Follow-up 1b (exploratory, see README): does undoing the Pain Axis cleaning raise J-share?

Steering layer only. For each model: the random control rebuilt from neutral-text
activations, uncleaned (rc_raw) and cleaned (rc_clean); null S uncleaned and cleaned;
the isotropic null of Test 1. Primary quantity for Gemma:
    c = (J(rc_raw) - J(rc_clean)) / (isotropic median - J(rc_clean))
with a 200-sample sentence bootstrap (cleaning basis and k recomputed each time).
Uses only data/acts (Stage 1); no model is run.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import pain_jspace as pj  # noqa: E402
import matched_null as mn  # noqa: E402
from extract_neutral import MODELS  # noqa: E402

N_BOOT = 200
BOOT_SEED = 20261121
OUT = os.path.join(ROOT, "results_followup1b")


def norm_frac_in(X: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Share of each row's squared norm that lies in span(basis rows)."""
    if len(basis) == 0:
        return np.zeros(len(X))
    return ((X @ basis.T) ** 2).sum(1) / (X ** 2).sum(1)


def released_random_j(key: str) -> float:
    for r in csv.DictReader(open(os.path.join(mn.OUT, f"{key}.csv"))):
        if r["layer_set"] == "steer" and r["direction"] == "random_vector":
            return float(r["jshare"])
    raise KeyError(key)


def run(key: str) -> dict:
    hf_id = MODELS[key]
    d, iD, iR = mn.load_acts(key)
    Ls, svecs = pj.load_steer_set(mn.PAIN_REPO, key)
    A = mn.layer_acts(d, Ls)
    mu, Vt, k = mn.denoise_basis(A[iD])
    dim = A.shape[1]

    rc_raw = A[iR].mean(0) - mu
    rc_clean = mn.project_out(rc_raw[None], Vt[:k])[0]
    cos_released = mn.cos(rc_clean, svecs["random_vector"].numpy().astype(np.float64))

    gen = torch.Generator().manual_seed(0 + Ls)  # Test 1's isotropic draws
    iso = torch.randn(mn.N_NULL, dim, generator=gen).numpy().astype(np.float64)
    rng = np.random.default_rng(mn.S_SEED + Ls)  # same contrasts as Follow-up 1's null S
    R = A[iR]
    S = []
    for _ in range(mn.N_NULL):
        perm = rng.permutation(len(R))
        S.append(R[perm[:mn.S_GROUP]].mean(0) - R[perm[mn.S_GROUP:2 * mn.S_GROUP]].mean(0))
    S_raw = np.stack(S)
    S_clean = mn.project_out(S_raw, Vt[:k])

    brng = np.random.default_rng(BOOT_SEED + Ls)
    b_raw, b_clean, b_k = [], [], []
    for _ in range(N_BOOT):
        jD = brng.choice(iD, len(iD), replace=True)
        jR = brng.choice(iR, len(iR), replace=True)
        mu_b, Vt_b, k_b = mn.denoise_basis(A[jD])
        raw_b = A[jR].mean(0) - mu_b
        b_raw.append(raw_b)
        b_clean.append(mn.project_out(raw_b[None], Vt_b[:k_b])[0])
        b_k.append(k_b)

    blocks = {"rc_raw": rc_raw[None], "rc_clean": rc_clean[None], "iso": iso, "S_raw": S_raw,
              "S_clean": S_clean, "boot_raw": np.stack(b_raw), "boot_clean": np.stack(b_clean)}
    X = torch.cat([torch.from_numpy(v).float() for v in blocks.values()])
    lens = pj.load_lens("hf:neuronpedia/jacobian-lens", hf_id, None, mn.META_CACHE)
    ue = pj.load_unembed(hf_id, None, mn.META_CACHE, want_tokens=False)
    atoms = pj.LayerAtoms(ue.W, lens[Ls], "cpu")
    share, _, _ = pj.jshare_batch(atoms, X, mn.K_ATOMS)
    del atoms, ue, lens
    J, off = {}, 0
    for nm, v in blocks.items():
        J[nm] = np.asarray(share[off:off + len(v)], dtype=np.float64)
        off += len(v)

    iso_med = float(np.median(J["iso"]))
    jr, jc = float(J["rc_raw"][0]), float(J["rc_clean"][0])
    c = (jr - jc) / (iso_med - jc) if iso_med > jc else float("nan")
    den = iso_med - J["boot_clean"]
    ok = den > 0
    cb = (J["boot_raw"][ok] - J["boot_clean"][ok]) / den[ok]
    res = {
        "model": key, "layer": Ls, "k": k, "cos_rc_clean_released": cos_released,
        "J_released_random_test1": released_random_j(key),
        "J_rc_raw": jr, "J_rc_clean": jc, "iso_median": iso_med,
        "p_iso_rc_raw": mn.rank_p(jr, J["iso"]), "p_iso_rc_clean": mn.rank_p(jc, J["iso"]),
        "c": c, "c_boot_n_defined": int(ok.sum()),
        "c_boot_lo": float(np.percentile(cb, 2.5)) if ok.any() else float("nan"),
        "c_boot_hi": float(np.percentile(cb, 97.5)) if ok.any() else float("nan"),
        "diff_boot_lo": float(np.percentile(J["boot_raw"] - J["boot_clean"], 2.5)),
        "diff_boot_hi": float(np.percentile(J["boot_raw"] - J["boot_clean"], 97.5)),
        "boot_k_range": [int(min(b_k)), int(max(b_k))],
        "S_raw_median": float(np.median(J["S_raw"])), "S_clean_median": float(np.median(J["S_clean"])),
        "S_frac_raised": float((J["S_raw"] > J["S_clean"]).mean()),
        "rc_norm_frac_in_pcs": float(norm_frac_in(rc_raw[None], Vt[:k])[0]),
        "S_norm_frac_in_pcs_median": float(np.median(norm_frac_in(S_raw, Vt[:k]))),
    }
    os.makedirs(OUT, exist_ok=True)
    json.dump({nm: v.tolist() for nm, v in J.items()}, open(os.path.join(OUT, f"{key}_jshares.json"), "w"))
    print(f"{key:22s} L{Ls} k={k}  J rc raw {jr:.4f} clean {jc:.4f} (Test 1 random {res['J_released_random_test1']:.4f}, "
          f"cos {cos_released:.4f})  iso med {iso_med:.4f}  p_iso raw {res['p_iso_rc_raw']:.3f} clean "
          f"{res['p_iso_rc_clean']:.3f}  c {c:+.2f} [{res['c_boot_lo']:+.2f}, {res['c_boot_hi']:+.2f}] "
          f"(n={res['c_boot_n_defined']})  S raw {res['S_raw_median']:.4f} clean {res['S_clean_median']:.4f}  "
          f"norm in PCs: rc {res['rc_norm_frac_in_pcs']:.2f} S {res['S_norm_frac_in_pcs_median']:.3f}", flush=True)
    return res


def main():
    keys = sys.argv[1:] or list(MODELS)
    path = os.path.join(OUT, "summary.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for key in keys:
        allres[key] = run(key)
        json.dump(allres, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
