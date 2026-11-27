#!/usr/bin/env python3
"""Follow-up 4, part A (see README): planted word content with the shared part removed.

  run [model ...]   writes results_followup4/<model>_planted.json
  summary           charts, ceilings, detection lines, prediction checks

Bundles: one word (N=1) or 16 related words (N=16). Before planting, the bundle's shared
part is projected out: either the mean unit atom ("mean") or the top 16 principal
components of 4,000 random unit atoms ("top16"). Then x = sqrt(f) w' + sqrt(1-f) b as in
Follow-up 3. No model is run.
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
import planted as pl  # noqa: E402
from extract_neutral import MODELS  # noqa: E402

OUT = os.path.join(ROOT, "results_followup4")
NS = [1, 16]
FS = pl.FS
REMOVALS = ["mean", "top16"]
REPS = 20
SEED = 20261129
N_PC_SAMPLE = 4000


def mean_unit_atom(atoms: pj.LayerAtoms, ok: np.ndarray) -> np.ndarray:
    V, d = atoms.W.shape
    acc = torch.zeros(d, dtype=torch.float64)
    mask = torch.zeros(V, dtype=torch.bool)
    mask[torch.from_numpy(ok)] = True
    for s in range(0, V, atoms.chunk):
        Wc = atoms.W[s:s + atoms.chunk].float()
        w = (mask[s:s + atoms.chunk].float() / atoms.norms[s:s + atoms.chunk])[:, None]
        acc += (Wc * w).sum(0).double()
    m = (acc.float() @ atoms.J).double().numpy() / len(ok)   # atom_v = W_v @ J
    return m


def run_model(key: str) -> None:
    hf_id = MODELS[key]
    d, iD, iR = mn.load_acts(key)
    Ls, _ = pj.load_steer_set(mn.PAIN_REPO, key)
    Le, _ = pj.load_extraction_set(mn.PAIN_REPO, key)
    lens = pj.load_lens("hf:neuronpedia/jacobian-lens", hf_id, None, mn.META_CACHE)
    n_layers = max(lens) + 2
    lens[n_layers - 1] = torch.eye(next(iter(lens.values())).shape[0])
    ue = pj.load_unembed(hf_id, None, mn.META_CACHE, want_tokens=False)
    out = {"model": key, "layers": {}}
    for tag, L in (("steer", Ls), ("extraction", Le)):
        A = mn.layer_acts(d, L)
        mu, Vt, k = mn.denoise_basis(A[iD])
        rng = np.random.default_rng(mn.S_SEED + L)
        R = A[iR]
        S = []
        for _ in range(mn.N_NULL):
            perm = rng.permutation(len(R))
            S.append(R[perm[:mn.S_GROUP]].mean(0) - R[perm[mn.S_GROUP:2 * mn.S_GROUP]].mean(0))
        B = mn.project_out(np.stack(S), Vt[:k])[:REPS]
        B = B / np.linalg.norm(B, axis=1, keepdims=True)
        atoms = pj.LayerAtoms(ue.W, lens[L], "cpu")
        prng = np.random.default_rng(SEED + L)
        ok = np.where(atoms.norms.numpy() > 1e-6)[0]
        m = mean_unit_atom(atoms, ok)
        m_norm2 = float(m @ m)                       # ~ mean cosine between two atoms
        mhat = m / np.linalg.norm(m)
        samp = prng.choice(ok, N_PC_SAMPLE, replace=False).tolist()
        As = atoms.atoms(samp).numpy().astype(np.float64).T       # [4000, d] unit rows
        sv = np.linalg.svd(As, full_matrices=False)
        P16 = sv[2][:16]
        ev = sv[1] ** 2 / (sv[1] ** 2).sum()
        basis = {"mean": mhat[None, :], "top16": P16}
        X, meta = [], []
        for r in range(REPS):
            seed_tok = int(prng.choice(ok))
            toks = [seed_tok] + pl.neighbours(atoms, seed_tok, max(NS) - 1)
            for N in NS:
                w = atoms.atoms(toks[:N]).numpy().astype(np.float64).sum(1)
                w /= np.linalg.norm(w)
                for rem in REMOVALS:
                    Bz = basis[rem]
                    w2 = w - (w @ Bz.T) @ Bz
                    kept = float(w2 @ w2)            # share of the bundle left after removal
                    w2 /= np.linalg.norm(w2)
                    b = B[r] - (B[r] @ w2) * w2
                    b /= np.linalg.norm(b)
                    for f in FS:
                        X.append(np.sqrt(f) * w2 + np.sqrt(1 - f) * b)
                        meta.append({"removal": rem, "N": N, "f": f, "rep": r, "planted": toks[:N], "kept": kept})
        share, sel, _ = pj.jshare_batch(atoms, torch.from_numpy(np.stack(X)).float(), mn.K_ATOMS)
        del atoms
        recs = []
        for i, mt in enumerate(meta):
            ps = set(mt["planted"])
            recs.append({"removal": mt["removal"], "N": mt["N"], "f": mt["f"], "rep": mt["rep"], "J": float(share[i]),
                         "kept": mt["kept"], "seed_hit": bool(mt["planted"][0] in sel[i]),
                         "recovered": sum(t in ps for t in sel[i]) / max(len(sel[i]), 1)})
        out["layers"][tag] = {"L": L, "mean_atom_norm2": m_norm2, "top1_share": float(ev[0]),
                              "top16_share": float(ev[:16].sum()), "records": recs}
        print(f"{key} [{tag} L{L}] mean cosine between atoms {m_norm2:.3f}; top-16 components hold {ev[:16].sum():.2f}", flush=True)
        for rem in REMOVALS:
            for N in NS:
                med = [np.median([r["J"] for r in recs if r["removal"] == rem and r["N"] == N and r["f"] == f]) for f in FS]
                print(f"   {rem:6s} N={N:<3d} " + "  ".join(f"f={f:.2f}:{v:.3f}" for f, v in zip(FS, med)), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"{key}_planted.json"), "w"))


def do_summary() -> None:
    res, det = {}, {}
    a1 = {"in_range": 0, "above_half": 0}
    eq = {}
    for key in MODELS:
        o = json.load(open(os.path.join(OUT, f"{key}_planted.json")))
        nul = json.load(open(os.path.join(mn.OUT, f"{key}_nulls.json")))
        rows = list(csv.DictReader(open(os.path.join(mn.OUT, f"{key}.csv"))))
        f3 = json.load(open(os.path.join(pl.OUT, f"{key}.json")))
        res[key] = {}
        for tag in ("steer", "extraction"):
            lay = o["layers"][tag]
            recs = lay["records"]
            thr = sorted(nul[tag]["S"])[-2]
            sel = lambda rem, N, f: [r for r in recs if r["removal"] == rem and r["N"] == N and r["f"] == f]
            rr = {"L": lay["L"], "mean_cos": lay["mean_atom_norm2"], "top16_share": lay["top16_share"],
                  "chart": {}, "detect": {}, "seed_hit": {}, "kept": {}}
            for rem in REMOVALS:
                for N in NS:
                    kk = f"{rem}_{N}"
                    rr["chart"][kk] = [float(np.median([r["J"] for r in sel(rem, N, f)])) for f in FS]
                    rr["seed_hit"][kk] = [float(np.mean([r["seed_hit"] for r in sel(rem, N, f)])) for f in FS]
                    rr["kept"][kk] = float(np.median([r["kept"] for r in sel(rem, N, 1.0)]))
                    line = None
                    for f in FS:
                        if sum(r["J"] > thr for r in sel(rem, N, f)) >= 16:
                            line = f
                            break
                    rr["detect"][kk] = line
                    det.setdefault((tag, rem, N), []).append(line)
            c = rr["chart"]["mean_1"][-1]
            a1["in_range"] += 0.5 <= c <= 0.95
            a1["above_half"] += c > 0.5
            bg = float(np.median(f3["layers"][tag]["background_J"]))
            xs, ys = [0.0] + FS, [bg] + rr["chart"]["mean_16"]
            j1 = float([r for r in rows if r["layer_set"] == tag and r["direction"] == "s1_pain_vector"][0]["jshare"])
            rr["s1_J"], rr["s1_equiv_f"] = j1, (0.0 if j1 <= ys[0] else float(np.interp(j1, ys, xs)))
            if tag == "steer":
                eq[key] = rr["s1_equiv_f"]
            res[key][tag] = rr
    cases = [(k, t) for k in MODELS for t in ("steer", "extraction")]
    print("Atom overlap: mean cosine between two word atoms / share of 4,000 atoms' length in their top 16 components")
    for k, t in cases:
        print(f"  {k:24s} {t[:5]:6s} {res[k][t]['mean_cos']:.3f} / {res[k][t]['top16_share']:.2f}")
    print("\nConversion chart, median over the 16 cases (range at f=1)")
    print(f"{'':16s}" + "".join(f"{'f=' + format(f, '.2f'):>9s}" for f in FS))
    for rem in REMOVALS:
        for N in NS:
            arr = np.array([res[k][t]["chart"][f"{rem}_{N}"] for k, t in cases])
            kept = np.median([res[k][t]["kept"][f"{rem}_{N}"] for k, t in cases])
            print(f"  {rem:6s} N={N:<4d}" + "".join(f"{v:9.3f}" for v in np.median(arr, 0))
                  + f"   ({arr[:, -1].min():.2f}-{arr[:, -1].max():.2f}); bundle kept after removal {kept:.2f}")
    print("\nCeiling (f=1) per case, single word: mean removed / top16 removed")
    for k, t in cases:
        print(f"  {k:24s} {t[:5]:6s} {res[k][t]['chart']['mean_1'][-1]:.3f} / {res[k][t]['chart']['top16_1'][-1]:.3f}")
    print("\nPlanted word is among the 16 chosen atoms (single word; share of 20), median over cases, by f:")
    for rem in REMOVALS:
        arr = np.array([res[k][t]["seed_hit"][f"{rem}_1"] for k, t in cases])
        print(f"  {rem:6s}" + "".join(f"{v:9.2f}" for v in np.median(arr, 0)))
    print("\nDetection line per model (smallest f where >= 16 of 20 beat 199 of 200 null S):")
    for tag in ("steer", "extraction"):
        for rem in REMOVALS:
            for N in NS:
                v = det[(tag, rem, N)]
                print(f"  {tag:10s} {rem:6s} N={N:<3d} " + " ".join(f"{('>1' if x is None else format(x, '.2f')):>5s}" for x in v))
    print("\ns1 pain's equivalent f at the steering layer (mean removed, 16 related words):")
    for k in MODELS:
        print(f"  {k:24s} {eq[k]:.3f}")
    print("\nPrediction checks")
    print(f"  A1. mean removed, single word, f=1: median in [0.5, 0.95] in {a1['in_range']}/16; above 0.5 in {a1['above_half']}/16")
    for rem, lab in (("mean", "A2"), ("top16", "A3")):
        v = det[("steer", rem, 16)]
        print(f"  {lab}. steering, {rem} removed, N=16: line <= 0.10 in {sum(x is not None and x <= 0.10 for x in v)}/8")
    json.dump(res, open(os.path.join(OUT, "planted_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for key in (sys.argv[2:] or list(MODELS)):
            run_model(key)
    else:
        do_summary()
