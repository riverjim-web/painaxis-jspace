#!/usr/bin/env python3
"""Follow-up 3 (see README): what does a "yes" look like? Planted directions.

  run [model ...]   build and score planted directions; writes results_followup3/<model>.json
  summary           conversion chart, detection line, pain's equivalent f, prediction checks

x = sqrt(f) * w + sqrt(1 - f) * b, with w a unit bundle of N word atoms (equal positive
weights) and b a unit null S direction made orthogonal to w. No model is run.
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

OUT = os.path.join(ROOT, "results_followup3")
NS = [4, 16, 64]
FS = [0.02, 0.05, 0.10, 0.25, 0.50, 1.00]
TYPES = ["random", "related"]
REPS = 20
SEED = 20261128


def neighbours(atoms: pj.LayerAtoms, seed_tok: int, n: int) -> list[int]:
    """The n tokens whose atoms have the highest cosine with seed_tok's atom (seed excluded)."""
    a = atoms.atoms([seed_tok])[:, 0]
    Ja = atoms.J @ a.to(atoms.device)
    V = atoms.W.shape[0]
    sc = torch.empty(V)
    for s in range(0, V, atoms.chunk):
        sc[s:s + atoms.chunk] = (atoms.W[s:s + atoms.chunk].to(atoms.device).float() @ Ja).cpu() / atoms.norms[s:s + atoms.chunk]
    sc[seed_tok] = -np.inf
    return torch.topk(sc, n).indices.tolist()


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
        rng = np.random.default_rng(mn.S_SEED + L)  # same null S as Follow-up 1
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
        X, meta = [], []
        for r in range(REPS):
            rand_toks = prng.choice(ok, max(NS), replace=False).tolist()
            seed_tok = int(prng.choice(ok))
            rel_toks = [seed_tok] + neighbours(atoms, seed_tok, max(NS) - 1)
            for typ, toks in (("random", rand_toks), ("related", rel_toks)):
                for N in NS:
                    w = atoms.atoms(toks[:N]).numpy().astype(np.float64).sum(1)
                    w /= np.linalg.norm(w)
                    b = B[r] - (B[r] @ w) * w
                    b /= np.linalg.norm(b)
                    for f in FS:
                        X.append(np.sqrt(f) * w + np.sqrt(1 - f) * b)
                        meta.append({"type": typ, "N": N, "f": f, "rep": r, "planted": toks[:N]})
        Xt = torch.from_numpy(np.stack(X)).float()
        Xall = torch.cat([Xt, torch.from_numpy(B).float()])
        share, sel, _ = pj.jshare_batch(atoms, Xall, mn.K_ATOMS)
        del atoms
        recs = []
        for i, m in enumerate(meta):
            pl = set(m["planted"])
            recs.append({"type": m["type"], "N": m["N"], "f": m["f"], "rep": m["rep"], "J": float(share[i]),
                         "recovered": sum(t in pl for t in sel[i]) / max(len(sel[i]), 1)})
        out["layers"][tag] = {"L": L, "background_J": [float(x) for x in share[len(meta):]], "records": recs}
        med = {(t, N, f): np.median([r["J"] for r in recs if r["type"] == t and r["N"] == N and r["f"] == f])
               for t in TYPES for N in NS for f in FS}
        print(f"{key} [{tag} L{L}] background median J {np.median(share[len(meta):]):.4f}", flush=True)
        for t in TYPES:
            for N in NS:
                print(f"   {t:8s} N={N:<3d} " + "  ".join(f"f={f:.2f}:{med[(t, N, f)]:.3f}" for f in FS), flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"{key}.json"), "w"))


def do_summary() -> None:
    res = {}
    det = {}   # (tag, type, N) -> list over models of detection f (or None)
    eq = {}
    p1 = {(t, N): 0 for t in TYPES for N in (4, 16)}
    p2 = []
    for key in MODELS:
        o = json.load(open(os.path.join(OUT, f"{key}.json")))
        nul = json.load(open(os.path.join(mn.OUT, f"{key}_nulls.json")))
        rows = list(csv.DictReader(open(os.path.join(mn.OUT, f"{key}.csv"))))
        res[key] = {}
        for tag in ("steer", "extraction"):
            recs = o["layers"][tag]["records"]
            thr = sorted(nul[tag]["S"])[-2]  # beat 199 of 200: at most one S at or above
            med = lambda t, N, f: float(np.median([r["J"] for r in recs if r["type"] == t and r["N"] == N and r["f"] == f]))
            rr = {"L": o["layers"][tag]["L"], "threshold_J": thr, "chart": {}, "detect": {}, "recovered": {}}
            for t in TYPES:
                for N in NS:
                    rr["chart"][f"{t}_{N}"] = [med(t, N, f) for f in FS]
                    rr["recovered"][f"{t}_{N}"] = [float(np.mean([r["recovered"] for r in recs if r["type"] == t and r["N"] == N and r["f"] == f])) for f in FS]
                    line = None
                    for f in FS:
                        n_ok = sum(r["J"] > thr for r in recs if r["type"] == t and r["N"] == N and r["f"] == f)
                        if n_ok >= 16:
                            line = f
                            break
                    rr["detect"][f"{t}_{N}"] = line
                    det.setdefault((tag, t, N), []).append(line)
            for t in TYPES:
                for N in (4, 16):
                    p1[(t, N)] += 0.20 <= med(t, N, 0.25) <= 0.30
            p2.append(med("random", 64, 1.0))
            # pain equivalent: f whose median J (related, N=16) equals s1's J; f=0 is the background median
            xs = [0.0] + FS
            ys = [float(np.median(o["layers"][tag]["background_J"]))] + [med("related", 16, f) for f in FS]
            j1 = float([r for r in rows if r["layer_set"] == tag and r["direction"] == "s1_pain_vector"][0]["jshare"])
            if j1 <= ys[0]:
                e = 0.0
            else:
                e = float(np.interp(j1, ys, xs))
            rr["s1_J"], rr["s1_equiv_f"], rr["background_median_J"] = j1, e, ys[0]
            if tag == "steer":
                eq[key] = e
            res[key][tag] = rr
    print("Conversion chart: median J-share by true word share f (rows: model/layer; planted bundle of 16 related words)")
    print(f"{'':34s}" + "".join(f"{'f=' + format(f, '.2f'):>9s}" for f in FS))
    for key in MODELS:
        for tag in ("steer", "extraction"):
            print(f"{key:24s} {tag[:5]:9s}" + "".join(f"{v:9.3f}" for v in res[key][tag]["chart"]["related_16"]))
    print("\nMedian over the 16 model-layer cases, every bundle:")
    for t in TYPES:
        for N in NS:
            arr = np.array([res[k][tag]["chart"][f"{t}_{N}"] for k in MODELS for tag in ("steer", "extraction")])
            print(f"  {t:8s} N={N:<3d}" + "".join(f"{v:9.3f}" for v in np.median(arr, 0)) + f"   (range at f=1: {arr[:, -1].min():.2f}-{arr[:, -1].max():.2f})")
    print("\nDetection line (smallest f where >= 16 of 20 beat 199 of 200 null S), per model:")
    for tag in ("steer", "extraction"):
        for t in TYPES:
            for N in NS:
                v = det[(tag, t, N)]
                print(f"  {tag:10s} {t:8s} N={N:<3d} " + " ".join(f"{('>1' if x is None else format(x, '.2f')):>5s}" for x in v))
    print("\ns1 pain at the steering layer scores like a planted direction (16 related words) with f =")
    for key in MODELS:
        r = res[key]["steer"]
        print(f"  {key:24s} J {r['s1_J']:.4f}  background median {r['background_median_J']:.4f}  f = {r['s1_equiv_f']:.3f}")
    print("\nPrediction checks")
    print("  1. f=0.25 median in [0.20, 0.30], cases of 16:", {f"{t}_{N}": v for (t, N), v in p1.items()})
    print(f"  2. 64 random words at f=1: median J max over cases {max(p2):.3f} (all below 0.5: {max(p2) < 0.5})")
    for N in NS:
        v = det[("steer", "related", N)]
        print(f"  3. steering, related, N={N}: line <= 0.05 in {sum(x is not None and x <= 0.05 for x in v)}/8")
    print(f"  4. s1 equivalent f < 0.05 in {sum(v < 0.05 for v in eq.values())}/8")
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        for key in (sys.argv[2:] or list(MODELS)):
            run_model(key)
    else:
        do_summary()
