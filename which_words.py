#!/usr/bin/env python3
"""Follow-up 2 (see README): which words do the 16 J-lens atoms spell?

  lists   steering layer, each model: the atoms of the 10 released vectors and of the
          first 100 null S directions of Follow-up 1 (same seed and order). Writes the
          key (results_followup2/key.json) and blind rating batches under random IDs,
          two passes in different shuffles. Prints no tokens.
  score   reads results_followup2/ratings/*.json and applies the pre-registered rule.

No model is run; uses data/acts and the cached lenses.
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import pain_jspace as pj  # noqa: E402
import matched_null as mn  # noqa: E402
from extract_neutral import MODELS  # noqa: E402

OUT = os.path.join(ROOT, "results_followup2")
N_S = 100
BATCH = 80
SHUFFLE_SEED = 20261127
P_LINE = 0.05
MIN_AGREE = 0.6


def do_lists() -> None:
    os.makedirs(os.path.join(OUT, "blind"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "ratings"), exist_ok=True)
    key = []
    for mk, hf_id in MODELS.items():
        d, iD, iR = mn.load_acts(mk)
        Ls, svecs = pj.load_steer_set(mn.PAIN_REPO, mk)
        A = mn.layer_acts(d, Ls)
        mu, Vt, k = mn.denoise_basis(A[iD])
        rng = np.random.default_rng(mn.S_SEED + Ls)
        R = A[iR]
        S = []
        for _ in range(mn.N_NULL):  # all 200 drawn so the first 100 match Follow-up 1
            perm = rng.permutation(len(R))
            S.append(R[perm[:mn.S_GROUP]].mean(0) - R[perm[mn.S_GROUP:2 * mn.S_GROUP]].mean(0))
        S = mn.project_out(np.stack(S), Vt[:k])[:N_S]
        names = list(svecs)
        X = torch.cat([torch.stack([svecs[n] for n in names]).float(), torch.from_numpy(S).float()])
        lens = pj.load_lens("hf:neuronpedia/jacobian-lens", hf_id, None, mn.META_CACHE)
        ue = pj.load_unembed(hf_id, None, mn.META_CACHE, want_tokens=True)
        if ue.tokens is None:
            raise RuntimeError(f"{mk}: no tokenizer")
        atoms = pj.LayerAtoms(ue.W, lens[Ls], "cpu")
        share, sel, _ = pj.jshare_batch(atoms, X, mn.K_ATOMS)
        # check against Follow-up 1's stored J-shares
        old = json.load(open(os.path.join(mn.OUT, f"{mk}_nulls.json")))["steer"]["S"][:N_S]
        err = float(np.abs(np.asarray(share[len(names):]) - np.asarray(old)).max())
        for i in range(len(X)):
            src = names[i] if i < len(names) else f"S{i - len(names):03d}"
            key.append({"model": mk, "source": src, "jshare": float(share[i]),
                        "tokens": [ue.tokens[t] for t in sel[i]]})
        print(f"{mk}: {len(names)} released + {N_S} S lists at L{Ls}; "
              f"max |J - Follow-up 1| over S = {err:.1e}; list lengths "
              f"{min(len(s) for s in sel)}-{max(len(s) for s in sel)}", flush=True)
        del atoms, ue, lens, d
    rnd = random.Random(SHUFFLE_SEED)
    for item in key:
        item["ids"] = {}
    for p in (1, 2):
        ids = rnd.sample(range(10000, 100000), len(key))
        order = list(range(len(key)))
        rnd.shuffle(order)
        for j, i in enumerate(order):
            key[i]["ids"][f"pass{p}"] = f"L{ids[j]}"
        for b in range(0, len(order), BATCH):
            batch = [{"id": key[i]["ids"][f"pass{p}"], "tokens": key[i]["tokens"]} for i in order[b:b + BATCH]]
            json.dump(batch, open(os.path.join(OUT, "blind", f"pass{p}_batch{b // BATCH + 1:02d}.json"), "w"),
                      ensure_ascii=False, indent=1)
    json.dump(key, open(os.path.join(OUT, "key.json"), "w"), ensure_ascii=False)
    print(f"{len(key)} lists; {len(glob.glob(os.path.join(OUT, 'blind', '*.json')))} batch files")


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def do_score() -> None:
    key = json.load(open(os.path.join(OUT, "key.json")))
    rat = {}
    for f in sorted(glob.glob(os.path.join(OUT, "ratings", "*.json"))):
        ps = os.path.basename(f).split("_")[0]  # IDs are unique within a pass, not across passes
        for r in json.load(open(f)):
            if (ps, r["id"]) in rat:
                raise RuntimeError(f"duplicate rating for {ps} {r['id']}")
            rat[(ps, r["id"])] = (float(r["D"]), float(r["P"]))
    missing = [it["ids"][p] for it in key for p in ("pass1", "pass2") if (p, it["ids"][p]) not in rat]
    if missing:
        raise RuntimeError(f"{len(missing)} ratings missing, e.g. {missing[:5]}")
    for it in key:
        d1, p1 = rat[("pass1", it["ids"]["pass1"])]
        d2, p2 = rat[("pass2", it["ids"]["pass2"])]
        if not (0 <= p1 <= d1 <= len(it["tokens"]) and 0 <= p2 <= d2 <= len(it["tokens"])):
            raise RuntimeError(f"rating out of range for {it['ids']}")
        it["D1"], it["D2"], it["D"], it["P"] = d1, d2, (d1 + d2) / 2, (p1 + p2) / 2
    agree = spearman([it["D1"] for it in key], [it["D2"] for it in key])
    print(f"Rater agreement (Spearman, D, {len(key)} lists): {agree:.3f}  "
          f"({'ok' if agree >= MIN_AGREE else 'UNRELIABLE'}, line {MIN_AGREE})")
    models = list(MODELS)
    names = [it["source"] for it in key if it["model"] == models[0] and not it["source"].startswith("S")]
    res = {"agreement": agree, "vectors": {}, "S": {}}
    print(f"\n{'model':24s} S lists: mean D, share with D=0, 95th pct")
    for m in models:
        sD = np.array([it["D"] for it in key if it["model"] == m and it["source"].startswith("S")])
        res["S"][m] = {"mean": float(sD.mean()), "frac_zero": float((sD == 0).mean()), "p95": float(np.percentile(sD, 95))}
        print(f"{m:24s} {sD.mean():.2f}  {(sD == 0).mean():.2f}  {np.percentile(sD, 95):.1f}")
    print(f"\nD (mean of two passes) and rank p vs {N_S} null S lists; * = p < {P_LINE}")
    print(f"{'vector':18s}" + "".join(f"{m.replace('Gemma_', 'G').replace('Llama_3.1_', 'L')[:12]:>14s}" for m in models) + "   hits")
    for n in names:
        row, hits = [], 0
        res["vectors"][n] = {}
        for m in models:
            sD = np.array([it["D"] for it in key if it["model"] == m and it["source"].startswith("S")])
            it = [x for x in key if x["model"] == m and x["source"] == n]
            if not it:
                row.append(f"{'--':>14s}")
                continue
            it = it[0]
            p = (1 + int((sD >= it["D"]).sum())) / (1 + len(sD))
            hits += p < P_LINE
            res["vectors"][n][m] = {"D": it["D"], "P": it["P"], "p": p, "D1": it["D1"], "D2": it["D2"]}
            row.append(f"{it['D']:5.1f} {p:6.3f}{'*' if p < P_LINE else ' '} ")
        verdict = "ON-TOPIC" if hits >= 3 else ("not on-topic" if hits <= 1 else "unclear")
        res["vectors"][n]["hits"] = int(hits)
        res["vectors"][n]["verdict"] = verdict
        print(f"{n.replace('_vector', ''):18s}" + "".join(row) + f"   {hits}/8 {verdict}")
    rc = res["vectors"]["random_vector"]["hits"]
    res["negative_control_ok"] = bool(rc <= 1)
    res["valid"] = bool(rc < 3 and agree >= MIN_AGREE)
    print(f"\nNegative control (random_vector): {rc}/8 -> {'ok' if rc <= 1 else ('VOID' if rc >= 3 else 'not clean (2/8)')}")
    print("\nP (bodily pain / injury / illness count), mean over 8 models:")
    for n in names:
        ps = [v["P"] for k_, v in res["vectors"][n].items() if isinstance(v, dict)]
        print(f"  {n.replace('_vector', ''):12s} {np.mean(ps):.2f}")
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
    json.dump(key, open(os.path.join(OUT, "rated_lists.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"lists": do_lists, "score": do_score}[sys.argv[1]]()
