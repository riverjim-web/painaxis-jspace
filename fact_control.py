#!/usr/bin/env python3
"""Follow-up 4, part B (see README): natural directions for a concrete word.

  score [model ...]   every layer: J-share of the 10 capital directions and of 200
                      shuffled-label directions, per condition; which atoms were chosen.
                      Writes results_followup4/<model>_facts.json
  summary             validity, the two readouts at the steering and extraction layers,
                      per-layer curves, prediction checks

Direction for a capital = mean over its 20 prompts minus mean over the other 180
(same templates for every capital). Not cleaned; for the paper-format condition a version
cleaned with the paper's neutral basis is also scored at the steering and extraction layers.
"""
from __future__ import annotations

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

ACTS = os.path.join(ROOT, "data", "acts_facts")
OUT = os.path.join(ROOT, "results_followup4")
CONDS = ["next_word", "paper_format"]
N_NULL = 200
SEED = 20261130
AMOUNT_SHARE = 0.7
WORD_SHARE = 0.5
MIN_VALID = 6
B_MODELS = ["Gemma_2_2B_base", "Gemma_2_2B_instruct", "Llama_3.1_8B_base", "Llama_3.1_8B_instruct"]


def token_sets(tokens: list[str], words: list[str]) -> dict[str, set[int]]:
    low = {w.lower(): w for w in words}
    out = {w: set() for w in words}
    for i, t in enumerate(tokens):
        s = t.strip().lower()
        if s in low:
            out[low[s]].add(i)
    return out


def score_model(key: str) -> None:
    hf_id = MODELS[key]
    d = torch.load(os.path.join(ACTS, f"{key}.pt"), map_location="cpu", weights_only=False)
    rows, acts, n_layers = d["rows"], d["acts"], d["n_layers"]
    assert acts.shape[0] == n_layers and acts.shape[1] == len(rows) == 400
    answers = sorted({r["answer"] for r in rows}, key=[r["answer"] for r in rows].index)
    country = {r["answer"]: r["country"] for r in rows}
    idx = {c: np.array([i for i, r in enumerate(rows) if r["condition"] == c]) for c in CONDS}
    lab = {c: np.array([rows[i]["answer"] for i in idx[c]]) for c in CONDS}
    assert all(len(idx[c]) == 200 and all((lab[c] == a).sum() == 20 for a in answers) for c in CONDS)

    Ls, _ = pj.load_steer_set(mn.PAIN_REPO, key)
    Le, _ = pj.load_extraction_set(mn.PAIN_REPO, key)
    lens = pj.load_lens("hf:neuronpedia/jacobian-lens", hf_id, None, mn.META_CACHE)
    assert max(lens) + 2 == n_layers
    lens[n_layers - 1] = torch.eye(next(iter(lens.values())).shape[0])
    ue = pj.load_unembed(hf_id, None, mn.META_CACHE, want_tokens=True)
    if ue.tokens is None:
        raise RuntimeError("no tokenizer")
    aset = token_sets(ue.tokens, answers)
    cset = token_sets(ue.tokens, [country[a] for a in answers])
    assert all(aset[a] for a in answers) and all(cset[country[a]] for a in answers)

    # validity: the model's own top next-word guess, read from the final layer
    H = acts[n_layers - 1][idx["next_word"]].float()                       # [200, d]
    sc = torch.cat([ue.W[s:s + 16384].float() @ H.T for s in range(0, ue.W.shape[0], 16384)])  # [V, 200]
    top5 = sc.topk(5, dim=0).indices.T.tolist()
    del sc
    valid = {}
    for a in answers:
        js = np.where(lab["next_word"] == a)[0]
        t1 = np.mean([top5[j][0] in aset[a] for j in js])
        t5 = np.mean([any(t in aset[a] for t in top5[j]) for j in js])
        valid[a] = {"top1": float(t1), "top5": float(t5), "valid": bool(t1 >= 0.5)}
    print(f"{key}: valid capitals {sum(v['valid'] for v in valid.values())}/10; top-1 rates "
          + " ".join(f"{a}:{valid[a]['top1']:.2f}" for a in answers), flush=True)

    neutral = torch.load(os.path.join(mn.ACTS, f"{key}.pt"), map_location="cpu", weights_only=False)
    iD = np.where(np.array(neutral["source"]) == "D")[0]

    out = {"model": key, "steer_layer": Ls, "extraction_layer": Le, "n_layers": n_layers, "answers": answers,
           "valid": valid, "layers": {}}
    for L in range(n_layers):
        blocks = {}
        for ci, c in enumerate(CONDS):
            A = acts[L][idx[c]].float().numpy().astype(np.float64)
            real = np.stack([A[lab[c] == a].mean(0) - A[lab[c] != a].mean(0) for a in answers])
            rng = np.random.default_rng(SEED + 1000 * ci + L)
            null = []
            for _ in range(N_NULL):
                perm = rng.permutation(200)
                null.append(A[perm[:20]].mean(0) - A[perm[20:]].mean(0))
            blocks[c] = np.concatenate([real, np.stack(null)])
            if c == "paper_format" and L in (Ls, Le):
                _, Vt, k = mn.denoise_basis(neutral["acts"][L][iD].float().numpy().astype(np.float64))
                blocks["paper_format_cleaned"] = mn.project_out(blocks[c], Vt[:k])
        X = torch.from_numpy(np.concatenate(list(blocks.values()))).float()
        atoms = pj.LayerAtoms(ue.W, lens[L], "cpu")
        share, sel, _ = pj.jshare_batch(atoms, X, mn.K_ATOMS)
        del atoms
        lay, off = {}, 0
        for name in blocks:
            J = np.asarray(share[off:off + 10 + N_NULL], dtype=np.float64)
            nullJ = J[10:]
            caps = []
            for i, a in enumerate(answers):
                s = sel[off + i]
                caps.append({"answer": a, "J": float(J[i]), "p": (1 + int((nullJ >= J[i]).sum())) / (1 + N_NULL),
                             "answer_hit": bool(aset[a] & set(s)), "country_hit": bool(cset[country[a]] & set(s)),
                             "atoms": [ue.tokens[t] for t in s]})
            lay[name] = {"capitals": caps, "null_J": [round(float(x), 5) for x in nullJ]}
            off += 10 + N_NULL
        out["layers"][str(L)] = lay
        nw, pf = lay["next_word"]["capitals"], lay["paper_format"]["capitals"]
        print(f"  L{L:<3d}{'*' if L in (Ls, Le) else ' '} next word: J {np.median([c['J'] for c in nw]):.3f} "
              f"(null {np.median(lay['next_word']['null_J']):.3f}) amount {sum(c['p'] < 0.01 for c in nw):2d}/10 word {sum(c['answer_hit'] for c in nw):2d}/10"
              f" | paper format: J {np.median([c['J'] for c in pf]):.3f} (null {np.median(lay['paper_format']['null_J']):.3f}) "
              f"amount {sum(c['p'] < 0.01 for c in pf):2d}/10 word {sum(c['answer_hit'] for c in pf):2d}/10 "
              f"country {sum(c['country_hit'] for c in pf):2d}/10", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"{key}_facts.json"), "w"), ensure_ascii=False)


def readout(caps: list[dict], valid: dict) -> dict:
    v = [c for c in caps if valid[c["answer"]]["valid"]]
    n = len(v)
    am = sum(c["p"] < 0.01 for c in v)
    wd = sum(c["answer_hit"] for c in v)
    ct = sum(c["country_hit"] for c in v)
    ei = sum(c["answer_hit"] or c["country_hit"] for c in v)
    return {"n_valid": n, "amount": am, "word": wd, "country": ct, "either": ei,
            "amount_yes": bool(n and am >= AMOUNT_SHARE * n), "word_yes": bool(n and wd >= WORD_SHARE * n),
            "either_yes": bool(n and ei >= WORD_SHARE * n), "median_J": float(np.median([c["J"] for c in v])) if n else None}


def do_summary() -> None:
    res = {}
    for key in B_MODELS + [k for k in MODELS if k not in B_MODELS]:
        f = os.path.join(OUT, f"{key}_facts.json")
        if not os.path.exists(f):
            continue
        o = json.load(open(f))
        nv = sum(v["valid"] for v in o["valid"].values())
        res[key] = {"n_valid": nv, "usable": nv >= MIN_VALID, "layers": {}, "curve": {}}
        print(f"\n{key}: {nv}/10 capitals valid ({'usable' if nv >= MIN_VALID else 'NOT USABLE'}); "
              f"steering L{o['steer_layer']}, extraction L{o['extraction_layer']} of {o['n_layers']}")
        for tag, L in (("steer", o["steer_layer"]), ("extraction", o["extraction_layer"])):
            res[key]["layers"][tag] = {}
            for name, blk in o["layers"][str(L)].items():
                r = readout(blk["capitals"], o["valid"])
                r["null_median_J"] = float(np.median(blk["null_J"]))
                res[key]["layers"][tag][name] = r
                print(f"  {tag:10s} {name:22s} J {r['median_J']:.3f} (crowd {r['null_median_J']:.3f})  amount {r['amount']}/{r['n_valid']} "
                      f"{'YES' if r['amount_yes'] else 'no ':3s}  word {r['word']}/{r['n_valid']} {'YES' if r['word_yes'] else 'no ':3s}  "
                      f"country {r['country']}/{r['n_valid']}  either {r['either']}/{r['n_valid']} {'YES' if r['either_yes'] else 'no'}")
        for c in CONDS:
            cur = [readout(o["layers"][str(L)][c]["capitals"], o["valid"]) for L in range(o["n_layers"])]
            res[key]["curve"][c] = [{"amount": r["amount"], "word": r["word"], "country": r["country"], "J": r["median_J"],
                                     "null_J": float(np.median(o["layers"][str(L)][c]["null_J"]))} for L, r in enumerate(cur)]
            first_a = next((L for L, r in enumerate(cur) if r["amount_yes"]), None)
            first_w = next((L for L, r in enumerate(cur) if r["word_yes"]), None)
            print(f"  {c:13s} first layer with amount-yes: {first_a}; with word-yes: {first_w}")
            print("     amount by layer: " + " ".join(str(r["amount"]) for r in cur))
            print("     word by layer:   " + " ".join(str(r["word"]) for r in cur))
    use = [k for k in B_MODELS if k in res and res[k]["usable"]]
    g = lambda k, tag, name, field: res[k]["layers"][tag][name][field]
    print(f"\nPrediction checks (usable models: {len(use)} of {len([k for k in B_MODELS if k in res])})")
    print(f"  B1. next word, extraction layer: word-yes in {sum(g(k, 'extraction', 'next_word', 'word_yes') for k in use)}/{len(use)}; "
          f"amount-yes in {sum(g(k, 'extraction', 'next_word', 'amount_yes') for k in use)}/{len(use)}")
    print(f"  B2. next word, steering layer: amount-yes in {sum(g(k, 'steer', 'next_word', 'amount_yes') for k in use)}/{len(use)}")
    print(f"  B3. paper format, steering layer: amount-yes in {sum(g(k, 'steer', 'paper_format', 'amount_yes') for k in use)}/{len(use)}"
          f" (cleaned: {sum(g(k, 'steer', 'paper_format_cleaned', 'amount_yes') for k in use)}/{len(use)})")
    print(f"  B4. paper format, steering layer: capital or country among the 16 for >= half, in {sum(g(k, 'steer', 'paper_format', 'either_yes') for k in use)}/{len(use)}"
          f" (cleaned: {sum(g(k, 'steer', 'paper_format_cleaned', 'either_yes') for k in use)}/{len(use)})")
    json.dump(res, open(os.path.join(OUT, "facts_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        for key in (sys.argv[2:] or B_MODELS):
            score_model(key)
    else:
        do_summary()
