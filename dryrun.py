#!/usr/bin/env python3
"""Pipeline check on one ungated model, outside the pre-registered set.

Runs exactly the scoring path of pain_jspace.py (same loaders, atoms, OMP,
null) for a single Pain Axis model, to catch bugs, timing and memory issues
before the gated runs. Output goes to results_dryrun/, not results/.

Default: Qwen 2.5 7B Instruct (Apache-2.0, ungated; Neuronpedia lens).
"""
import argparse
import csv
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import pain_jspace as pj  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model-key", default="Qwen_2.5_7B_instruct")
p.add_argument("--hf-id", default="Qwen/Qwen2.5-7B-Instruct")
p.add_argument("--lens", default="hf:neuronpedia/jacobian-lens:qwen2.5-7b-it/jlens/Salesforce-wikitext/"
                                 "Qwen2.5-7B-Instruct_jacobian_lens.pt")
p.add_argument("--pain-repo", default="data/Pain-axis")
p.add_argument("--cache-dir", default="data/hf")
p.add_argument("--n-null", type=int, default=200)
p.add_argument("--k", type=int, default=16)
p.add_argument("--device", default="cpu")
p.add_argument("--out", default="results_dryrun")
a = p.parse_args()

t0 = time.time()
steer_layer, steer_vecs = pj.load_steer_set(a.pain_repo, a.model_key)
ext_layer, ext_vecs = pj.load_extraction_set(a.pain_repo, a.model_key)
lens = pj.load_lens(a.lens, a.hf_id, None, a.cache_dir)
n_layers = max(lens) + 2
lens[n_layers - 1] = torch.eye(next(iter(lens.values())).shape[0])
ue = pj.load_unembed(a.hf_id, None, a.cache_dir, want_tokens=True)
print(f"loaded in {time.time() - t0:.0f}s; {n_layers} layers; steer L{steer_layer}, extraction L{ext_layer}", flush=True)

rows = []
for tag, layer, vecs in (("steer", steer_layer, steer_vecs), ("extraction", ext_layer, ext_vecs)):
    t1 = time.time()
    atoms = pj.LayerAtoms(ue.W, lens[layer], a.device)
    rs, nulls = pj.score_layer(atoms, vecs, a.n_null, a.k, 0 + layer, ue.tokens)
    print(f"\n[{tag} L{layer}, depth {layer / n_layers:.2f}] {time.time() - t1:.0f}s; "
          f"null J-share min/median/max {nulls.min():.3f}/{sorted(nulls)[len(nulls) // 2]:.3f}/{nulls.max():.3f}",
          flush=True)
    for r in rs:
        r.update(model=a.model_key, hf_id=a.hf_id, layer_set=tag, layer=layer, depth=round(layer / n_layers, 3))
        rows.append(r)
        print(f"  {r['direction']:18s} J-share {r['jshare']:.3f}  z {r['z']:+5.1f}  p {r['p_rank']:.3f}  "
              f"{r['top_atoms'][:110]}", flush=True)
    del atoms

os.makedirs(a.out, exist_ok=True)
cols = ["model", "hf_id", "layer_set", "layer", "depth", "direction", "jshare", "null_mean", "null_sd",
        "z", "p_rank", "top_atoms"]
with open(os.path.join(a.out, f"dryrun_{a.model_key}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
print(f"\ntotal {time.time() - t0:.0f}s; peak RSS {peak:.1f} GB", flush=True)
