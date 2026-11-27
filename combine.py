#!/usr/bin/env python3
"""Merge per-family runs (results/<family>/test1_jshare.csv) into results/,
then run the pre-registered Test 2 summary over every pair present, plus a
Test 1 summary of the pre-registered primary measures."""
import csv
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pain_jspace as pj  # noqa: E402

OUT = "results"
rows = []
for path in sorted(glob.glob(os.path.join(OUT, "*", "test1_jshare.csv"))):
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("jshare", "null_mean", "null_sd", "z", "p_rank", "depth"):
                r[k] = float(r[k])
            r["layer"] = int(r["layer"])
            rows.append(r)
if not rows:
    sys.exit("no per-family results found")

cols = list(rows[0].keys())
with open(os.path.join(OUT, "test1_jshare.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# Test 1, primary: pain at the steering layer, above chance = rank p < 0.01
print("Test 1 (steering layer; * = rank p < 0.01 vs 200 random directions)")
print(f"  {'model':24s} {'L':>3s} {'depth':>5s} " + " ".join(f"{d.replace('_vector', ''):>13s}" for d in
      ["s1_pain_vector", "s2_pain_vector", "fear_vector", "sadness_vector", "negemotion_vector", "random_vector"]))
t1 = {}
for model in sorted({r["model"] for r in rows}):
    for tag in ("steer", "extraction"):
        rs = {r["direction"]: r for r in rows if r["model"] == model and r["layer_set"] == tag}
        if not rs:
            continue
        if tag == "steer":
            any_r = next(iter(rs.values()))
            cells = []
            for d in ["s1_pain_vector", "s2_pain_vector", "fear_vector", "sadness_vector", "negemotion_vector",
                      "random_vector"]:
                r = rs.get(d)
                cells.append(f"{r['jshare']:.3f}{'*' if r['p_rank'] < 0.01 else ' '}({r['z']:+4.1f})" if r else "-")
            print(f"  {model:24s} {any_r['layer']:3d} {any_r['depth']:5.2f} " + " ".join(f"{c:>13s}" for c in cells))
        t1.setdefault(model, {})[tag] = {d: {"jshare": r["jshare"], "z": r["z"], "p_rank": r["p_rank"],
                                             "above_chance": r["p_rank"] < 0.01} for d, r in rs.items()}

n_models = len({m for m in t1 if "steer" in t1[m]})
for pain in pj.PAIN_KEYS:
    n_above = sum(t1[m]["steer"][pain]["above_chance"] for m in t1 if "steer" in t1[m])
    n_ext = sum(t1[m]["extraction"][pain]["above_chance"] for m in t1 if "extraction" in t1[m])
    n_ext_models = sum("extraction" in t1[m] for m in t1)
    print(f"  {pain}: above chance at steering layer in {n_above}/{n_models} models; "
          f"at extraction layer in {n_ext}/{n_ext_models}")
json.dump(t1, open(os.path.join(OUT, "test1_summary.json"), "w"), indent=2)
print()
pj.write_test2(rows, OUT)
