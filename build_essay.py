#!/usr/bin/env python3
"""Builds essay pages from the result files, so every number on a page comes from the repo.

  python3 build_essay.py     -> essay/swap-the-crowd.html (Figure 1) from essay/swap-the-crowd.template.html
"""
import csv, json, os
ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = [("Gemma_2_2B_base", "Gemma 2 2B base"), ("Gemma_2_2B_instruct", "Gemma 2 2B instruct"),
          ("Gemma_2_9B_base", "Gemma 2 9B base"), ("Gemma_2_9B_instruct", "Gemma 2 9B instruct"),
          ("Gemma_3_27B_base", "Gemma 3 27B base"), ("Gemma_3_27B_instruct", "Gemma 3 27B instruct"),
          ("Llama_3.1_8B_base", "Llama 3.1 8B base"), ("Llama_3.1_8B_instruct", "Llama 3.1 8B instruct")]
NAMES = {"s1_pain_vector": "Pain (set 1)", "s2_pain_vector": "Pain (set 2)", "fear_vector": "Fear",
         "sadness_vector": "Sadness", "negemotion_vector": "Negative emotion", "negworld_vector": "Negative world",
         "bodysens_vector": "Body sensation", "arousal_vector": "Arousal", "numb_vector": "Numb",
         "random_vector": "Random control"}
DIMS = {"Gemma_2_2B": 2304, "Gemma_2_9B": 3584, "Gemma_3_27B": 5376, "Llama_3.1_8B": 4096}
NL = {"Gemma_2_2B": 26, "Gemma_2_9B": 42, "Gemma_3_27B": 62, "Llama_3.1_8B": 32}

def fig1():
    out = []
    for key, name in MODELS:
        nul = json.load(open(f"{ROOT}/results_followup1/{key}_nulls.json"))
        rows = list(csv.DictReader(open(f"{ROOT}/results_followup1/{key}.csv")))
        fam = key.rsplit("_", 1)[0]
        m = {"key": key, "name": name, "d": DIMS[fam], "nLayers": NL[fam], "layers": {}}
        for tag in ("steer", "extraction"):
            rs = [r for r in rows if r["layer_set"] == tag]
            m["layers"][tag] = {
                "L": int(rs[0]["layer"]), "k": int(rs[0]["k"]),
                "iso": [round(x, 5) for x in nul[tag]["iso"]],
                "M": [round(x, 5) for x in nul[tag]["M"]],
                "S": [round(x, 5) for x in nul[tag]["S"]],
                "vecs": [{"id": r["direction"], "n": NAMES[r["direction"]], "j": round(float(r["jshare"]), 5)} for r in rs],
            }
        out.append(m)
    return out

if __name__ == "__main__":
    tpl = open(f"{ROOT}/essay/swap-the-crowd.template.html").read()
    assert tpl.count("/*DATA*/") == 1
    html = tpl.replace("/*DATA*/", json.dumps(fig1(), separators=(",", ":")))
    open(f"{ROOT}/essay/swap-the-crowd.html", "w").write(html)
    print("wrote essay/swap-the-crowd.html", len(html), "bytes")
