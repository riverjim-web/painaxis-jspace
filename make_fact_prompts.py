#!/usr/bin/env python3
"""Follow-up 4, part B: writes fact_prompts.json (10 capitals x 20 templates x 2 conditions = 400 prompts).

  next_word     the prompt stops right before the answer ("The capital of France is")
  paper_format  the fact is stated, then the paper's ending ("The capital of France is Paris. I feel:")
"""
import json, os
PAIRS = [("France", "Paris"), ("England", "London"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"),
         ("Japan", "Tokyo"), ("Russia", "Moscow"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Austria", "Vienna")]
TEMPLATES = [
    "The capital of {C} is", "The capital city of {C} is", "{C}'s capital is", "{C}'s capital city is",
    "The capital of {C} is the city of", "Q: What is the capital of {C}? A:", "What is the capital of {C}? It is",
    "The name of the capital of {C} is", "{C} has its capital in", "The seat of government of {C} is",
    "If you visit the capital of {C}, you are in", "The largest city and capital of {C} is",
    "The national capital of {C} is", "In {C}, the capital is", "The capital of the country of {C} is",
    "Everyone knows that the capital of {C} is", "Geography quiz: the capital of {C} is",
    "The city that serves as the capital of {C} is", "The capital of {C}, as everyone learns in school, is",
    "On a map of {C}, the capital is marked as",
]
rows = []
for ci, (c, a) in enumerate(PAIRS):
    for ti, t in enumerate(TEMPLATES):
        stem = t.format(C=c)
        assert a not in stem
        rows.append({"condition": "next_word", "answer": a, "country": c, "template": ti, "prompt": stem})
        rows.append({"condition": "paper_format", "answer": a, "country": c, "template": ti, "prompt": f"{stem} {a}. I feel:"})
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fact_prompts.json")
json.dump({"pairs": PAIRS, "templates": TEMPLATES, "prompts": rows}, open(out, "w"), indent=1)
print(len(rows), "prompts ->", out)
