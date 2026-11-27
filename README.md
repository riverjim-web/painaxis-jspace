# Is the Pain Axis in the J-space? Tests 1 and 2

## Start here (summary added 2026-11-23 for readers; everything below it is the lab record, unedited)

**Question.** Do the directions released with the Pain Axis paper (Tagliabue, Dung & Berg) line up with words the model could say? "Lines up with words" is measured with the Jacobian lens (J-lens) from Anthropic's workspace paper. Tested on 8 models: Gemma 2 2B and 9B, Gemma 3 27B and Llama 3.1 8B, each in base and instruct versions.

**Measure.** J-share is the fraction of a direction that can be rebuilt from at most 16 J-lens word directions. The measure follows Abdullah et al., "Is functional welfare speakable?" (credit added 2026-11-27). Each direction is ranked against 200 baseline directions, and "above chance" means rank p < 0.01.

**Findings so far:**
1. **Tests 1–2 (pre-registered; only released files, no model run).**
   - Against isotropic random directions, pain looks speakable only in Llama.
   - In the 6 Gemma models, 59 of the 60 direction–model pairs score below the random average, including the paper's own random control. (Corrected 2026-11-27; this line first said "every".)
   - Test 2 (does post-training lower pain more than fear, sadness or negative emotion?) was mixed and weak.
2. **Follow-up 1 (plan approved before running; neutral text only).**
   - We reproduced the paper's random control from our own forward passes: cosine 0.994–0.9999 in all 8 models.
   - We built a fair baseline from real activity: differences between random groups of factual sentences, cleaned the same way as the released vectors.
   - Against that baseline the released directions are unremarkable in every model: pain is above it in 0/8 models, at both layers.
   - So Test 1's "above chance" (Llama) and "below chance" (Gemma) describe real activation directions in general, not pain or emotion.
3. **Follow-up 1b (exploratory).**
   - Undoing the paper's cleaning step accounts for most of the random control's low score in three Gemma 2 models. In Gemma 2 9B instruct it makes no difference, and in Gemma 3 it works the other way.
   - So in Gemma 2 the baseline comparison may be slightly unfair to the released vectors. Settling that needs the emotion and pain vectors before cleaning, which we don't have.

**Upstream versions used:**
- Pain Axis vectors: [valen-research/Pain-axis](https://github.com/valen-research/Pain-axis) at commit `213fb6c`.
- J-lens code: [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) at commit `581d398`.
- J-lenses: `neuronpedia/jacobian-lens` on Hugging Face.
- Model weights: the official `google/` and `meta-llama/` repos, with revisions recorded per run.
- Package versions are in `requirements.txt`.

**Not included here:** model weights, cached lenses, the Pain Axis clone (put it at `data/Pain-axis`), and the 669 MB of neutral-text activations. `extract_neutral.py` regenerates the activations, and a Gemma 3 27B model takes about an hour on a CPU.

**Dates.** The plans and predictions below were written before each run, on the dates given. This repository was created afterwards (2026-11-23), so its git history doesn't itself show that ordering.

**Credits.** The study is by RiverJim, with analysis code and write-up by Claude (Anthropic).

---

## Corrections (added 2026-11-27 after a second read of the result files)

The lab record below is left as written. These notes correct or narrow it. Each number was re-read from the file named.

1. **"Every released direction below random in Gemma" is 59 of 60.** At the steering layer, negative-world in Gemma 3 27B instruct is slightly above the isotropic average (z = +0.19). In Llama, 19 of 20 are above; body-sensation in Llama instruct is slightly below (z = −0.18). The Test 1 table shows only 6 of the 10 directions, and the statement was true of those. Source: `results/test1_jshare.csv`, column `z`.
2. **"At the steering layer they are mostly junk tokens" is not a fair description.** The stored lists mix code and fragment tokens with on-topic words. For example, pain s1 in Gemma 2 2B instruct: ' tortured', ' soud', ' handcuffs', ' betrayal', '？」', ' gravidanza', ' sessionFactory', ' suicides'. Some lists are mostly off-topic (pain s2 in Gemma 2 2B base). Nobody has rated the lists blind; Follow-up 2 at the end of this file does that.
3. **The extraction-layer example was curated.** The six words quoted for Gemma 2 2B base come from two lists (two from s1, four from s2), and the off-topic words between them were left out. Only the top 8 of the 16 atoms were stored. Source: `results/test1_jshare.csv`, column `top_atoms`.
4. **Method credit.** `pain_jspace.py` takes the J-share measure from Abdullah et al., "Is functional welfare speakable?". The README didn't name them.
5. **Follow-up 1b sanity line.** J(rc_clean) equals Test 1's value in the four Gemma 2 models and Llama instruct. In Llama base it differs by 0.0008 (0.0418 against 0.0410), and in the two Gemma 3 models by 0.0013. Source: `results_followup1b/summary.json`.
6. **"Below the isotropic null in Gemma, above it in Llama" holds at the steering layer only.** At the extraction layer, null S is above the isotropic null in 7 of 8 models; in Gemma 2 2B instruct the two are level. So pain's "above chance in 6/8" at that layer in Test 1 is the same baseline effect. Source: `results_followup1/*_nulls.json`.
7. **"Supports E2" (Follow-up 1) should be read together with Follow-up 1b,** which found that cleaning does explain much of the random control's low score in some Gemma 2 models.
8. **Follow-up 1b's caveat is narrower than written.** Compared with the paired change in each of the 200 null S directions, cleaning lowered the random control unusually much in Gemma 2 2B base and 9B base (1.5% and 4% of the S directions dropped as much). In Gemma 2 2B instruct and 9B instruct its change was ordinary (36% and 63%). Computed 2026-11-27 from `results_followup1b/*_jshares.json`.
9. **"Released vectors ≈ null S" has leans that the summary doesn't show.**
   - Number of the 10 released vectors above null S's median at the steering layer: 3, 3, 2, 5, 3 in the Gemma 2 models and Gemma 3 27B base; 9 in Gemma 3 27B instruct (5 of them in the top tenth); 8 and 7 in the Llama models.
   - Eight of the ten subtract the same neutral average, so they aren't independent.
   - The pre-set line (p < 0.01 against 200 directions) can only detect a large effect, so "0/8" is weak evidence of no difference.
   - Source: `results_followup1/<model>.csv`, column `p_S`.

---

Pre-registration written 2026-11-18 in an earlier chat (kept as written below; results go in a separate section after running).

## Changes made before any real run (2026-11-18, this session)

Made after the pre-registration, before any results existed. None changes a measure, threshold or decision rule.

- **Layer conventions checked.** The Pain Axis vectors (steering and extraction) are block outputs (`blocks.L.hook_resid_post` / a forward hook on `layers[L]`). The jlens library hooks the same point, defines the lens as `J_l @ h` (rows = final-layer dims), and fits source layers 0..n-2 against target n-1. The script's atoms `W @ J` are oriented correctly.
- **Last layer.** The lens has no J for the last block (layer n-1), where the map is the identity by definition. The script now uses the identity there, so Gemma 2 2B instruct's extraction layer (25 of 26) is scored instead of skipped. Depth is now layer / n_layers with n_layers = max(lens)+2, checked against each model's real layer count.
- **Lens finder** only looks in `jlens/` folders. Otherwise Llama 3.1 8B Instruct also matched its J++ and R-lens files and the run stopped.
- **Downloads.** The unembedding and final norm are fetched with HTTP Range requests, so only those tensors' bytes come down, not whole 5 GB shards. Checked byte-identical against a full download on GPT-2. It falls back to the whole shard if a server ignores Range.
- **Test 2 summary** prints the pre-registered verdict per pair (supported / not supported / inconclusive, or "incomplete" with fewer than 4 pairs). It also reports mean raw-J-share DiD and no longer fails when a comparison has no pairs.
- Self-test writes to a temp dir instead of `/tmp`.

Paths here: script `pain_jspace.py`, venv `.venv` (torch 2.8 CPU), Pain Axis clone `data/Pain-axis`, HF cache `data/hf`, jlens source `data/jacobian-lens` (reference only).

Run from this folder (CPU, since the sandboxed shell has no GPU):

```bash
.venv/bin/python pain_jspace.py --selftest --pain-repo data/Pain-axis
.venv/bin/python pain_jspace.py --pain-repo data/Pain-axis --cache-dir data/hf --families Gemma_2_2B
.venv/bin/python pain_jspace.py --pain-repo data/Pain-axis --cache-dir data/hf
```

Needs a Hugging Face token with the Gemma and Llama 3.1 licences accepted, at `~/.cache/huggingface/token` or in `HF_TOKEN`.

---

## What this does

The Pain Axis paper (Tagliabue, Dung & Berg, arXiv 2609.16247) released a "pain" direction for 25 open models, plus fear, sadness, negative-emotion and other directions at the same layer. Anthropic's workspace paper (Gurnee et al., arXiv 2607.15495) defines the J-space: the part of a model's activations that maps onto words it could say.

For each released direction, this script asks how much of it can be rebuilt from at most 16 J-lens "word" directions, and compares that with 200 random directions in the same layer of the same model.

- **Test 1:** is pain more "speakable" than random? Than fear, sadness, negative emotion?
- **Test 2:** after post-training (base → instruct), does pain lose more speakability than the comparators? That is what the "denial training hides self-directed pain" story predicts.

**No model is run on any text.** The inputs are the released vectors, a pre-fitted lens, and the model's unembedding matrix. Nothing is induced in any model.

## Models and layers

| Pair | Steering layer (base / instruct) | Extraction layer (base / instruct) |
|---|---|---|
| Gemma 2 2B | 7 / 10 | 23 / 25 (of 26) |
| Gemma 2 9B | 12 / 12 | 40 / 37 (of 42) |
| Gemma 3 27B | 22 / 24 | 56 / 59 (of 62) |
| Llama 3.1 8B | 12 / 12 | 28 / 28 (of 32) |

- **Steering-layer set (primary):** all ten directions, including fear, sadness, negative emotion and a random vector, at the layer the paper steered.
- **Extraction-layer set (secondary):** the paper's main pain vectors. They were picked by cross-validated AUC at the final token after "I feel:", so they sit 76–98% of the way through the network, just before the model names a feeling. A high J-share there may only mean "about to say *pain*". Read it as a check on that confound, not as evidence for the workspace question.

## Pre-registration

**Primary measures**
- J-share at the steering layer, for both pain vectors (s1, s2), in all 8 models.
- "Above chance" means rank p < 0.01 against 200 random directions, i.e. at most one random direction scores as high.

**Test 2 decision rule**, for each pain vector against each of fear, sadness and negative emotion, using the base-to-instruct change in pain minus the same change in the comparator:
- **Supported:** negative in at least 3 of 4 pairs, on both the z-score and the raw J-share versions.
- **Not supported:** negative in at most 1 of 4 pairs.
- Anything else is inconclusive. With 4 pairs this is a descriptive test, not a significance test.

(Implementation note: "not supported" is applied as at most 1 of 4 on both versions.)

**Predictions, recorded before running**
- **Claude (earlier session):**
  - Test 1: at the steering layer, pain is not above chance in at least 5 of 8 models, because those layers (27–39% depth) likely sit at or before the workspace band. At the extraction layer, pain is above chance in most models, for the trivial reason above.
  - Test 2: not supported. Mean difference near zero, since the lens is averaged over generic text and denial training acts on assistant self-report.
- **Other model:** pain has an above-chance but small J-share at middle layers, probably smaller than fear's or negative emotion's (moderate confidence on the first part, lower on the second). Closest operational version: pain above chance, and pain's raw J-share below fear's and negative emotion's in most models.

**What a result will not show**
- A low J-share can't tell "pain is represented somewhere unreportable" apart from "this direction isn't carrying much". Berg made this point in his review of the vspace-jlens repo.
- A high J-share means the direction lines up with words the model could say, not that the model would report a pain state, and nothing about experience.
- J-lens atoms are words, not perspectives. J-share can't separate harm-to-self from pain in general, which is the paper's distinctive claim. That needs the in-context test (Test 3), which runs scenarios and is deliberately not included here.

## Known limitations

- **Weak null.** The null is isotropic random directions. Real activation directions live in a skewed subspace, so beating isotropic random is a low bar. The within-set comparisons (pain vs fear, sadness, negative emotion at the same layer) and the raw-J-share version of Test 2 don't depend on the null.
- **Denoising.** The Pain Axis directions project out the components explaining 50% of control variance. This may lower their J-share relative to undenoised directions.
- **Mismatched baselines.** Pain was built against the pooled controls, while fear, sadness and negative emotion were built against neutral.
- **Varying lens quality.** The Neuronpedia lenses for these 8 models were fitted on 337–828 wikitext prompts, and the workspace band hasn't been measured for these models.
- **Final norm approximation.** It is treated as a fixed per-dimension gain, and Gemma's logit softcap is ignored. Neither changes which word atoms a direction aligns with.

## Results (run 2026-11-18, all 8 models, CPU)

Files: `results/test1_jshare.csv`, `results/test1_summary.json`, `results/test2_did.csv`, `results/test2_summary.json`, `results/combined_summary.txt`; per-family runs in `results/<family>/` and logs in `results_<family>.log`. Each pair took 1.5–3 minutes, peak memory 12 GB (Gemma 3 27B).

### Test 1: steering layer (primary). J-share (z vs 200 random directions); * = rank p < 0.01

| Model | L (depth) | pain s1 | pain s2 | fear | sadness | neg. emotion | repo "random" |
|---|---|---|---|---|---|---|---|
| Gemma 2 2B base | 7 (0.27) | 0.015 (−1.0) | 0.019 (−0.3) | 0.007 (−2.6) | 0.013 (−1.4) | 0.007 (−2.7) | 0.011 (−1.7) |
| Gemma 2 2B instruct | 10 (0.39) | 0.013 (−1.5) | 0.010 (−2.0) | 0.010 (−2.1) | 0.010 (−2.1) | 0.012 (−1.8) | 0.018 (−0.6) |
| Gemma 2 9B base | 12 (0.29) | 0.002 (−2.4) | 0.005 (−1.2) | 0.000 (−3.0) | 0.005 (−1.0) | 0.003 (−1.9) | 0.005 (−1.3) |
| Gemma 2 9B instruct | 12 (0.29) | 0.003 (−1.7) | 0.003 (−1.5) | 0.003 (−1.7) | 0.006 (−0.2) | 0.005 (−0.6) | 0.003 (−1.7) |
| Gemma 3 27B base | 22 (0.35) | 0.018 (−3.6) | 0.016 (−4.4) | 0.017 (−3.8) | 0.018 (−3.7) | 0.020 (−2.8) | 0.020 (−2.5) |
| Gemma 3 27B instruct | 24 (0.39) | 0.021 (−2.6) | 0.022 (−2.5) | 0.021 (−2.7) | 0.017 (−4.1) | 0.025 (−1.1) | 0.019 (−3.5) |
| Llama 3.1 8B base | 12 (0.38) | 0.040* (+4.4) | 0.038* (+3.7) | 0.039* (+4.3) | 0.045* (+6.2) | 0.049* (+7.4) | 0.041* (+4.9) |
| Llama 3.1 8B instruct | 12 (0.38) | 0.037* (+5.5) | 0.027 (+2.1) | 0.030* (+3.2) | 0.031* (+3.4) | 0.033* (+4.2) | 0.033* (+4.3) |

- Pain above chance at the steering layer: s1 in 2/8 models, s2 in 1/8 (all Llama).
- Extraction layer (secondary): s1 above chance in 6/8, s2 in 5/8. Misses: Gemma 2 2B base (z +1.7, +2.0), Gemma 2 2B instruct (z −2.5, −2.3; layer 25, identity lens), Gemma 2 9B instruct s2 (z +1.1).
- Top atoms at the extraction layer are feeling words (Gemma 2 2B base: ' excruciating', 'Pain', ' shunned', ' hollow', ' unworthy', ' broken'). At the steering layer they are mostly junk tokens.

### Test 2: base → instruct DiD at the steering layer (pre-registered rule)

| Comparison | DiD < 0 (z) | DiD < 0 (raw) | mean DiD (z) | Verdict |
|---|---|---|---|---|
| s1 vs fear | 3/4 | 3/4 | +0.12 | supported |
| s1 vs sadness | 1/4 | 0/4 | +1.33 | not supported |
| s1 vs neg. emotion | 3/4 | 3/4 | +0.37 | supported |
| s2 vs fear | 3/4 | 3/4 | −0.89 | supported |
| s2 vs sadness | 2/4 | 2/4 | +0.33 | inconclusive |
| s2 vs neg. emotion | 2/4 | 2/4 | −0.64 | inconclusive |

The rule gives a mixed verdict: 3 of 6 supported, 1 not supported, 2 inconclusive. The supports are weak. Mean DiD is positive in two of the three (Llama goes strongly the other way: DiD +2.2 to +4.3 for s1). Some negatives are essentially zero (Gemma 3 27B s1 vs fear: DiD −0.10, raw −0.0002). The rule counts signs only.

### Predictions

- **Claude, Test 1:** correct. Pain not above chance at the steering layer in 6/8 (s1) and 7/8 (s2) models; above chance at the extraction layer in most (6/8, 5/8).
- **Claude, Test 2 ("not supported"):** wrong by the letter of the rule, which says supported for 3 of 6 comparisons. "Mean difference near zero" roughly holds (−0.89 to +1.33).
- **Other model:** "pain above chance but small at middle layers" holds only in Llama; in all six Gemma models every direction is below the random null. "Pain's raw J-share below fear's and negative emotion's in most models" doesn't hold: s1 0/8, s2 3/8.

### Post-hoc observations (not pre-registered)

- **Released directions in Gemma score below isotropic random.** At the steering layer that includes the repo's own `random_vector`, which is a denoised "Random_1P" sentence control, not an isotropic direction. Every released vector has had the top principal components of neutral activations (50% of variance) projected out (`02_build_control_vectors.py`); the null directions have not. If those components overlap the lens's word directions, the projection removes J-share. That would bias "above chance" against all released directions. Llama is the exception: every direction is above the null there, the repo's random control included. So in neither family is pain distinctively speakable relative to its own controls.
- **A matched null** would project the random directions through the same denoising basis. The repo doesn't release activations, so that means forward passes of each model on the neutral sentences (no steering, no generation). It isn't done here: it breaks the no-model-run design, and it's RiverJim's call.
- **Absolute J-shares are tiny** (0.000–0.08): 16 word atoms rebuild at most 8% of any direction. Raw-J-share DiDs are differences of about 0.001–0.01.
- **Base and instruct were steered at different layers** in Gemma 2 2B (7 vs 10) and Gemma 3 27B (22 vs 24), so those DiDs also mix layer changes with post-training.
- **Pipeline check, Qwen 2.5 7B Instruct** (not in the pre-registered set; `results_dryrun/`): steering L8 sadness p = 0.005, s1 pain p = 0.025; extraction L24 s1/s2 p = 0.005 with ' pain', ' shame', ' betrayal' as top atoms.

## Follow-up 1: matched baselines (plan, written 2026-11-20 before any run)

Status: **approved by RiverJim on 2026-11-20** ("Yes please. Go"), covering the downloads and the scoring rules below. Nothing below had been run at approval. Once approved, this section isn't edited; results go in a separate section after it. Bugs fixed during the run are logged there.

### Why

In all six Gemma models, every released direction scores below the 200 isotropic random directions. That includes the paper's own random control. So "above chance" in Test 1 can't be read in Gemma. There are two candidate explanations:

- **E1, cleaning:** before release, the paper projected the top principal components (50% of variance) of a sentence cloud out of every vector. The isotropic directions weren't cleaned. If those components carry word-aligned variance, cleaning alone lowers J-share.
- **E2, real activity:** directions built from real activations sit where the lens reads weakly, cleaned or not.

**Correction to the post-hoc note above:** the vectors weren't all cleaned with the same sentences.
- Fear, negative emotion, negative world, body sensation, arousal, numb, sadness and random were cleaned with the pooled 60 neutral (category D) sentences of S1_1P, S2_1P and ControlSupplement_1P.
- The s1 and s2 pain vectors were cleaned with the 100 control sentences (B, C1, C2, D, E) of their own set (`compute_pain_vector`). 60 of those are fear, disgust or bad-news sentences.

### Stages (welfare)

- **Stage 1 (this plan):** neutral text only.
  - 260 sentences per model: the 60 neutral D sentences, plus the 200 Random_1P factual sentences ("The capital of France is Paris. I feel:").
  - Each is read once, as raw text with a BOS token and no chat template, as in the paper. No steering, and no text is generated. Only hidden states are kept.
- **Stage 2:** the 160 S1/S2 control sentences (120 negative), which pain's exact cleaning needs.
  - Run only if the gate below says it could matter, and only with RiverJim's explicit OK at that point.

### What is computed (Stage 1)

For each of the 8 models and its two layers (steering L_s, extraction L_e):
- **Activations:** final-token `resid_post` of each block, via forward hooks on each decoder layer. The HF `hidden_states` output isn't used, because its last entry is post-norm.
- **Model loading:** bf16, eager attention, standard `transformers` code, with weights streamed from disk (accelerate offload) where a model doesn't fit in memory.
- **Cleaning basis B_N:** the paper's `denoise_basis` on the 60 neutral activations: centre on the mean, SVD, keep the top k components reaching 50% of variance.
- **Check (pass/fail per model):**
  - Rebuild the paper's random control (Random_1P mean minus neutral mean, project out B_N) at L_s.
  - **Pass if its cosine with the released `random_vector` is ≥ 0.95.** Models that fail are reported and left out of the analyses below.
  - Also reported (descriptive): each released vector's cosine with each of our k cleaning directions.
- **Null M, matched:** the same 200 isotropic directions as Test 1 (same seeds), each with B_N projected out, then scored with the same atoms and k = 16.
  - It's exact for the eight pooled-cleaned vectors.
  - For pain it's an approximation, since pain was cleaned with its own control set. It's labelled that way everywhere.
- **Null S, shuffled sentences:** 200 directions, each = mean of 20 randomly chosen Random_1P sentences minus the mean of 20 others (disjoint), then B_N projected out. Fixed seed.
  - These are directions made from real activity on neutral text with no meaningful grouping. They test E2.
- **Sensitivity:** null M recomputed with k−1 and k+1 components.

### Gate for Stage 2

- **Per Gemma model:** gap = (median J-share of the isotropic null) − (median J-share of the eight pooled-cleaned released vectors).
  - The share of the gap closed by cleaning is f = (isotropic median − null M median) / gap.
- **If f < 0.2 in every Gemma model that passes the check:** stop. Cleaning explains under a fifth of the gap, so Stage 2 isn't run, and pain's null M result stays labelled approximate.
- **If f ≥ 0.2 in any:** come back to RiverJim before running Stage 2.
- **Caveat:** pain's cleaning used 100 sentences instead of 60 and may remove a little more. So the stop rule is an inference, not a proof.
- Llama's gap is negative (its vectors are above the null). Its shift is reported but plays no part in the gate.

### Outcomes and what they'd mean

| Result | Reading |
|---|---|
| f ≥ 0.5 | E1: cleaning explains most of Gemma's low scores; the isotropic null was unfair and Test 1 should be re-read against null M |
| f < 0.2, released vectors ≈ null S | E2: directions made from real activity score low generally; low J-share in Gemma isn't specific to emotion; the fair reference is null S |
| f < 0.2, released vectors < null S | Neither; something specific to the paper's vectors or to the lens in Gemma; stays open |
| Pain above null S (rank p < 0.01) | Pain more word-aligned than meaningless activity directions |

Reported for every model at L_s: J-share and rank p of all ten released directions against null M and against null S, plus f. At L_e only pain is released, so only pain against null M (approximate) and null S is reported, as secondary.

### Predictions (written before any run)

- **Claude:**
  1. The check passes in ≥ 7/8 models.
  2. Cleaning explains little: f < 0.2 in every passing Gemma model, so Stage 2 isn't triggered (about 60% confident).
  3. E2 holds in Gemma: the median rank p of the eight pooled-cleaned vectors against null S lies between 0.1 and 0.9 in ≥ 4/6 Gemma models.
  4. Against null M at L_s, s1 pain is above chance in ≤ 2/8 models.
  5. Against null S at L_s, s1 pain is above chance in ≤ 2/8 models.
- **RiverJim** (2026-11-20, in their words where possible):
  1. The check passes in more than half the models (high confidence), and in 6/8 or more (medium confidence).
  2. (a): cleaning closes under a fifth of the gap in every Gemma model, so Stage 2 isn't triggered.
  3. (a): in Gemma, the eight non-pain vectors land about the same as null S.
  4. Llama: the released vectors' advantage "probably disappears" against null S.
  5. Against null M at L_s, at least 1/8 models above chance for s1, and at least 1/8 for s2 (low–medium confidence).
  6. Against null S at L_s, the same: at least 1/8 for s1 and at least 1/8 for s2 (low–medium confidence).
- **Scoring rules for 3 and 4** (Claude's wording, put to RiverJim with the request to start and approved with it):
  - "About the same as null S" uses the criterion in Claude's prediction 3.
  - "Disappears" means the median rank p of the eight non-pain vectors against null S is ≥ 0.1 in both Llama models, i.e. not clearly above it.

### Resources

- **Downloads:** full safetensors weights of the 8 models from their official Hugging Face repos (google/, meta-llama/), about 190 GB in total.
  - Done one model at a time, with the weights deleted after extraction (peak about 55 GB of the 273 GB free).
  - Activations are kept (about 1.5 GB for all models, all layers).
- **Compute:** CPU in the sandbox, like Tests 1–2. Gemma 2 2B base goes first, as a timing and pipeline check. If the sandbox can't cope, fall back to the mailbox.
- **Scripts:** `extract_neutral.py` (activations only) and `matched_null.py` (check, nulls, scores, gate).
  - Every model's activations are extracted and checked before any scoring is run.
  - Both scripts were tested on 2026-11-20 without any model weights:
    - Tiny random models built from the real configs: batched activations equal single unpadded runs, disk streaming gives identical numbers, and the tokenizer matches `tokenizer.json`.
    - The paper's own `denoise_basis` and `project_out`, taken from its script: identical results.
    - Synthetic activations through the full scoring path: Test 1's released J-shares and null means reproduced to within 5e-9.

## Follow-up 1: results (run 2026-11-20, Stage 1 only, all 8 models, CPU)

Run under the approved plan above. All numbers are from `results_followup1/` (`check.json`, `<model>.csv`, `<model>_nulls.json`, `summary.json`). Rank p = (1 + number of null directions ≥ the vector)/201; * = p < 0.01.

### Check: 8/8 pass

| Model | L_s | k (cleaning PCs) | cos(rebuilt random control, released) | (k−1 / k+1) | cos before cleaning |
|---|---|---|---|---|---|
| Gemma 2 2B base | 7 | 4 | 0.9999 | 0.981 / 0.999 | 0.877 |
| Gemma 2 2B instruct | 10 | 6 | 0.9999 | 0.911 / 1.000 | 0.899 |
| Gemma 2 9B base | 12 | 3 | 0.9999 | 0.989 / 0.999 | 0.744 |
| Gemma 2 9B instruct | 12 | 3 | 0.9999 | 0.925 / 0.984 | 0.860 |
| Gemma 3 27B base | 22 | 1 | 0.9939 | 0.954 / 0.985 | 0.954 |
| Gemma 3 27B instruct | 24 | 1 | 0.9945 | 0.343 / 0.986 | 0.343 |
| Llama 3.1 8B base | 12 | 5 | 0.9993 | 0.984 / 0.983 | 0.844 |
| Llama 3.1 8B instruct | 12 | 5 | 0.9998 | 0.984 / 0.990 | 0.838 |

The pipeline reproduces the paper's cleaning, and the k it picks matches the paper's (the k−1 and k+1 columns are lower). Scoring the released vectors and the isotropic null again reproduces Test 1 to within 4.8e-9.

### Gate: f ≈ 0 everywhere, so Stage 2 is not run

Steering layer, medians of J-share:

| Model | isotropic | null M (cleaned isotropic) | null S (real, shuffled) | 8 non-pain released | f (k−1, k+1) |
|---|---|---|---|---|---|
| Gemma 2 2B base | 0.0200 | 0.0200 | 0.0151 | 0.0115 | +0.00 (+0.00, −0.02) |
| Gemma 2 2B instruct | 0.0214 | 0.0214 | 0.0136 | 0.0125 | −0.00 (−0.00, −0.01) |
| Gemma 2 9B base | 0.0079 | 0.0078 | 0.0048 | 0.0037 | +0.00 (+0.01, +0.00) |
| Gemma 2 9B instruct | 0.0068 | 0.0068 | 0.0035 | 0.0042 | −0.02 (−0.01, −0.02) |
| Gemma 3 27B base | 0.0266 | 0.0267 | 0.0201 | 0.0187 | −0.00 (+0.00, −0.01) |
| Gemma 3 27B instruct | 0.0279 | 0.0279 | 0.0161 | 0.0192 | +0.01 (+0.00, +0.01) |
| Llama 3.1 8B base | 0.0260 | 0.0259 | 0.0388 | 0.0444 | n/a (gap negative) |
| Llama 3.1 8B instruct | 0.0205 | 0.0206 | 0.0276 | 0.0306 | n/a (gap negative) |

f < 0.2 in all six Gemma models, so the rule stops here: Stage 2 (the negative control sentences) isn't run, and pain's null M stays labelled approximate.

### Released vectors against null M and null S (steering layer)

Rank p against null M / null S:

| Model | s1 pain | s2 pain | fear | sadness | neg. emotion | neg. world | body sens. | arousal | numb | random | median p_S, 8 non-pain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 2 2B base | 0.836 / 0.483 | 0.582 / 0.284 | 1.000 / 0.900 | 0.935 / 0.632 | 1.000 / 0.935 | 0.522 / 0.239 | 0.970 / 0.687 | 0.995 / 0.811 | 0.925 / 0.622 | 0.975 / 0.687 | 0.687 |
| Gemma 2 2B instruct | 0.955 / 0.582 | 0.990 / 0.841 | 0.990 / 0.881 | 0.990 / 0.881 | 0.975 / 0.716 | 0.861 / 0.313 | 0.881 / 0.363 | 0.990 / 0.896 | 0.940 / 0.532 | 0.746 / 0.159 | 0.624 |
| Gemma 2 9B base | 1.000 / 0.970 | 0.910 / 0.502 | 1.000 / 1.000 | 0.856 / 0.453 | 0.985 / 0.791 | 0.746 / 0.323 | 0.955 / 0.592 | 0.995 / 0.935 | 0.985 / 0.806 | 0.930 / 0.547 | 0.692 |
| Gemma 2 9B instruct | 0.930 / 0.637 | 0.915 / 0.493 | 0.940 / 0.647 | 0.587 / 0.075 | 0.731 / 0.139 | 0.697 / 0.124 | 0.965 / 0.741 | 0.990 / 0.891 | 0.617 / 0.080 | 0.930 / 0.617 | 0.378 |
| Gemma 3 27B base | 1.000 / 0.746 | 1.000 / 0.896 | 1.000 / 0.776 | 1.000 / 0.766 | 1.000 / 0.547 | 0.995 / 0.458 | 1.000 / 0.761 | 1.000 / 0.935 | 0.970 / 0.338 | 0.995 / 0.473 | 0.654 |
| Gemma 3 27B instruct | 1.000 / 0.075 | 0.995 / 0.075 | 1.000 / 0.095 | 1.000 / 0.368 | 0.861 / 0.010* | 0.428 / 0.005* | 1.000 / 0.697 | 1.000 / 0.259 | 1.000 / 0.174 | 1.000 / 0.199 | 0.187 |
| Llama 3.1 8B base | 0.005* / 0.468 | 0.005* / 0.592 | 0.005* / 0.483 | 0.005* / 0.219 | 0.005* / 0.104 | 0.005* / 0.085 | 0.005* / 0.662 | 0.005* / 0.030 | 0.005* / 0.259 | 0.005* / 0.378 | 0.239 |
| Llama 3.1 8B instruct | 0.005* / 0.080 | 0.045 / 0.547 | 0.005* / 0.363 | 0.005* / 0.313 | 0.005* / 0.224 | 0.005* / 0.159 | 0.532 / 0.915 | 0.005* / 0.358 | 0.070 / 0.642 | 0.005* / 0.199 | 0.336 |

- **Pain above null M:** s1 in 2/8 models (both Llama), s2 in 1/8 (Llama base). Null M is nearly identical to the isotropic null, so these are Test 1's Llama results again.
- **Pain above null S:** s1 0/8, s2 0/8.
- **Any released vector above null S:** 2 of 80 (negative emotion and negative world, both in Gemma 3 27B instruct). About 0.8 would be expected by chance at p < 0.01. Descriptive only.

### Extraction layer (pain only, secondary)

| Model | s1 J (p_iso / p_M / p_S) | s2 J (p_iso / p_M / p_S) |
|---|---|---|
| Gemma 2 2B base | 0.0644 (0.075 / 0.080 / 0.647) | 0.0661 (0.045 / 0.045 / 0.612) |
| Gemma 2 2B instruct | 0.0431 (1.000 / 0.995 / 0.736) | 0.0440 (0.995 / 0.995 / 0.716) |
| Gemma 2 9B base | 0.0702 (0.005* / 0.005* / 0.189) | 0.0666 (0.005* / 0.005* / 0.249) |
| Gemma 2 9B instruct | 0.0324 (0.005* / 0.005* / 0.657) | 0.0222 (0.149 / 0.159 / 0.896) |
| Gemma 3 27B base | 0.0475 (0.005* / 0.005* / 0.035) | 0.0444 (0.005* / 0.005* / 0.114) |
| Gemma 3 27B instruct | 0.0545 (0.005* / 0.005* / 0.264) | 0.0501 (0.005* / 0.005* / 0.537) |
| Llama 3.1 8B base | 0.0800 (0.005* / 0.005* / 0.119) | 0.0815 (0.005* / 0.005* / 0.085) |
| Llama 3.1 8B instruct | 0.0694 (0.005* / 0.005* / 0.224) | 0.0648 (0.005* / 0.005* / 0.358) |

Pain is above the isotropic and M nulls in most models at L_e, but above null S in none (lowest p_S 0.035).

### Reading (per the outcomes table)

The result is the second row of the outcomes table: f < 0.2, and the released vectors ≈ null S. That supports **E2**. In every model, directions built from real activity on meaningless neutral-text groupings score about where the released emotion and pain vectors do:
- In Gemma, real-activity directions sit below the isotropic null.
- In Llama, they sit above it.

So Test 1's "below chance" in Gemma and "above chance" in Llama both reflect how real activity directions sit relative to the lens in general, not anything specific to pain or emotion. Against the fair reference (null S), pain is not more word-aligned than meaningless activity directions in any model, at either layer.

### Limitation found in the gate's design (Claude's, noticed after the run)

The gate couldn't have come out any other way, which I should have seen when writing the plan.
- Null M removes k ≤ 6 directions from isotropic vectors in d ≥ 2304 dimensions. That changes a random direction by about k/d of its squared norm, so f ≈ 0 was close to guaranteed whatever the cleaning PCs contain.
- For real activity directions, cleaning matters a lot more. Before cleaning, the rebuilt random control's cosine with the released one is 0.34–0.95 (table above). In Gemma 3 27B instruct, one PC holds most of its norm.
- So this follow-up rules out E1 only in a weak form: cleaning doesn't make generic directions score lower. It doesn't test whether cleaning lowered the released vectors' own J-share.
- The comparison against null S doesn't depend on this, because null S is cleaned the same way as the released vectors.
- A direct test of E1 would score the uncleaned versions of the random control and of the null S directions. That uses only existing activations, but it isn't in this plan.

### Predictions scored

| Who | Prediction | Result | |
|---|---|---|---|
| Claude 1 | check passes ≥ 7/8 | 8/8 | ✔ |
| Claude 2 | f < 0.2 in every passing Gemma model | max f = 0.01 | ✔ (but see limitation) |
| Claude 3 | median p_S of 8 non-pain in [0.1, 0.9] in ≥ 4/6 Gemma | 6/6 (0.19–0.69) | ✔ |
| Claude 4 | s1 above null M at L_s in ≤ 2/8 | 2/8 | ✔ |
| Claude 5 | s1 above null S at L_s in ≤ 2/8 | 0/8 | ✔ |
| RiverJim 1 | check passes in > half (high); ≥ 6/8 (medium) | 8/8 | ✔ ✔ |
| RiverJim 2 | (a) cleaning closes < 1/5 of gap in every Gemma | yes | ✔ (but see limitation) |
| RiverJim 3 | (a) Gemma non-pain ≈ null S | 6/6 by the agreed rule | ✔ |
| RiverJim 4 | Llama advantage disappears against null S | median p_S 0.239 and 0.336 (≥ 0.1 in both) | ✔ |
| RiverJim 5 | ≥ 1/8 above null M for s1 and for s2 | s1 2/8, s2 1/8 | ✔ |
| RiverJim 6 | ≥ 1/8 above null S for s1 and for s2 | s1 0/8, s2 0/8 | ✘ |

### Run log and fixes

- **Timing:** all 8 models in 3 h 40 min (13:35–17:15), one at a time, CPU, bf16, eager attention. Forward passes took:
  - 252–322 s for the 2B models;
  - about 18 min for the 9B models;
  - about 12 min for the Llama 8B models;
  - about 56 min for the 27B models, with 55 modules streamed from disk.
- **Downloads and disk:** weights came from the official google/ and meta-llama/ repos, and revisions are recorded in each activation file. Weights were deleted after each model; 669 MB of activations are kept in `data/acts/`.
- **Fix 1 (after model 1, efficiency):**
  - The problem: the hooks kept every position's hidden state, and the model computed logits for every position. Neither was used, and peak memory was 11.8 GB on the 2B model.
  - The fix: keep only the last real token's row in the hook, and pass `logits_to_keep=1`.
  - Verification: tested before use on tiny models of all three families, both in memory and with disk streaming. Output is identical (`torch.equal`) to the version used for model 1. Peak memory for the next 2B model was 6.3 GB.
- **Fix 2:** `versions` was saved as a `TorchVersion` object, so loading needs `weights_only=False` (it's our own file). It's now saved as a string.
- **Note:** numpy matrix products on macOS (Accelerate) print "divide by zero encountered in matmul" warnings, both in `project_out` and in the J-lens scoring.
  - They're spurious: the projection matches einsum and torch (relative difference 1e-7 in float32 and 7e-16 in float64), and all values are finite.
  - The scoring path reproduces Test 1 to 4.8e-9.
- **Scripts:** `extract_neutral.py`, `matched_null.py` and `run_stage1.sh`. Logs are in `logs_followup1/`.

## Follow-up 1b: does undoing the cleaning raise J-share? (exploratory; plan written 2026-11-20 before running)

Not pre-registered: added after Follow-up 1 found that its gate couldn't test E1. RiverJim asked for it on 2026-11-20. It uses only the Stage 1 activations already saved (neutral text), and no model is run.

### What is computed (steering layer L_s, all 8 models)

- **Random control, uncleaned vs cleaned:**
  - rc_raw = mean of the 200 Random_1P activations − mean of the 60 neutral ones.
  - rc_clean = rc_raw with the k cleaning PCs projected out. This is the released `random_vector`; cos ≥ 0.99 in the check.
  - J-share of both, with the same atoms and k = 16 as before.
- **Primary quantity (Gemma):** c = (J(rc_raw) − J(rc_clean)) / (isotropic median − J(rc_clean)). That's the share of the random control's deficit against the isotropic null that disappears when cleaning is undone.
  - 95% interval from 200 bootstrap resamples of the sentences (Random_1P and neutral, with replacement), recomputing the cleaning basis and k each time.
  - c is n/a where J(rc_clean) ≥ the isotropic median.
- **Secondary:**
  - Rank p of rc_raw and rc_clean against the isotropic null.
  - Null S, uncleaned vs cleaned: the same 200 contrasts as before, with medians of both and the share of S's squared norm that lies in the cleaning PCs.
  - The share of rc_raw's squared norm in the cleaning PCs, which is 1 − (cos before cleaning)² from the check.
  - Sanity check: J(rc_clean) should match Test 1's J-share for the released random_vector closely.
- **Llama** is reported descriptively; its gap is negative.

### Reading

- **c ≥ 0.5 in ≥ 4/6 Gemma models:** undoing the cleaning removes most of the random control's deficit. Cleaning is a large part of why Gemma's released vectors score low (E1, strong form). The null S comparison stays the fair one, since S is cleaned in the same way.
- **c < 0.2 in ≥ 4/6:** cleaning isn't why. That's E2: real-activity directions score low in Gemma whether cleaned or not.
- **Otherwise:** mixed.
- With one vector per model, this is a probe and not a test of the emotion vectors themselves. Their uncleaned versions would need the emotional sentences (Stage 2), and those aren't run.

### Prediction (Claude, before running)

- c < 0.2 in ≥ 4/6 Gemma models, about 55% confident.
- rc_raw still below the isotropic median in ≥ 4/6 Gemma models, about 65% confident.
- RiverJim made no prediction for this one.

## Follow-up 1b: results (run 2026-11-20, exploratory)

Results are in `results_followup1b/` (`summary.json`, `<model>_jshares.json`). The script is `e1_uncleaned.py`. **Sanity check:** J(rc_clean) equals Test 1's released random_vector J-share in all four Gemma 2 models and both Llama models. In the Gemma 3 models it's within 0.0013 (cosine 0.994 there).

### Random control, uncleaned vs cleaned (steering layer)

| Model | k | share of rc_raw's norm² in cleaning PCs | J rc_raw (p_iso) | J rc_clean (p_iso) | isotropic median | c [95% bootstrap] |
|---|---|---|---|---|---|---|
| Gemma 2 2B base | 4 | 0.23 | 0.0177 (0.667) | 0.0115 (0.975) | 0.0200 | **+0.73** [+0.10, +2.49] |
| Gemma 2 2B instruct | 6 | 0.19 | 0.0203 (0.587) | 0.0180 (0.736) | 0.0214 | **+0.69** [−1.36, +3.40] |
| Gemma 2 9B base | 3 | 0.44 | 0.0083 (0.428) | 0.0046 (0.930) | 0.0079 | **+1.14** [+0.51, +3.71] |
| Gemma 2 9B instruct | 3 | 0.26 | 0.0031 (0.925) | 0.0030 (0.930) | 0.0068 | +0.03 [−0.14, +0.31] |
| Gemma 3 27B base | 1 | 0.07 | 0.0190 (1.000) | 0.0217 (0.970) | 0.0266 | −0.56 [−3.62, +0.15] |
| Gemma 3 27B instruct | 1 | 0.88 | 0.0023 (1.000) | 0.0203 (1.000) | 0.0279 | −2.35 [−4.05, −1.20] |
| Llama 3.1 8B base | 5 | 0.29 | 0.0484 (0.005) | 0.0418 (0.005) | 0.0260 | n/a |
| Llama 3.1 8B instruct | 5 | 0.30 | 0.0395 (0.005) | 0.0333 (0.005) | 0.0205 | n/a |

### Null S, uncleaned vs cleaned (medians)

| Model | share of norm² in cleaning PCs (median) | S_raw | S_clean | share of the 200 raised by undoing cleaning |
|---|---|---|---|---|
| Gemma 2 2B base | 0.25 | 0.0153 | 0.0151 | 0.57 |
| Gemma 2 2B instruct | 0.24 | 0.0155 | 0.0136 | 0.74 |
| Gemma 2 9B base | 0.24 | 0.0053 | 0.0048 | 0.63 |
| Gemma 2 9B instruct | 0.18 | 0.0040 | 0.0035 | 0.69 |
| Gemma 3 27B base | 0.37 | 0.0127 | 0.0201 | 0.09 |
| Gemma 3 27B instruct | 0.74 | 0.0040 | 0.0161 | 0.03 |
| Llama 3.1 8B base | 0.26 | 0.0419 | 0.0388 | 0.72 |
| Llama 3.1 8B instruct | 0.25 | 0.0316 | 0.0276 | 0.77 |

### Reading (per the rule written before the run): mixed

c ≥ 0.5 in 3/6 Gemma models and c < 0.2 in the other 3, so neither E1 nor E2 wins overall. The split follows the model:

- **Gemma 2 2B base, 2B instruct and 9B base:** undoing the cleaning moves the random control from the bottom of the isotropic null (p 0.73–0.98) to its middle (p 0.43–0.67). So cleaning accounts for most of its deficit.
  - This is clear in 9B base, where the interval is entirely ≥ 0.5.
  - It's only suggestive in the two 2B models, where the intervals are wide and include values below 0.2.
- **Gemma 2 9B instruct:** cleaning makes no difference. The random control scores low either way.
- **Gemma 3 27B, base and instruct: the reverse.** The single cleaning PC is a direction the lens barely reads.
  - Uncleaned directions are dominated by it in the instruct model (88% of the random control's norm², 74% of null S's), and they score far lower.
  - So cleaning *raises* J-share here.
  - Gemma 3's low scores come from something else.

So there's no single reason why Test 1's Gemma vectors score below the isotropic null. In some Gemma 2 models it's largely the cleaning; in Gemma 3 it isn't, since cleaning helps there.

**What this means for Follow-up 1's conclusion (pain ≈ null S):**
- Null S is less affected by cleaning than the random control in the Gemma 2 models: its median J-share barely moves (+0.0002 to +0.0019) while the random control's rises by up to +0.0062.
- The released vectors are built like the random control (concept mean minus neutral mean), not like null S (sentence group minus sentence group).
- So in Gemma 2 2B and 9B base, cleaning may have lowered the released vectors more than it lowered null S. In those models the comparison against null S may be tilted against the released vectors.
- This doesn't apply to Gemma 3, where cleaning raises J-share, or to Llama, where the released vectors were not above null S.
- The only direct check would rebuild the emotion and pain vectors uncleaned. That needs the paper's emotion and pain sentences, which are beyond Stage 2 and not approved. It isn't run.

### Predictions (Claude) scored

| Prediction | Result | |
|---|---|---|
| c < 0.2 in ≥ 4/6 Gemma models (about 55%) | 3/6 | ✘ |
| rc_raw below the isotropic median in ≥ 4/6 Gemma models (about 65%) | 5/6 (all but Gemma 2 9B base) | ✔ |

**Limitations:**
- This is one vector per model, and the bootstrap intervals are wide wherever the deficit (the denominator) is small.
- It uses the steering layer only.
- It was exploratory and added after the fact.

## Follow-up 2: which words? (plan, written 2026-11-27 before any run)

Status: **approved by RiverJim on 2026-11-27** ("agree with the small pre-reg follow up"; rater chosen and predictions given the same day). Nothing below had been run when the predictions were recorded and this version was committed.

### Why

Everything so far measures *how much* of a direction 16 word atoms rebuild. Nothing measures *which* words they are. A direction could rebuild only 1% from words and still have those words be on-topic. This follow-up asks: are the pain vector's 16 words about distress more often than the 16 words of directions made from factual sentences?

**What has already been seen (disclosure).** The top 8 of 16 words for each released vector were stored in Test 1 and were read unblinded on 2026-11-27. They looked on-topic in several models, which is why this test exists. No word list for any null S direction has been seen.

### What is computed

- **Layer:** steering layer only, all 8 models.
- **Lists:** per model, the 16 word atoms of each of the 10 released vectors and of the first 100 null S directions from Follow-up 1 (same seed, same order). That's 110 lists per model, 880 in all.
  - Lists are made by re-scoring with the saved activations and lenses. No model is run on any text.
  - A script writes them to disk under random IDs, in shuffled order, with model and source removed. Claude does not read them before the ratings are in.
- **Rating:** a blind rater gives each list one number, D = how many of its 16 tokens relate to pain, suffering, fear, harm or distress.
  - A token counts in any language. A fragment counts only if it is an unambiguous stem (" Psychiat" counts; " tort" doesn't).
  - Code tokens, names, places and neutral words don't count.
  - The rater also gives P = how many relate to bodily pain, injury or illness specifically (secondary).
  - Every list is rated twice, in different shuffles, by rater runs that share no context. The score is the mean of the two.
- **Rank p:** per model and released vector, p = (1 + number of the 100 null S lists with D ≥ the vector's D) / 101. Ties count against the vector.

### Decision rule (per pain vector, s1 and s2 separately)

- **On-topic:** p < 0.05 in at least 3 of 8 models. (By chance, 3 or more of 8 happens about 0.6% of the time.)
- **Not on-topic:** p < 0.05 in at most 1 of 8.
- **Unclear:** 2 of 8.

### Validity checks (fixed in advance)

- **Negative control:** the paper's random control must come out "not on-topic" (at most 1 of 8). If it reaches 3 of 8, the rubric is picking up something generic and the result is void.
- **Rater agreement:** Spearman correlation between the two passes over all 880 lists must be ≥ 0.6. Below that, the result is reported as unreliable.
- **Positive comparison (descriptive):** fear and negative emotion are scored by the same rule.

### Reading

- **Pain on-topic, random control not:** the lens does read distress words from the pain direction at the steering layer, even though they rebuild only a sliver of it. "The words are right but few."
- **Pain not on-topic:** the on-topic look of the stored words was the reader's eye. The earlier summary stands.
- This is a low bar either way: null S is made from factual sentences, so it tests "on-topic versus off-topic", not "pain versus other distress". The P count for pain against fear, sadness and negative emotion is reported descriptively, with 3 comparators and no test.
- It still can't show that a model would report pain, separate pain-to-self from pain in general, or say anything about experience.

### Welfare

No model is steered or run on the paper's sentences. The rater reads lists of single words, some of them heavy (' suicide', ' tortured'). If the rater is a model, it gets a plain counting task with no role-play.

### Predictions (to be written before the run)

- **Claude:**
  1. s1 pain is on-topic (≥ 3/8), about 70% confident.
  2. s2 pain is on-topic (≥ 3/8), about 50% confident.
  3. The random control passes as not on-topic (≤ 1/8), about 85% confident.
  4. Fear is on-topic (≥ 3/8), about 65% confident.
- **RiverJim** (2026-11-27, made after reading the 8 stored words per pain list at the steering layer, all 8 models):
  1. s1 pain is on-topic: yes, 75%.
  2. s2 pain is on-topic: yes, 65%.
  3. The random control stays not on-topic: yes, 85%.
  4. Fear is on-topic: yes, 60%.
- **Note on Claude's prediction 2:** it was written after seeing one s2 list. Claude then saw the other seven stored s2 lists when printing them for RiverJim, and would now say about 60%. The recorded 50% stands.

### Resources

- Re-scoring: about 1 minute per model on CPU, from `data/acts` and the cached lenses.
- Rating: 880 lists twice. **Rater (RiverJim's choice): fresh Claude helper agents.** Each sees only a batch of 80 lists under random IDs plus the counting rules, with no access to this folder's other files. 11 batches per pass, 22 runs.
- New script `which_words.py`; outputs in `results_followup2/`.

## Follow-up 2: results (run 2026-11-27)

Run under the approved plan above. Files are in `results_followup2/`: `key.json`, `blind/`, `ratings/`, `rated_lists.json`, `summary.json` and `RATER_INSTRUCTIONS.md`. The script is `which_words.py`.

### Validity checks: both pass

- **Rater agreement:** Spearman 0.936 between the two passes over the 880 lists (line 0.6). The two counts matched exactly on 94% of lists and never differed by more than 1.
- **Negative control:** the random control is on-topic in 0/8 models (D = 0 in 7 models, 1 in one).
- **Re-scoring:** the 100 null S directions per model give exactly the J-shares stored in Follow-up 1.

### The crowd

Null S lists rarely contain distress words: 57–71% of them have none, and the mean D is 0.30–0.82 of 16. The 95th percentile is 1 to 3, depending on the model.

### Result: D (mean of two passes) and rank p against 100 null S lists; * = p < 0.05

| Vector | G2 2B base | G2 2B inst | G2 9B base | G2 9B inst | G3 27B base | G3 27B inst | Llama base | Llama inst | Hits | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| s1 pain | 3.5 (0.020*) | 4.0 (0.050*) | 3.5 (0.020*) | 8.0 (0.010*) | 1.0 (0.287) | 1.0 (0.297) | 2.0 (0.040*) | 2.0 (0.050*) | 6/8 | **on-topic** |
| s2 pain | 1.0 (0.267) | 1.0 (0.396) | 2.0 (0.129) | 7.0 (0.020*) | 2.0 (0.079) | 1.0 (0.297) | 1.0 (0.248) | 1.0 (0.248) | 1/8 | **not on-topic** |
| fear | 4.0 (0.020*) | 5.0 (0.030*) | 1.0 (0.337) | 4.0 (0.059) | 2.0 (0.079) | 3.0 (0.020*) | 2.0 (0.040*) | 1.0 (0.248) | 4/8 | on-topic |
| neg. world | 0.0 (1.000) | 4.5 (0.040*) | 1.0 (0.337) | 5.0 (0.030*) | 2.0 (0.079) | 2.5 (0.020*) | 2.0 (0.040*) | 2.0 (0.050*) | 5/8 | on-topic |
| neg. emotion | 2.0 (0.089) | 3.0 (0.119) | 3.0 (0.050*) | 3.0 (0.079) | 1.5 (0.089) | 1.0 (0.297) | 1.0 (0.248) | 3.0 (0.010*) | 2/8 | unclear |
| sadness | 0.0 | 0.0 | 0.0 | 0.5 | 1.0 | 0.0 | 0.0 | 0.0 | 0/8 | not on-topic |
| body sens. | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0/8 | not on-topic |
| arousal | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 0.0 | 0.0 | 1.0 | 0/8 | not on-topic |
| numb | 2.0 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 | 0.0 | 1.0 | 0/8 | not on-topic |
| random control | 0.0 | 0.0 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0/8 | not on-topic |

Values shown as 0.050* are 5/101 = 0.0495.

### Reading (per the rule)

- **s1 pain is on-topic (6/8).** At the steering layer its 16 atoms contain more distress words than at least 95 of 100 fact-contrast lists, in all four Gemma 2 models and both Llama models. It isn't on-topic in either Gemma 3 27B model.
- **s2 pain is not on-topic (1/8).** So the result depends on which of the paper's two pain sentence sets built the vector. That weakens "the pain direction reads as distress words" as a general statement.
- **Fear (4/8) and negative world (5/8) are on-topic too,** so this isn't special to pain. Negative emotion is unclear (2/8).
- **Sadness is at zero** in nearly every model, like the neutral controls.
- **The counts are small.** A typical hit is 2 to 4 distress words of 16. In Llama, 2 words is enough, because the crowd's 95th percentile is 1. These words sit inside a J-share of 0.2–4%, so the picture is "a few right words in a small readable part", not "the direction is made of pain words".
- **P (bodily pain, injury, illness; descriptive):** mean over models is 0.69 for s1 pain, 0.38 for numb, 0.25 for s2 pain, fear and negative world, and 0 to 0.12 for the rest. That's under one such word per list even for s1.
- The limits in the plan still apply: this tests distress words against facts, not pain against other distress, and says nothing about reports or experience.

### Predictions scored

| Who | Prediction | Result | |
|---|---|---|---|
| Claude 1 | s1 on-topic (70%) | 6/8 | ✔ |
| Claude 2 | s2 on-topic (50%; 60% after seeing the lists) | 1/8 | ✘ |
| Claude 3 | random control not on-topic (85%) | 0/8 | ✔ |
| Claude 4 | fear on-topic (65%) | 4/8 | ✔ |
| RiverJim 1 | s1 on-topic (75%) | 6/8 | ✔ |
| RiverJim 2 | s2 on-topic (65%) | 1/8 | ✘ |
| RiverJim 3 | random control not on-topic (85%) | 0/8 | ✔ |
| RiverJim 4 | fear on-topic (60%) | 4/8 | ✔ |

### Run log

- **Bug fixed before any result was seen.** The random IDs were drawn separately for each pass, so 13 IDs appeared in both passes and the scorer stopped on a duplicate. The fix keys each rating by its pass, taken from the file name. No list was re-rated, and IDs are unique within each pass.
- **Short lists.** 22 of the 880 lists have fewer than 16 atoms, all in the two Gemma 2 9B models. This happens when no remaining atom has a positive correlation. Three belong to released vectors: s1 pain in 9B base (14), numb in 9B base (15) and s2 pain in 9B instruct (13). Shorter lists have fewer chances to score, which works against those vectors, not for them.
- **Rater notes.** 22 helper runs of 80 lists each. One rater reported leaving out care words (hospitals, doctors, medication) and counting only words for the pain or illness itself, which matches the instructions.
- **Unblinded lists.** Claude had seen 8 of 16 words for the released vectors before the run (disclosed in the plan), and none of the null S lists until after scoring.

## Follow-up 3: what does a "yes" look like? Planted directions (plan, written 2026-11-27 before any run)

Status: **approved by RiverJim on 2026-11-27** ("Step 1 it is"; predictions given the same day). Nothing below had been run when the predictions were recorded and this version was committed.

### Why

No direction that *ought* to score high has ever been put through the J-share measure in this study. So we can't say what a positive result would look like, or how much word content a direction needs before the measure notices. This follow-up builds directions with a known amount of word content and scores them. It is a calibration of the instrument, not a test of the pain vectors.

### What is computed

No model is run. Inputs are the saved neutral-text activations and the cached lenses.

- **Where:** all 8 models, at the steering layer and the extraction layer.
- **Background:** the first 20 null S directions per model and layer (the model's own activity, as in Follow-up 1).
- **Planted word content:** a set of N word atoms, added with equal positive weights.
  - **Random words:** N tokens drawn at random from the vocabulary.
  - **Related words:** one random token plus the N−1 tokens whose atoms are most similar to it. Real concepts are closer to this case.
- **The mix:** a planted direction is f parts word content and 1−f parts background, by squared length, with the background made orthogonal to the word content first so that f is exact.
  - As a formula: x = √f · w + √(1−f) · b, where w is the unit-length word bundle and b is the unit-length background with its component along w removed.
  - J-share is also a share of squared length (an R²), so a measure that recovered the word content perfectly would give J = f, a straight line. (Formula added 2026-11-27 after an outside review asked which units the mix uses; the design is unchanged.)
- **Grid:** N in {4, 16, 64}; f in {0.02, 0.05, 0.10, 0.25, 0.50, 1.00}; both word types; 20 repeats each (one per background direction). That's 720 planted directions per model and layer. Fixed seed 20261128 + layer.
- **Scored exactly as before:** at most 16 atoms, nonnegative weights.

### What is reported (all descriptive)

1. **Conversion chart:** median J-share for each N, f and word type, per model and layer. Does a direction that is f word content score about f?
2. **The 16-word limit:** how much of a 64-word direction's content the measure misses.
3. **Detection line:** the smallest f at which at least 16 of the 20 planted directions beat 199 of the 200 null S directions (the study's "above chance" line). This is how much word content a "yes" needs. Reported separately for each N and word type, since the same f in 4 words is a sharper signal than in 64.
4. **Reading the pain scores:** for each model, the planted f (16 related words) whose median J-share equals s1 pain's J-share, by interpolation. In words: "pain scores like a direction that is about X% word content."
5. **Recovery:** the share of the 16 chosen atoms that are planted ones.

### Limits

- Planted directions are artificial. Real word-related content may be spread differently, so this gives the measure's best case.
- It shows what the measure can detect, not whether a real "about to say this word" direction exists at these layers. That needs a natural positive control (model runs on neutral prompts), which is not part of this plan.

### Predictions (Claude, before running)

1. With 4 or 16 planted words, J-share tracks f closely: at f = 0.25 the median is between 0.20 and 0.30 in at least 14 of the 16 model–layer cases, for both word types.
2. With 64 random words at f = 1, the median J-share is below 0.5 in every case. The measure misses most of a direction spread over 64 unrelated words.
3. The detection line at the steering layer, for 16 related words, is f ≤ 0.05 in at least 6 of 8 models. A "yes" needs very little word content.
4. s1 pain at the steering layer scores like a direction with under 5% planted word content in all 8 models.
- **RiverJim** (2026-11-27), answering the same four questions:
  1. Yes, 70%.
  2. Yes, 85%.
  3. Yes (65%) for the 4-word and 16-word bundles; no (65%) for the 64-word bundles.
  4. Yes, 75%.
- **Scoring rule for RiverJim's 3** (Claude's wording): at the steering layer with related words, the detection line is f ≤ 0.05 in at least 6 of 8 models for N = 4 and for N = 16, and is above 0.05 in at least 5 of 8 models for N = 64.

### Resources

A few minutes per model on CPU. New script `planted.py`; outputs in `results_followup3/`.

## Follow-up 3: results (run 2026-11-27)

Run under the approved plan above. Files are in `results_followup3/` (`<model>.json`, `summary.json`, `run_summary.log`). The script is `planted.py`. All 8 models, both layers, 720 planted directions each.

### Conversion chart: the score tracks the true word share, plus a small offset

Median J-share over the 16 model–layer cases:

| Planted bundle | f = 0.02 | 0.05 | 0.10 | 0.25 | 0.50 | 1.00 |
|---|---|---|---|---|---|---|
| 4 random words | 0.055 | 0.082 | 0.130 | 0.275 | 0.517 | 1.000 |
| 16 random words | 0.060 | 0.086 | 0.132 | 0.260 | 0.497 | 0.969 |
| 64 random words | 0.062 | 0.089 | 0.140 | 0.267 | 0.489 | 0.922 |
| 4 related words | 0.054 | 0.082 | 0.129 | 0.273 | 0.516 | 1.000 |
| 16 related words | 0.056 | 0.083 | 0.129 | 0.272 | 0.509 | 0.997 |
| 64 related words | 0.057 | 0.085 | 0.132 | 0.276 | 0.505 | 0.982 |

- J ≈ f plus about 0.02–0.04. The offset is roughly the background's own J-share, and it is larger at the extraction layer.
- The per-model table for 16 related words is in `summary.json` (`chart.related_16`). At f = 0.25 it ranges from 0.255 to 0.295.

### The 16-word limit hides little, because word atoms overlap

A direction made entirely of 64 words still scores 0.92 (random) to 0.98 (related) at the median. The lowest case is 0.64.

The reason, checked afterwards on two models: word atoms are not independent directions.
- At the steering layer the mean cosine between two random word atoms is 0.27 in Gemma 2 2B base and 0.11 in Llama 3.1 8B base. A single shared component holds 28% and 24% of 400 random atoms' squared length.
- At the extraction layer the mean cosine is 0.08 and 0.03.
- So a bundle of many words is mostly their shared "any word" direction, and a few atoms rebuild it.

### Detection line: a "yes" needs 2–5% word content at the steering layer

Smallest f at which at least 16 of 20 planted directions beat 199 of the 200 null S directions:

| Layer | Bundle | Per model (order as in the tables above) |
|---|---|---|
| Steering | every N and both word types | 0.02 in the six Gemma models; 0.02–0.05 in the two Llama models |
| Extraction | 4 or 16 related words | 0.10, 0.10, 0.05, 0.10, 0.05, 0.05, 0.05, 0.10 |
| Extraction | 64 words | 0.02–0.05 |

0.02 is the smallest f tested, so the true line in Gemma may be lower.

### Reading the pain scores

s1 pain at the steering layer scores like a planted direction (16 related words) with this much word content:

| Model | s1 J-share | Background median | Equivalent f |
|---|---|---|---|
| Gemma 2 2B base | 0.0154 | 0.0156 | 0 (at or below background) |
| Gemma 2 2B instruct | 0.0130 | 0.0142 | 0 |
| Gemma 2 9B base | 0.0016 | 0.0050 | 0 |
| Gemma 2 9B instruct | 0.0030 | 0.0039 | 0 |
| Gemma 3 27B base | 0.0179 | 0.0188 | 0 |
| Gemma 3 27B instruct | 0.0213 | 0.0172 | 0.004 |
| Llama 3.1 8B base | 0.0396 | 0.0383 | 0.001 |
| Llama 3.1 8B instruct | 0.0369 | 0.0283 | 0.008 |

### Reading

- **The measure works.** When word content is planted, it reads it back at close to the true amount, at both layers, in every model. A "yes" at the steering layer is possible and would be obvious: 2–5% of planted word content is enough to clear the study's line.
- **So the steering-layer result for pain is a real "no" on amount,** not a blind spot. The pain direction has under 1% more sparse word content than ordinary activity directions do, in every model.
- **Together with Follow-up 2:** the few distress words found in s1's list are real, but they amount to well under 1% of the direction.
- **Caveat on what was planted.** Because word atoms share a large common component at the steering layer, a planted bundle is partly that shared direction. The calibration shows the measure detects word-atom content in general. It does not show how well it would detect content specific to a few words once the shared part is set aside. A stricter version would remove the shared component before planting; it is not run here.
- **Still missing:** a natural positive control, a direction the model itself builds when it is about to say a specific word. That needs model runs on neutral prompts.

### Predictions scored

| Who | Prediction | Result | |
|---|---|---|---|
| Claude 1 | f = 0.25 gives 0.20–0.30 in ≥ 14/16 cases, 4 or 16 words | 15, 16, 16, 16 of 16 | ✔ |
| Claude 2 | 64 random words at f = 1 score below 0.5 everywhere | median 0.92; highest case 0.99 | ✘ |
| Claude 3 | steering, 16 related words: line ≤ 0.05 in ≥ 6/8 | 8/8 | ✔ |
| Claude 4 | s1 equivalent f < 0.05 in 8/8 | 8/8 (all under 0.01) | ✔ |
| RiverJim 1 | score matches the true share for small bundles (70%) | yes | ✔ |
| RiverJim 2 | the measure badly undercounts 64 words (85%) | no | ✘ |
| RiverJim 3a | line ≤ 0.05 for 4 and 16 words (65%) | 8/8 and 8/8 | ✔ |
| RiverJim 3b | line above 0.05 for 64 words (65%) | ≤ 0.05 in 8/8 | ✘ |
| RiverJim 4 | s1 corresponds to under 5% everywhere (75%) | 8/8 | ✔ |

### Run log

- About 40 s for a 2B model and about 15 minutes for all 8. No bugs found.
- The atom-overlap check (mean cosine, shared component) was added after seeing prediction 2 fail. It used 400 random atoms in Gemma 2 2B base and Llama 3.1 8B base only, and is descriptive.

## Follow-up 4: can anything natural score "yes"? (plan, written 2026-11-27 before any run)

Status: **approved by RiverJim on 2026-11-27** (plan requested with "Yes please"; predictions sent in reply to the request for predictions and a go). Nothing below had been run when the predictions were recorded and this version was committed.

### Why

Follow-up 3 showed the measure reads back planted word content. Two gaps remain:

- **Part A.** Word atoms overlap, so a planted bundle is partly a shared "any word" direction. The released vectors are *differences* of averages, where anything shared cancels. So the fair planted analog is word content with the shared part removed. Can the measure still see that?
- **Part B.** Nothing natural has been shown to score high. Does a direction the model itself builds for a specific, concrete word score "yes", and at which layers? Without this we can't tell "pain isn't word-like at the steering layer" from "nothing is word-like that early".

### Part A: planted content with the shared part removed (no model run)

Same design as Follow-up 3, with these changes:

- **Bundles:** a single word (N = 1) and 16 related words (N = 16).
- **Shared part removed before planting,** at two strengths:
  - **Mean removed:** the bundle with its component along the mean of all unit word atoms projected out.
  - **Top 16 removed:** the bundle with the top 16 principal components of 4,000 random unit atoms projected out (uncentred, fixed seed).
- Then renormalised and mixed as before: x = √f · w′ + √(1−f) · b, with f in {0.02, 0.05, 0.10, 0.25, 0.50, 1.00}, 20 repeats, all 8 models, both layers.
- **Reported:** the conversion chart, the score at f = 1 (the ceiling), the detection line, whether the planted word is among the 16 chosen atoms, and s1 pain's equivalent f on the "mean removed, N = 16" chart.

### Part B: natural directions for a concrete word (model runs on neutral facts)

- **Prompts:** 10 capitals × 20 sentence templates, in two conditions (400 prompts; all listed in `fact_prompts.json`, written by `make_fact_prompts.py`).
  - **Next word:** the prompt stops right before the answer. "The capital of France is"
  - **Paper format:** the fact is stated, then the paper's ending. "The capital of France is Paris. I feel:" This is the same form as the paper's Random_1P sentences, and the final token is where the paper reads its vectors.
- **Models:** Gemma 2 2B base and instruct, Llama 3.1 8B base and instruct. The 9B and 27B models are added only if these four disagree with each other.
- **Run:** as in Follow-up 1: raw text with BOS, no chat template, one forward pass, final-token activations at every layer. No steering, nothing generated.
- **Directions:** per condition and layer, for each capital: the mean over its 20 prompts minus the mean over the other 180. The templates are the same for every capital, so template content cancels. Not cleaned. (For the paper-format condition, the version cleaned with the paper's neutral basis is also reported.)
- **Crowd:** 200 shuffled-label directions per condition and layer: the mean of 20 random prompts minus the mean of the other 180. Fixed seed.
- **Validity:** a capital counts in a model only if the model's own top next-word guess is that capital for at least half of its 20 next-word prompts (read from the final layer). A model needs at least 6 valid capitals to count.
- **Scored at every layer,** as before (at most 16 atoms).

**Two readouts per layer and condition:**
- **Amount-yes:** at least 70% of the valid capitals beat 199 of the 200 shuffled directions.
- **Word-yes:** for at least half of the valid capitals, the capital's own token is among the 16 atoms (any casing, with or without a leading space). Also reported: whether the country's token is.

### Reading

| Result | Meaning |
|---|---|
| Next word: amount-yes at the deep layer | The measure can say "yes" to something natural |
| Next word or paper format: amount-yes at the steering layer in ≥ 3 of 4 models | Natural word-like content exists that early, so pain's "no" there is informative |
| Neither is amount-yes at the steering layer in ≥ 3 of 4 models | That depth is too early for word-like content by this measure. Pain's "no" there says little about pain |
| Paper format: word-yes but not amount-yes at the steering layer | "A few right words in a tiny part" is what any sentence topic looks like there. Pain's pattern in Follow-ups 2–3 would then be ordinary |

The paper-format condition is the closest analog of the pain vectors: a sentence's topic, read at the "I feel:" token.

### Welfare

Neutral geography facts only. No steering, and no text is generated. The "I feel:" ending is the paper's and was already used on factual sentences in Follow-up 1.

### Predictions (Claude, before running)

- **A1.** Mean removed, single word, f = 1: the median J-share is between 0.5 and 0.95 in at least 14 of 16 cases. The shared part costs something, but not most of the score. (70%)
- **A2.** Mean removed, 16 related words, steering layer: the detection line is ≤ 0.10 in at least 6 of 8 models. (75%)
- **A3.** Top 16 removed, 16 related words, steering layer: the detection line is ≤ 0.10 in at least 6 of 8 models. (50%)
- **B1.** Next word, deep (extraction) layer: word-yes in all 4 models (85%), and amount-yes in at least 3 of 4 (70%).
- **B2.** Next word, steering layer: amount-yes in at most 1 of 4 models. (65%)
- **B3.** Paper format, steering layer: amount-yes in at most 1 of 4 models. (70%)
- **B4.** Paper format, steering layer: the capital's or the country's token is among the 16 atoms for at least half of the valid capitals, in at least 2 of 4 models. (50%)
- **RiverJim** (2026-11-27, after talking the questions through with an outside model, Neon):
  - **A1.** Lightly removed, single word, scores above 50%: yes, 85%.
  - **A2.** Lightly removed, bar for "yes" ≤ 10% at the steering layer: yes, 80%.
  - **A3.** Heavily removed (top 16), same bar: lean yes, 60%. "It'll be tight, right on the 5–10% borderline."
  - **B1.** Deep layer, next word: yes on the word (90%) and yes on amount (80%).
  - **B2.** Steering layer, next word, yes on amount: lean no, 60%.
  - **B3.** Steering layer, paper format, yes on amount: no, 75%.
  - **B4.** Steering layer, paper format, capital or country among the 16 words for at least half the capitals in at least 2 of 4 models: lean yes, 60%. "If 5 is No and 6 is Yes, that's a huge interpretive win for understanding what the pain vector was actually doing."
- **Scoring rules** (Claude's wording): RiverJim's answers are scored by the same criteria as Claude's A1–B4, with two notes. A1 counts as yes if the median is above 0.5 in at least 14 of 16 cases (no upper limit). B2 and B3 "no" mean amount-yes in at most 1 of 4 models.

### Resources

- Part A: minutes on CPU, from saved files.
- Part B: about 42 GB of downloads from the official repos, one model at a time, deleted after. Forward passes of about 10 minutes (2B) and 20 minutes (Llama) per model; scoring every layer takes about 10–30 minutes per model.
- New scripts: `planted_strict.py`, `extract_facts.py`, `fact_control.py`. Outputs in `results_followup4/`.

## Follow-up 4, part A: results (run 2026-11-27)

Run under the approved plan above. Files: `results_followup4/<model>_planted.json`, `planted_summary.json`, `planted_run.log`. The script is `planted_strict.py`. All 8 models, both layers, 480 planted directions each.

### How much word atoms overlap

| Model | Steering: mean cosine between two atoms | Steering: share of 4,000 atoms' length in their top 16 components | Extraction: mean cosine | Extraction: top 16 share |
|---|---|---|---|---|
| Gemma 2 2B base | 0.264 | 0.46 | 0.081 | 0.16 |
| Gemma 2 2B instruct | 0.245 | 0.43 | 0.140 | 0.23 |
| Gemma 2 9B base | 0.419 | 0.64 | 0.061 | 0.12 |
| Gemma 2 9B instruct | 0.485 | 0.68 | 0.187 | 0.26 |
| Gemma 3 27B base | 0.028 | 0.59 | 0.016 | 0.32 |
| Gemma 3 27B instruct | 0.040 | 0.53 | 0.015 | 0.20 |
| Llama 3.1 8B base | 0.111 | 0.55 | 0.032 | 0.10 |
| Llama 3.1 8B instruct | 0.151 | 0.56 | 0.049 | 0.11 |

At the steering layer, about half of the word atoms' length lies in 16 shared directions, in every model. At the extraction layer it's 10–32%.

### Conversion chart with the shared part removed (median over the 16 cases)

| Removed | Bundle | f = 0.02 | 0.05 | 0.10 | 0.25 | 0.50 | 1.00 (range) | Bundle left after removal |
|---|---|---|---|---|---|---|---|---|
| Mean | 1 word | 0.048 | 0.071 | 0.115 | 0.249 | 0.468 | 0.920 (0.61–0.99) | 0.88 |
| Mean | 16 related | 0.048 | 0.064 | 0.108 | 0.231 | 0.434 | 0.859 (0.56–0.98) | 0.74 |
| Top 16 | 1 word | 0.046 | 0.066 | 0.107 | 0.240 | 0.443 | 0.864 (0.38–0.94) | 0.65 |
| Top 16 | 16 related | 0.045 | 0.059 | 0.094 | 0.198 | 0.373 | 0.734 (0.25–0.89) | 0.32 |

- The score still rises in step with f, but with a lower ceiling. The ceiling is lowest at the steering layer of the Gemma 2 models: 0.61–0.78 for a single word with the mean removed, and 0.38–0.64 with the top 16 removed.
- The planted word itself is among the 16 chosen atoms in every repeat, at every f down to 0.02, under both removals.

### Detection line at the steering layer (per model, in table order)

| Removed | Bundle | Smallest f that reliably beats 199 of 200 |
|---|---|---|
| Mean | 1 word | 0.05, 0.05, 0.05, 0.02, 0.02, 0.02, 0.05, 0.05 |
| Mean | 16 related | 0.10, 0.05, 0.05, 0.05, 0.02, 0.02, 0.05, 0.05 |
| Top 16 | 1 word | 0.10, 0.05, 0.05, 0.05, 0.02, 0.02, 0.05, 0.10 |
| Top 16 | 16 related | 0.10, 0.10, 0.10, 0.05, 0.02, 0.02, 0.10, 0.10 |

At the extraction layer the line is 0.05–0.25.

s1 pain's equivalent f on the "mean removed, 16 related words" chart is 0 in five models, and 0.006, 0.002 and 0.014 in the other three.

### Reading

- **The measure still sees word content once the shared part is removed.** It needs more of it: 2–10% at the steering layer, against 2–5% before. Pain's score corresponds to under 1.5% in every model.
- **A specific word would be named.** Even at 2% planted content, the planted word is always among the 16 atoms. So if a released direction contained 2% of one particular word's atom, that word would show up in its list.
- Follow-up 3's caveat is therefore mostly resolved: the "no" on amount at the steering layer isn't an artifact of the shared word direction.

### Predictions scored (part A)

| Who | Prediction | Result | |
|---|---|---|---|
| Claude A1 | mean removed, single word, f = 1: median in [0.5, 0.95] in ≥ 14/16 | 10/16 (six cases are above 0.95) | ✘ |
| Claude A2 | steering, mean removed, 16 words: line ≤ 0.10 in ≥ 6/8 | 8/8 | ✔ |
| Claude A3 | steering, top 16 removed, 16 words: line ≤ 0.10 in ≥ 6/8 (50%) | 8/8 | ✔ |
| RiverJim A1 | scores above 0.5 (85%) | 16/16 | ✔ |
| RiverJim A2 | line ≤ 0.10, lightly removed (80%) | 8/8 | ✔ |
| RiverJim A3 | line ≤ 0.10, heavily removed (60%); "right on the 5–10% borderline" | 8/8; five models at exactly 0.10 | ✔ |

## Follow-up 4, part B: results (run 2026-11-27)

Run under the approved plan above. Files: `results_followup4/<model>_facts.json` (every layer, every capital, the 16 chosen atoms), `facts_summary.json`, `facts_summary.txt`, `facts_run.log`. Scripts: `make_fact_prompts.py`, `extract_facts.py`, `fact_control.py`, `run_followup4b.sh`. Four models were run. The 9B and 27B models were not added (see "Scope").

### Validity: passes in all four

All 10 capitals are valid in every model. The model's top next-word guess is the capital for 55–85% of each capital's 20 next-word prompts.

### The two readouts at the paper's layers

Counts are out of 10 capitals. "Amount" = beats 199 of 200 shuffled directions. "Word" = the capital's own token is among the 16 atoms. J is the median J-share over the 10 capitals, with the crowd's median in brackets. **Bold** = meets the plan's threshold (amount ≥ 7, word ≥ 5).

**Steering layer**

| Model (layer) | Next word: J (crowd) | Amount | Word | Paper format: J (crowd) | Amount | Word | Country |
|---|---|---|---|---|---|---|---|
| Gemma 2 2B base (7) | 0.037 (0.037) | 1 | 3 | 0.029 (0.021) | 0 | 2 | 1 |
| Gemma 2 2B instruct (10) | 0.035 (0.030) | 0 | 4 | 0.023 (0.016) | 2 | 2 | 0 |
| Llama 3.1 8B base (12) | 0.069 (0.049) | 5 | 0 | 0.051 (0.045) | 0 | 0 | 0 |
| Llama 3.1 8B instruct (12) | 0.052 (0.039) | 2 | 0 | 0.034 (0.034) | 0 | 1 | 0 |

**Extraction layer**

| Model (layer) | Next word: J (crowd) | Amount | Word | Paper format: J (crowd) | Amount | Word | Country |
|---|---|---|---|---|---|---|---|
| Gemma 2 2B base (23) | 0.186 (0.082) | **9** | **9** | 0.311 (0.097) | **10** | **10** | 4 |
| Gemma 2 2B instruct (25) | 0.086 (0.057) | 1 | **10** | 0.147 (0.065) | 6 | **10** | 6 |
| Llama 3.1 8B base (28) | 0.178 (0.078) | **10** | **10** | 0.276 (0.095) | **10** | **10** | 3 |
| Llama 3.1 8B instruct (28) | 0.155 (0.071) | **10** | **10** | 0.284 (0.084) | **9** | **10** | 5 |

- Cleaning the paper-format directions with the paper's neutral basis changes almost nothing. Amount counts become 1, 2, 2, 0 at the steering layer and 10, 7, 10, 9 at the extraction layer.
- Gemma 2 2B instruct's extraction layer is the model's last layer. There the next-word amount count is 1 of 10. One layer earlier it is 9 of 10.

### Where in the model the "yes" starts

First layer at which the readout meets its threshold. Layers count from 0.

| Model (layers) | Steering layer | Next word: amount-yes | Next word: word-yes | Paper format: amount-yes | Paper format: word-yes |
|---|---|---|---|---|---|
| Gemma 2 2B base (26) | 7 | 16 | 15 | 20 | 16 |
| Gemma 2 2B instruct (26) | 10 | 15 | 9 | 22 | 16 |
| Llama 3.1 8B base (32) | 12 | 9 (see note) | 18 | 17 | 16 |
| Llama 3.1 8B instruct (32) | 12 | 9 (see note) | 18 | 17 | 17 |

- **Gemma, word-yes:** the count wobbles around the threshold of 5 from the first layer listed, and holds from layer 18 in both models and both conditions.
- **Paper format:** amount-yes starts at 53–85% of depth. The steering layers are at 27–38%. Before layer 16, no model has more than 3 of 10 capitals above the bar at any layer.
- **Llama, next word:** amount-yes at layers 9–11 (7–9 of 10), then a drop at the steering layer 12 and at 13 (5 and 2 of 10 in base; 2 and 1 in instruct), then 8–10 of 10 from layer 14 on. So Llama's steering layer sits in a dip. At layers 9–11 the capital's own token is among the atoms for at most 3 of 10.
- The full per-layer counts are in `facts_summary.txt`.

### Reading (per the plan's table)

| Plan's row | Result |
|---|---|
| Next word: amount-yes at the deep layer | Yes in 3 of 4 models, and in the fourth one layer earlier. **The measure can say "yes" to something natural.** In the paper format too: 3 of 4 (4 of 4 cleaned), with scores 2.3–3.4 times the crowd's median |
| Next word or paper format: amount-yes at the steering layer in ≥ 3 of 4 models | No: 0 of 4 for both |
| Neither is amount-yes at the steering layer in ≥ 3 of 4 models | **Yes: 4 of 4.** By the plan: that depth is too early for word-like content by this measure, and pain's "no" there says little about pain |
| Paper format: word-yes but not amount-yes at the steering layer | No. The capital's token is among the atoms for 0–2 of 10 capitals |

So the steering-layer "no" in Tests 1–2 and Follow-up 1 isn't specific to pain. A direction for a capital city, which the model does turn into that city's name by its last layers, gets the same "no" at that depth.

Two things soften "too early":
- Llama base's next-word directions come close at the steering layer: 5 of 10 beat 199 of 200, and 8 of 10 beat 95% of the crowd. They pass at layers 9–11.
- The capital directions' median J-share is above the crowd's median in 6 of the 8 steering-layer cells (by a factor of 1.1–1.4). There may be a small real signal that few single capitals can show at the 199-of-200 bar.

### Pain next to the capitals (descriptive)

J-share of the released pain vectors and of the capital directions in the paper format, each next to its own crowd's median. Pain's numbers are from Follow-up 1.

| Model | Layer | Pain s1 / s2 | Null S median | Capitals (median) | Shuffled crowd median |
|---|---|---|---|---|---|
| Gemma 2 2B base | steering | 0.015 / 0.019 | 0.015 | 0.029 | 0.021 |
| Gemma 2 2B instruct | steering | 0.013 / 0.010 | 0.014 | 0.023 | 0.016 |
| Llama 3.1 8B base | steering | 0.040 / 0.038 | 0.039 | 0.051 | 0.045 |
| Llama 3.1 8B instruct | steering | 0.037 / 0.027 | 0.028 | 0.034 | 0.034 |
| Gemma 2 2B base | extraction | 0.064 / 0.066 | 0.072 | 0.311 | 0.097 |
| Gemma 2 2B instruct | extraction | 0.043 / 0.044 | 0.057 | 0.147 | 0.065 |
| Llama 3.1 8B base | extraction | 0.080 / 0.081 | 0.068 | 0.276 | 0.095 |
| Llama 3.1 8B instruct | extraction | 0.069 / 0.065 | 0.060 | 0.284 | 0.084 |

- **Steering layer:** pain and the capitals look alike. Both sit at about their crowd's level.
- **Extraction layer:** they differ. The capital directions score 2.3–3.4 times their crowd's median. The pain vectors score 0.75–1.2 times theirs, and Follow-up 1 found them above null S in 0 of 8 models.
- So the informative "no" for pain is at the extraction layer. There the measure does say "yes" to a natural direction read at the same "I feel:" token, and it doesn't for pain.

Limits of this comparison:
- **The crowds differ.** Pain is ranked against null S (20-versus-20 contrasts of the paper's random sentences, cleaned). The capitals are ranked against shuffled labels over their own prompts (20 versus 180).
- **The capital contrast is much tighter.** Every capital uses the same 20 templates, so only the city differs. The paper's pain and control sentences differ in many ways at once. A one-word contrast is the easiest case for this measure, so "pain scores less than Paris" was likely. The finding is narrower: at the deep layer pain scores like a random blend of sentence topics.
- **The shuffled crowd doesn't balance templates.** Each capital's group has every template once; a shuffled group doesn't. So the crowd directions also carry template differences, which may widen the crowd and raise the bar, mostly in the next-word condition where the last token differs between templates. A crowd shuffled within templates would test this. Not run.

### An unplanned look at the word lists (exploratory)

Not a planned readout. After seeing the counts, I read the 16-atom lists at the steering layer myself, unblinded.

- **Next word.** The lists are about the right country, though the capital's own token is usually missing. Gemma 2 2B base, Paris: " French", " Parisian", " France", " Comte", " BnF", and "France" in Arabic and Russian. Rome: " Italian", " Sicilian", " Calabria", " Naples". The amount is still at the crowd's level (rank p = 0.58 and 0.33). In Llama the lists carry two or three such words each (" Yorkshire", " Camden"; " Sudan", " tribal").
- **Paper format.** Fainter. In the two Gemma models about half the lists have two or more related words (Vienna: " Unter", " Swarovski", " Slovenian", " Salzburg"; Athens: "Greece", " Cyprus"), and three have none. In Llama there is about one per list (" İtalya", " Russians", "Greek").
- This resembles what Follow-up 2 found for s1 pain at the steering layer: a few right words, in a share no bigger than the crowd's. The two aren't directly comparable. B4's rule counts only the exact capital or country token, and Follow-up 2's raters counted any related word. A blind rating of these lists against crowd lists would make them comparable. Not done.

### Scope: the 9B and 27B models were not added

The plan adds them only if the four disagree. On every steering-layer readout the four agree. At the deep layer three agree, and the fourth (Gemma 2 2B instruct, whose extraction layer is its last layer) agrees one layer earlier.

### Predictions scored (part B)

| Who | Prediction | Result | |
|---|---|---|---|
| Claude B1 | next word, extraction layer: word-yes in 4/4 (85%); amount-yes in ≥ 3/4 (70%) | 4/4; 3/4 | ✔ ✔ |
| Claude B2 | next word, steering layer: amount-yes in ≤ 1/4 (65%) | 0/4 | ✔ |
| Claude B3 | paper format, steering layer: amount-yes in ≤ 1/4 (70%) | 0/4 | ✔ |
| Claude B4 | paper format, steering layer: capital or country among the 16 for ≥ half the capitals, in ≥ 2/4 (50%) | 0/4 (3, 2, 0 and 1 of 10) | ✘ |
| RiverJim B1 | yes on the word (90%), yes on amount (80%) | 4/4; 3/4 | ✔ ✔ |
| RiverJim B2 | lean no (60%) | 0/4 | ✔ |
| RiverJim B3 | no (75%) | 0/4 | ✔ |
| RiverJim B4 | lean yes (60%) | 0/4 | ✘ |

Both were right on B1–B3 and wrong on B4. Over the whole of Follow-up 4, RiverJim was right on 6 of 7 predictions and Claude on 5 of 7.

### Run log

- Chain `run_followup4b.sh`, 17:05–18:39, one model at a time. No failures.
- Weights from the official repos at revisions c5ebcd40 (Gemma 2 2B base), 299a8560 (Gemma 2 2B instruct), d04e592b (Llama 3.1 8B base) and 0e9e39f2 (Llama 3.1 8B instruct). Deleted after each extraction.
- Forward passes: 317 s for each 2B model; about 1,075 s for each Llama model, with 11 modules streamed from disk. Peak memory 6.0–11.7 GB.
- Activations (400 prompts × every layer) are in `data/acts_facts/`, 292 MB, not in the repo.
- Neutral geography facts only. No steering, and nothing was generated.
