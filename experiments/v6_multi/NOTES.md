# Chameleon v6-multi (multi-reference style LoRA): lab notes

Isolated experiment (`experiments/v6_multi/`); `src/chameleon/` is imported read-only.

## What v6-multi is

The v5 recipe (rank 32, 800 steps, same lr, shift, dropout `no_ref` 0.15 / `empty_caption` 0.10, bf16, TF32, fused
AdamW) on the 786 v5 release pairs plus 32 pairs from 21 curated `640_N` images in 9 style groups, with 1 to 4
references per sample from the target's own style unit.

- **Sampler.** A sample keeps the v5 schedule's pair and mode. With fewer than two eligible references: k = 1, the
  pair's reference. Otherwise k = 1 with p = 0.40, else uniform in 2..min(4, n); the pair's reference is always among
  them and the order is shuffled. The target is never a reference.
- **Eligible references.** Same style unit, and either a release pair with the target or passing v5's own two pair
  gates (DINO <= 0.60, CSD >= 0.45 human / 0.40 generated), computed at job start. In the 640_N groups: every other
  image of the group (hand curated).
- **Constant token budget.** Reference side 512 / 352 / 288 / 256 px for k = 1 / 2 / 3 / 4 (area 512^2 / k, snapped to
  32 px: one Qwen3-VL slot). 256^2 is also the processor's minimum, so no k is silently upscaled.
- **Rope: upstream `layout`, unchanged.** Every image block already gets its own constant frame index and a full
  zero-centred (y, x) grid. The literal "target at frame 0, refs at 1..k" is **not** how Qwen-Image 2.1 counts: the
  frame is a running position shared with the text, and the target comes last, so it has the largest frame. Renumbering
  would give the base a layout it never saw. `tests/test_v6_multi.py` checks distinct frames and intact 2D grids.
- **Encoder.** v5 feeds its reference to Qwen3-VL as well as to the VAE, so all k resized references go to both,
  through `qm.encode`, the call inference makes. The trigger is v5's, byte-identical at every k (it says "image 1").
- **Against v5, more than multi-reference differs:** 32 extra pairs, and v5 was released from an older trainer. There
  is no k = 1 control with the extra data from today's code.

## Run

Job `aijob-e00pprprv4wkzffqdp` (`kelechi2-sa`), preemptible `gpu-h100-sxm 1gpu-16vcpu-200gb`, spot $2.37/h at launch
(H200: $2.50), commit `6e4264a`. `COMPLETED`, no stage failed: 11:56:11 to 13:09:42 UTC, 73.5 min, about $2.90 (spot
estimate, not a bill).

| | |
|---|---|
| pairs / style units | 818 / 416 (comix 109, k1 332, mj 84, moodboard 138, n640 32, oldbook 47, wikiart 76) |
| pairs by eligible references 1 / 2 / 3 / 4+ | 373 / 118 / 218 / 109 |
| realised k over 6400 samples: 0 / 1 / 2 / 3 / 4 | 965 / 3773 / 1028 / 538 / 96 |
| k >= 2 among samples with a reference | 31% (units with two images can only give k = 1) |
| training | 3.15 s/step, peak 54.2 GiB, loss 0.236 at step 800 |
| render time at k = 1 / 2 / 3 (median) | 2.22 / 2.23 / 2.24 s |

Speed and memory are those of the v5 recipe (v6-PDR on the same recipe: about 3.1 s/step, 54 GiB). Peak memory during
multi-reference inference was not recorded.

Adapters: `tensorkelechi/chameleon-v6-multi`, `v6_multi_r32_step{600,800}.safetensors`.

## Results: one reference (locked12, base 768 px, 20 steps, cfg 1, one seed, all rendered in this job)

| arm | OneIG | CSD | DINO leak | CLIP-T | HPSv3 |
|---|---|---|---|---|---|
| v5 s800 | 0.5322 | 0.5457 | 0.0926 | 0.2406 | 4.86 |
| m2 s100 (Flow-DPO) | **0.6798** | 0.5721 | 0.1067 | **0.2554** | **6.81** |
| v6-multi s600 | 0.5591 | 0.5808 | 0.0950 | 0.2496 | 4.98 |
| v6-multi s800 | 0.5403 | **0.5852** | **0.0918** | 0.2523 | 4.72 |

Paired against v5 over the 12 cases (mean difference, standard error, cases where the arm is higher):

| arm | OneIG | CSD | DINO leak | HPSv3 |
|---|---|---|---|---|
| m2 s100 | +0.148 ± 0.062, 10 | +0.026 ± 0.026, 8 | +0.014 ± 0.009, 7 | +1.95 ± 0.38, 12 |
| v6-multi s600 | +0.027 ± 0.042, 6 | +0.035 ± 0.011, 9 | +0.002 ± 0.006, 8 | +0.13 ± 0.34, 8 |
| v6-multi s800 | +0.008 ± 0.047, 5 | **+0.040 ± 0.009, 11** | -0.001 ± 0.006, 7 | -0.14 ± 0.29, 7 |

- v6-multi s800 gains CSD over v5 at the same leak. OneIG, CLIP-T and HPSv3 are unchanged within noise.
- m2 stays far ahead on OneIG and HPSv3.
- Anchors agree with earlier runs. v5 here: 0.532 / 0.546 / 0.093 / 0.241 (OneIG / CSD / leak / CLIP-T); published
  0.537 / 0.547 / 0.097 / 0.241; v6-PDR job 0.522 / 0.548 / 0.091 / 0.241. m2 here 0.680 OneIG, 0.572 CSD, 0.107
  leak; its own A40 run 0.676, 0.583, 0.107.

## Results: two and three references (12 held-out styles, same prompts and seeds)

Each locked12 style has four eval images; the references are the locked one plus one or two others, never the image
whose caption is the prompt. "set" = mean over all three images at every k, so the columns are comparable. "leak max" =
highest DINO similarity to any reference given (a maximum over more images rises by construction: do not compare it
across k). OneIG / CSD = against the locked reference alone.

| arm | k | set OneIG | set CSD | OneIG | CSD | set leak | leak max | CLIP-T | HPSv3 |
|---|---|---|---|---|---|---|---|---|---|
| v5 s800 | 1 | 0.5080 | 0.5029 | 0.5322 | 0.5457 | 0.0796 | 0.0926 | 0.2406 | 4.86 |
| v5 s800 | 2 | 0.4922 | 0.5301 | 0.4828 | 0.5462 | 0.0766 | 0.1094 | 0.2306 | 3.65 |
| v5 s800 | 3 | 0.4652 | 0.5721 | 0.4058 | 0.5754 | 0.0848 | 0.1341 | 0.2303 | 3.73 |
| m2 s100 | 1 | 0.6349 | 0.5221 | 0.6798 | 0.5721 | 0.0831 | 0.1067 | 0.2554 | 6.81 |
| m2 s100 | 2 | 0.6154 | 0.5285 | 0.6138 | 0.5373 | 0.0836 | 0.1125 | 0.2531 | 6.42 |
| m2 s100 | 3 | 0.6341 | 0.5636 | 0.6090 | 0.5749 | 0.0860 | 0.1387 | 0.2472 | 5.81 |
| v6-multi s600 | 1 | 0.5004 | 0.5255 | 0.5591 | 0.5808 | 0.0775 | 0.0950 | 0.2496 | 4.98 |
| v6-multi s600 | 2 | 0.4752 | 0.5385 | 0.4853 | 0.5523 | 0.0756 | 0.1035 | 0.2371 | 4.83 |
| v6-multi s600 | 3 | 0.4936 | 0.5803 | 0.4717 | 0.5770 | 0.0796 | 0.1228 | 0.2523 | 4.68 |
| v6-multi s800 | 1 | 0.5049 | 0.5234 | 0.5403 | 0.5852 | 0.0743 | 0.0918 | 0.2523 | 4.72 |
| v6-multi s800 | 2 | 0.4901 | 0.5461 | 0.4915 | 0.5523 | 0.0789 | 0.1030 | 0.2336 | 4.69 |
| v6-multi s800 | 3 | 0.4893 | 0.5767 | 0.4885 | 0.5704 | 0.0858 | 0.1283 | 0.2394 | 4.68 |

- **No clear moodboard gain.** Set OneIG does not rise with k for any arm. Set CSD rises for every arm, v5 included,
  and part of that is expected: at k = 3 the model was given all three images it is scored against.
- **v6-multi degrades less than v5 on HPSv3** when references are added (v5 4.86 to 3.65 / 3.73; v6-multi s800 4.72 to
  4.69 / 4.68). Against v5 at the same k: +1.04 ± 0.77 (k = 2, 8/12) and +0.95 ± 0.61 (k = 3, 7/12). Suggestive, not
  established. By eye, v5 shows more patchy clutter at k = 2/3 on `s74` and `s89`; v6-multi has some of it too.
- **Count and size change together.** v5 was trained on 512 px references only, so at k = 2 / 3 it gets more of them
  and also smaller ones (352 / 288 px). Its HPSv3 drop, and v6-multi holding up, mix the two; this is not evidence of
  multi-reference robustness by itself. A v5 arm at k = 2 / 3 with 512 px references would separate them.
- By eye (`multiref_sheet.jpg`) k = 2/3 outputs mostly look like the k = 1 output. On `s25` (monochrome ink) both
  adapters colour the fox orange once references are added.

## HPSv3 rescore: Taste-DPO v2 against base

Stored renders of 16 benchmark prompts (not 12: all 16 PNGs were there), no re-render.

| column | HPSv3 | vs base (mean ± se) | wins of 16 |
|---|---|---|---|
| base | 9.87 | | |
| Taste-DPO v2 step 50 (the composed step) | 9.96 | +0.09 ± 0.14 | 11 |
| step 75 | 9.77 | -0.10 ± 0.18 | 5 |
| step 100 | 9.99 | +0.12 ± 0.22 | 7 |

HPSv3 sees no gain from Taste-DPO v2 that stands out from noise.

## h03 (private references)

Two prompts (medium, close-up), v5 s800 against v6-multi s800: the sheets look alike in style; CSD 0.691 / 0.701 (v5)
against 0.694 / 0.710; OneIG 0.283 / 0.300 against 0.281 / 0.618 (one close-up render, not something to lean on).
Sheet and scores only in `tensorkelechi/chameleon-private-eval`, `v6_multi/eval/`.

## Reading HPSv3 here

- It sees the image and the content prompt, never the reference: it cannot judge style fidelity, and it can reward
  drifting from the reference (m2's orange fox against a monochrome ink reference).
- Stylised outputs score far lower (about 4 to 7) than the plain benchmark renders (about 10); compare only within one
  prompt set.
- Loaded with the released `hpsv3==1.0.0` wheel on `transformers==4.45.2` in its own venv (the wheel also needs
  `rich`, which it does not declare). The checkpoint's 736 keys match the model exactly. The second output is negative
  here; only the first (mu) is used.

## Files

`config.py`, `dataset.py` (extras, eligibility, sampler, sizes), `train_v6_multi.py` (upstream `v5.train.run` with
hooks), `eval_v6_multi.py`, `hpsv3_score.py`, `chart.py`, `job.sh` / `pod.sh` / `nebius_job.sh`, `tests/`.

Tests (CPU, 22): `PYTHONPATH=src:.:tests pytest experiments/v6_multi/tests`.

Local outputs (not in git): `out/v6_multi/eval/` (renders, sheets, summaries), `out/tradeoff_v1_to_v6multi.png`,
`out/multiref_tradeoff.png`. Public: `tensorkelechi/chameleon-v6-multi`, `eval/` and `extra_640n/`.

## Not done / next

- A k = 1 control trained on the same 818 pairs, to separate the CSD gain of multi-reference from that of the extra
  pairs.
- More than one seed, and a blind rating; 12 cases give wide error bars.
- Most units have two images, so k >= 2 reached only 31% of referenced samples. A set built with three or more images
  per style would test multi-reference properly.
