# Chameleon Flow-DPO — Rolling Lab Notes

> Isolated experimental track (`experiments/flowdpo/`). Upstream `src/chameleon/` stays untouched until Flow-DPO proves a clear Pareto win over v5 step 800 on `locked12`, `handpicked_v2`, and the `h03` face-realism metric.

## Target & Baseline
- **Goal:** Push Chameleon into the top-left of the style-vs-copying frontier (`OneIG ↑ >= 0.60`, `CSD ↑ >= 0.58`, `DINO leak ↓ <= 0.09`, strong prompt adherence, stylized/non-photorealistic anatomy, bolder Midjourney-like color/composition).
- **Baseline (`v5 step 800`, `Qwen/Qwen-Image-2.1` rev `d26bb61231c349cf6b7896fa83353113880e1ba3`, Base 768 px, 20 Euler steps, cfg=1):**
  - `locked12`: `OneIG 0.537`, `CSD 0.547`, `DINO leak 0.097`, `CLIP-T 0.240`.
  - Known v5 failure modes: (1) realistic/photorealistic face anatomy bleeding into stylized references (`h03` etc.), (2) occasional prompt/visual collapse (`h03/wolf`), (3) safe/muted color & lighting compared to target artworks.
- **Why Flow-DPO (and why not inference-only tricks):**
  - 2026-12-10 `sparrow` inference probes (`autoguidance w=1.0/0.3`, `delayed_ref`, `shuffled_ref`, `block_mask`) all lost style faster than they cut copying; none beat v5 baseline.
  - Critical judge lesson from probes: **OneIG misses visual collapse** (scored collapsed autoguidance renders above baseline). DPO scoring must combine **SigLIP-2** (prompt alignment + face stylization) with **OneIG + CSD + DINO**.
  - Early denoising steps lock in style → keep v5's `+0.15` logit-normal high-noise shift during Flow-DPO.

## Dedicated Public HF Repo
- Dataset repo (public): `tensorkelechi/chameleon-flowdpo-data`
- Upstream v5 dataset cache (read-only): `tensorkelechi/chameleon-krea2-cache` (`qwen_v5/dataset/images/...`, 945 pairs, 420 style units, 1,187 images).

---

## Log

### 2026-12-10 — Kickoff & Pipeline Design
- Created isolated experiment directory `experiments/flowdpo/` with [DESIGN.md](DESIGN.md) and this rolling note file.
- Decided on **Option 1 (Real-Target Winner vs. v5-Render Loser)** for the pilot:
  - Winners = curated `real_target` images already in `runs/qwen_v5/dataset/manifest.json` (zero new scraping needed).
  - Losers = undistilled bf16 `Qwen/Qwen-Image-2.1` + `v5 step 800` LoRA renders on the same `(ref, caption)` pairs.
  - Pilot size: **24 stratified pairs** (6 `mj`, 6 `wikiart`, 6 `comix`, 6 `oldbook`; enriched for `woman+close`, `figure`, and `cartoon` / non-photorealistic styles; strictly disjoint from `locked12` and `handpicked_v2`).
- Judge upgrade: adding **SigLIP-2 (`google/siglip2-so400m-patch14-384`)** alongside upstream `OneIG`, `CSD`, `DINO`, and `Faces` for DPO pair scoring & collapse/face-realism gating. Keeping CLIP ViT-L/14 in benchmark evals for v3–v5 parity.
- **Next:** Delegate scaffolding (`config.py`, `select.py`, `siglip.py`, `build_pairs.py`, `dpo_train.py`, `tests/test_flowdpo_math.py`) and 24-pair pilot dataset build + upload to `tensorkelechi/chameleon-flowdpo-data` to Claude Sonnet 5.5 executor. Inspect pilot contact sheet and score distributions before scaling to ~400 pairs and running Flow-DPO training.

### 2026-12-10 — M0 pilot built (24 pairs), owner claude-sonnet-5-5/claude-code/0e91847d
- **Code:** `config.py`, `select.py`, `siglip.py`, `build_pairs.py`, `dpo_train.py`, `modal_pilot.py`, `tests/test_flowdpo_math.py`. 10 CPU tests pass (`/home/tensor/Shared/cache/venv/cham-cpu/bin/python -m pytest experiments/flowdpo/tests -q`). Training not run.
- **Run:** Modal A100-80GB (`deeptensor-labs`). Whole app 14.5 min including image build and CPU prefetch; A100 build 266 s + upload 46 s (base load 19 s, render 4.9 s/image, peak 33.2 GiB, judging 61 s). Cost about $0.52 (A100 $0.31, CPU $0.09, memory $0.07, egress $0.05, face control ~$0.01). Modal metered spend this month is now $29.73, covered by credits ($0 billed).
- **Data:** public <https://huggingface.co/datasets/tensorkelechi/chameleon-flowdpo-data> (`pilot/`). Local `out/pilot/`. Pool = the 786 pairs v5 really trained on (`runs/qwen_v5/gates.json`), 6 per source, one per style unit. Max CSD of any selected image to the 26 held-out refs: 0.636 (< 0.70). SigLIP-2 true caption 0.158 vs shuffled -0.017.

| metric (mean of 24) | winner (real target) | loser (v5 s800) | W - L | winner better |
|---|---|---|---|---|
| siglip_t | 0.158 | 0.148 | +0.010 | 16/24 |
| oneig | 0.708 | 0.632 | +0.076 | 14/24 |
| csd | 0.695 | 0.636 | +0.060 | 17/24 |
| dino (lower = better) | 0.421 | 0.426 | -0.005 | 15/24 |
| clip_t | 0.259 | 0.233 | +0.026 | 18/24 |
| face_margin (+ = stylized; 5 paired faces) | 0.054 | 0.044 | +0.006 | 4/5 |

- **Failure tags:** collapse 2, style_weak 11, leak_high 3, face_realistic 0; 13/24 pairs have any tag.
- **Main finding: a third of the pairs do not express the preference we want.** In 8/24 the loser is at least as close to the reference style as the winner (`style_gap = mean(oneig, csd) W - L <= 0`): wikiart 3, mj 3, oldbook 2, comix 0. Only 11/24 have a gap > 0.08. By eye the wikiart targets often differ in medium from their reference (rows 08, 10: the v5 render follows the reference better than the "winner"). Training on these unfiltered would push v5 away from correct behaviour. `dpo_train.py` takes every row, so **filtering has to happen before M2**.
- **comix is the clearest signal** (winner better on csd and oneig in 6/6; v5 renders damaged layouts and gibberish text). Note this could teach "better comic text/layout" as much as style.
- **No photo-face bleed in this sample.** Control: 5 photoreal Qwen base renders score -0.057 to -0.034; every pilot face scores +0.025 to +0.079. So the metric separates them and the 0 is real. These sources (and these refs) do not provoke the `h03` failure; the full build needs refs that do, or the DPO set carries no face signal. YuNet finds only 17 faces across 48 images.
- **Collapse tag is unreliable** (SigLIP-2 cosine ratio < 0.6). It misses clear failures (row 07, a blurred abstract instead of a portrait; row 17) and fires on an acceptable owl (row 21). CLIP-T caught row 07 (0.15 vs 0.25). Needs a better gate (e.g. clip_t + siglip drop, or a VLM check) before it filters anything.
- **Judge noise:** OneIG gave 0.13 and 0.03 to two winners that visibly match their refs (rows 02, 10). Do not filter on OneIG alone.
- **mj winners are tiny tiles** (216x328, upscaled to the 320x480 training bucket and judged upscaled).
- **Choices that differ from a plain reading of the spec:** losers have 768² pixels at the winner's training-bucket aspect (not square), so M2 can share noise between both latents. `leak_high` is `loser dino - winner dino > 0.10`; the first run also flagged any loser dino > 0.35, which was wrong because 16/24 real targets exceed that (13 pairs were tagged then). Re-tagged on CPU with `build_pairs --retag`; raw scores unchanged.
- **Lessons / bugs:**
  - `chameleon.qport.model.snapshot` downloads the base at `main`; only the sparrow path pins `BASE_REV`. `build_pairs.pin_base` patches it here (log confirms `d26bb612`). Upstream `infer` / `train` / `evaluate` still follow `main`. Latent so far: `main` has been `d26bb612` since 2026-09-30 and the v5 training log and `runs/qwen_v5/config.json` record that revision, so the v5 baseline numbers remain comparable. A new base commit would silently change upstream runs.
  - Run from the repo root as `PYTHONPATH=src python -m experiments.flowdpo.<mod>`: the root `chameleon/` folder shadows the package, and `select.py` would shadow the stdlib if its folder were on `sys.path`.
  - Overriding `HF_HOME` also moves the token path; set `HF_TOKEN_PATH` for uploads.
  - The merged-bf16 reference policy differs from run-time-applied v5 by 0.25% relative l2 on the tiny test dit.
  - The repo `.gitignore` is an allowlist, so `experiments/` is currently ignored: M1's commit needs `!/experiments/` rules.
  - RunPod fallback was not written (Modal worked). Modal volumes `chameleon-flowdpo-hf` (weights, billed storage) and `chameleon-flowdpo-out` are kept for the full run.
- **Next (M1 proposal):** keep a pair only if `style_gap > 0.03` (11/24 today, same count at 0.08), add a mismatch check on ref vs target for wikiart, add face-provoking refs. At ~46% yield, 350-400 kept pairs means rendering nearly all 786 (about 1 h of A100-80GB, roughly $3-4), more than the Modal credit that seems left.

### 2026-12-10 — M1 RunPod: REST API unreachable
- `rest.runpod.io` returned NXDOMAIN from local, Cloudflare and Google resolvers, so `runpodctl pod create/list/delete` fail (`runpodctl get pod` and `user` still work). Broke: pod creation. Fix: `runpod_runner.py` calls the GraphQL API (`api.runpod.io/graphql`) directly.
- First M1 pod (community L40S, 3 min, about $0.03) failed at `pip`: the RunPod `ubuntu2404` image's system Python refuses installs (PEP 668). Fix: `runpod_m1.sh` installs into a `--system-site-packages` venv and checks every import before the build. The same package list and `build_pairs` import resolve on a local Python 3.12 venv.
- Second M1 pod (community L40S, about 9 min, about $0.14) was removed while its job was healthy: `cmd && setsid nohup ... &` over ssh backgrounds the whole chain, whose subshell keeps the ssh channel open, so the launcher waited on the job, the connection dropped and the error path removed the pod. Nothing had been uploaded yet. Fix: `setsid -f` with all streams redirected, ssh keepalives, and the log is saved before any error-path removal.

### 2026-12-10 — M1 built (330 curated pairs), owner claude-sonnet-5-5/claude-code/c2474dad (T3 sub-agent)
- **Run:** RunPod A40 48 GB (secure cloud, $0.59/h; no community A40 exists and community 48 GB was out of stock), 107 min, $1.05, built at `376077f4`. With the two failed L40S starts M1 cost $1.22. The user raised the original $0.85 cap during the run. Balance after: $10.82, no pods.
- **Data:** public `tensorkelechi/chameleon-flowdpo-data` `m1/` (470 losers). Local `out/m1/`. Train on `m1_curated.jsonl`.
- **Pool:** 786 eligible - 138 moodboard (pixels are private, the output repo is public) = 648 (mj, comix, oldbook, wikiart and k1; k1 was added because the four named sources hold only 316).

| source | eligible | clean winners | candidates | rendered v5 / fc | kept v5 / fc |
|---|---|---|---|---|---|
| mj | 84 | 66 | 66 | 66 / 4 | 38 / 3 |
| comix | 109 | 100 | 100 | 100 / 38 | 84 / 28 |
| oldbook | 47 | 42 | 42 | 42 / 2 | 31 / 0 |
| wikiart | 76 | 37 | 37 | 37 / 6 | 24 / 5 |
| k1 | 332 | 277 | 175 (cap 420) | 175 / 0 | 117 / 0 |
| total | 648 | 522 | 420 | 420 / 50 | 294 / 36 = **330** |

| kept (n=330) | siglip_t | oneig | csd | dino (lower = better) | clip_t | face_margin (n=93) | sharpness |
|---|---|---|---|---|---|---|---|
| winner | 0.162 | 0.840 | 0.752 | 0.376 | 0.258 | 0.042 | 4396 |
| loser | 0.154 | 0.594 | 0.643 | 0.387 | 0.237 | 0.031 | 4777 |

- **Keep reasons** (a pair can have several): style 271, collapse 115, leak 82, face 14. Rejected: loser_style_better 73, no_clear_signal 67.
- **Face contrast failed as designed.** Probe: at scale 0.0 one of two portraits copied the reference (dino 0.94) and the other missed the face gap; 0.25 missed it too (0.027 < 0.03) and was only the fallback. With a reference attached the base draws in the reference's style, often cleaner than v5. Only 7 of the 36 kept face_contrast pairs have the `face` reason. 38 of the 50 are comix panels: "portrait" in practice meant any detected drawn face. **For M2: leave `loser_kind=face_contrast` out by default, or ablate it.** A photo-face loser would need base renders without the reference (not run).
- **Weak spots of the kept set.** mj winners are upscaled 216x328 tiles (sharpness 298 vs 787 for their losers). Pairs kept only on collapse (21) or leak (22) look weakest on the sheet. Captions describe the winner, which biases the siglip_t / clip_t drop. A stricter set (reason includes style or face) is 278 pairs, 243 without face_contrast.
- Photo-face bleed (`h03`) still has no clear counterpart: face_margin means are positive (drawn) on both sides.
- **Next:** M2 on the 294 v5 pairs; accept if style on `locked12` / `handpicked_v2` rises without dino leak or prompt score getting worse.
- Checks after the run: all 828 images behind the 330 curated rows are on HF. New collapse rule on pilot rows: 07 (blurred portrait, missed before) and 17 now fire on `clip_drop`; 21 (the acceptable owl) still fires, on `siglip_drop`. So the tag is better but also catches caption drift.
- `dpo_train.py` reads all of `m1_curated.jsonl`, including the 36 face_contrast rows; leaving them out needs a filtered pair file (`--pairs`) or a loser-kind filter.
- 102 clean k1 winners were cut by the 420 cap. `--max-pairs 522` would render only those (about 30 min of A40).

### 2026-12-10 — M2 launch problems
- No Community A100 80GB (PCIe or SXM) could be provisioned and Secure PCIe had no stock; Secure SXM ($2.19/h) does not fit the $3 cap for the full run. The user chose an A40 48GB.
- First A40 pod (3.5 min, about $0.03): `scp -r` of the v5 base-render folder ended with `scp: Connection closed` and the runner removed the pod. M1 only copied single files. Fix: `mkdir` plus a plain multi-file `scp`, with three tries.

### 2026-12-10 — M2 final: metrics and visual verdict (claude-sonnet-5-5/claude-code/b82d1e68)
- Run: A40 48 GB, stopped at step 292 of 300 under the cost cap (284 min, about $2.79). Checkpoints 100 / 200 / 292; `m2_s100` was picked. Numbers from `out/m2/eval_summary.json`; judged against the v5 step 800 release (`v5_s800`).

`locked12` (n = 12 per arm; higher is better except dino):

| arm | OneIG | CSD | DINO leak (lower = better) | CLIP-T |
|---|---|---|---|---|
| v5_s800 | 0.5649 | 0.5710 | 0.1057 | 0.2459 |
| m2_s100 | **0.6762** | **0.5834** | 0.1066 | 0.2610 |
| m2_s200 | 0.6821 | 0.5286 | 0.1138 | 0.2648 |
| m2_s292 | 0.6861 | 0.5163 | 0.1113 | 0.2644 |

- `m2_s100` raises OneIG, CSD and CLIP-T with leakage unchanged. Later checkpoints keep OneIG and CLIP-T but lose CSD (about -0.05 to -0.07 against v5).
- Face margin on the handpicked faces (+ = reads as drawn): `m2_s100` -0.0221, `m2_s200` -0.0126, `m2_s292` -0.0124 (n = 17 each). The v5 row has n = 1, so there is no v5 comparison for faces. The other handpicked and h03 rows have no v5 numbers either.
- h03 dino leak rises with training: 0.355 (s100), 0.449 (s200), 0.435 (s292); n = 2.
- **Visual verdict (v5 vs m2_s100 / s200 side by side):**
  - Graphic and illustrated scenes (`s17` still life, `h11` river, `h13` car) are clearly sharper, more saturated and more faithful to the prompt: v5's smeared kettle and misshapen car become solid objects.
  - Quirky stylized portraits are worse. On `h03` (all three woman prompts) the broken, uneven line work and odd faces of v5 turn into smooth, symmetrical, conventionally pretty faces with clean outlines, further from the angular distortion of the reference. s200 is smoother still. `h05` shows the same pull on the face, with a crisper and more regular mosaic around it.
  - So flow-DPO on these pairs bought polish partly by erasing idiosyncratic anatomy, which is part of a style.
- **Next:** `experiments/tastedpo/` asks whether that over-polish comes from the preference loss: plain flow-matching SFT on curated winners against flow-DPO checkpoints from step 25 to 150.
