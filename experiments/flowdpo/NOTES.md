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
