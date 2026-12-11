# Chameleon Taste-DPO — Rolling Lab Notes

> Isolated experimental track (`experiments/tastedpo/`). Upstream `src/chameleon/` stays untouched.
> Goal: Train a standalone **Taste-DPO LoRA** on undistilled `bf16` `Qwen/Qwen-Image-2.1` (`d26bb61231c349cf6b7896fa83353113880e1ba3`) that shifts the model away from safe/desaturated AI-slop defaults toward decisive color, full tonal range, graphic 2D composition, and materiality — and composes cleanly with Chameleon Style-Ref LoRAs (`Base + Taste (α=0.5–0.7) + Style Ref`).

## Dedicated Public HF Repo
- Dataset & runs repo (public): `tensorkelechi/chameleon-taste-dpo`
- Compute target: Nebius profile `kelechi2` (`project-e00hp7trpr00p25q3f7e4d`), **preemptible H100 or H200 only** (whichever is cheaper at launch time).

## Curated Winner Set (`n = 403` usable high-res images)
- Source: `/home/tensor/Downloads/mj_curated` (`440` raw files -> `403` usable after excluding `<768px` thumbnails & 1 exact duplicate; manifest `/tmp/mj_curated_audit/taste_winners.json`).
- Subject balance: Portraits 57, Figures 72, Landscapes 58, Architecture 44, Animals 46, Still Life/Objects/Vehicles 54, Graphic/Poster/Abstract 72.
- Inverse-frequency sampling weights balance all 7 groups equally during training.

## Hopper Max-Efficiency Stack
1. Pre-encode ALL 403 neutral captions (`enc`) + ALL `(winner, loser)` latents (`vae`) once before training, then `del enc, vae; empty_cache()` (~20 GB VRAM freed).
2. Batch `[winner, loser]` together in 1 batched `ref` forward (`scale=0`, `inference_mode`) + 1 batched `pol` forward (`scale=1`) instead of 4 separate `bs=1` forwards.
3. Aspect-ratio bucketing (`micro_bs=2–4`), `TF32`, `cudnn.benchmark=True`, `fused=True` AdamW, `torch.compile(dit, dynamic=True)`.
4. Incremental HF checkpoint pushes every 100 steps so preemptible interruptions never lose progress.

---

## Log

### 2026-12-10 — Kickoff
- Created `experiments/tastedpo/` and this rolling lab notebook.
- Delegating: (1) upload 403 usable winners + manifest to public HF repo `tensorkelechi/chameleon-taste-dpo`, (2) scaffold `experiments/tastedpo/` (`config.py`, `caption.py`, `build_losers.py`, `train_taste_dpo.py`, `eval_taste.py`, `tests/test_tastedpo.py`) and verify CPU unit tests, (3) check live Nebius `kelechi2` preemptible H100 vs H200 pricing and prepare the exact launch command for user approval (Tier B gated write).

### 2026-12-10 — winners published, SFT vs DPO ablation built (owner claude-sonnet-5-5/claude-code/b82d1e68, T3 sub-agent)

**HF upload (done and verified).** Public dataset `tensorkelechi/chameleon-taste-dpo`: `winners/` (403), `winners_manifest.json`, `README.md`, one commit by `stage_winners --push`. Verified without a token: the listing holds all 403 + manifest, and `winners/taste_0001.png` downloads with the manifest hash.
- One source filename held a creator's email-like handle, also in that PNG's `Author` text. It is redacted in the manifest and the file's text metadata is dropped (pixels identical, new sha256; `taste_0300`). `stage_winners.py` does this itself.

**A/B design.** Same 403 winners, same neutral captions, zero-init rank 16 / alpha 16 on the same modules, eff batch 8, logit mean +0.15.

| | A: `train_taste_sft.py` | B: `train_taste_dpo.py` |
|---|---|---|
| loss | flow-matching mse on winners | flow-dpo on (winner, base loser) pairs + 0.05 sft anchor |
| steps, lr | 400, 1e-4 cosine to 1e-5 | 150, 1.5e-5 cosine to 2e-6 |
| saves | 100, 200, 300, 400 | 25, 50, 75, 100, 150 |
| hub | `runs/sft/` | `runs/dpo/` |

- The two arms differ in more than the loss: learning rate, step count and data (B drops pairs whose loser failed the siglip gate). Read the result as "these two recipes", not "this loss alone".
- DPO went from 300 steps to 150 with the cosine ending at 150, so steps 25-75 run at a higher lr than the same steps of a 300-step run.
- The shared loop, schedule, resume and preflight search live in `train_taste_dpo.py`. Each arm has its own out dir, hub folder and adapter name; a shared `ckpt/state.pt` would have made DPO "resume" from SFT.
- **Eval** (`eval_taste.py`): benchmark sheet = base + 4 SFT + 5 DPO checkpoints at alpha 1.0 on the 16 prompts. Style sheet = v5 alone, v5 + SFT, v5 + DPO at alpha 0.6, on the updated `handpicked_v2` set of 2026-12-08 (13 refs, two v5-showcase prompts each, plus a face close-up on h03, k354, k9f6; seed 1234).
  - h05 is not in the updated set. It is added as a labelled extra, `h05_old` (from the public cache), because the M2
    face critique rests on it. `old_styles=()` in `EvalConfig` drops it.
  - The updated refs come from the private `chameleon-private-eval` repo (needs `HF_TOKEN`), and the seven `k*` ones
    exist only there. So **the style renders and style sheet are pushed there (`taste_eval/`), not to the public
    dataset**; only the benchmark (neutral prompts) is public. The local copy is `out/taste_eval/`.
  - "Best" checkpoints default to SFT 200 and DPO 50. These are priors, not measurements: look at the benchmark sheet, then rerun `eval_taste --sft-best N --dpo-best M` (only the new columns render). No metric is computed here.

**Tests.** `pytest experiments/tastedpo/tests/` on cpu: 23 passed. Added: SFT loss parity and gradients, both checkpoint schedules with their pushes, own-state resume, merge / restore bit-exactness, the 13-ref set, and an end-to-end smoke of all five stages with a tiny fake dit. Nothing has run on a gpu yet, so memory, step time and `--compile` are untested.

**Launch (not run).** `bash experiments/tastedpo/nebius_run.sh` from the laptop. It creates the kelechi2 default network and a preemptible `gpu-h200-sxm 1gpu-16vcpu-200gb` VM (250 GiB), copies the local HF token over ssh, runs `pod.sh`, deletes the token and stops the VM.
- kelechi2 had no network, subnet, VM or MysteryBox secret on 2026-12-10, so the serverless-job scripts used in the other project do not carry over.
- Spot estimate from the billing calculator: $2.45 per hour (compute only). Run time is a guess of 2-3 h.
- Tested with stubbed `nebius` / `ssh` only (create, failed run, preemption); flag names checked against CLI 0.12.315. The first real create is the first real test.
- The laptop must stay awake; if the script is interrupted the VM keeps running and billing (it prints the stop command).

### 2026-12-10 — SFT vs DPO run and eval (owner claude-sonnet-5-5/claude-code/31a88565, T3 sub-agent)

**Run.** Two preemptible serverless jobs on `kelechi2`, `gpu-h100-sxm 1gpu-16vcpu-200gb` ($2.37/h spot against $2.45
for the H200 at launch), `nebius_job.sh`. Both ended `COMPLETED`, no preemption; 0 instances and 0 disks afterwards.

| job | commit | what | create → finish (UTC) |
|---|---|---|---|
| `aijob-e00qgsr3va1n5byv2y` | `4f78564` | all five stages | 20:42 → 22:01 (78 min) |
| `aijob-e00f9jp23kd452xh3r` | `2ae96fa` | `EVAL_ONLY=1`, v5 + SFT 100 column | about 22:08 → 22:22 (14 min) |

About $3.6 of compute at the spot rate (an estimate, not a bill). Stage times of job 1: setup 4 min, captions 6 min,
SFT 20 min (400 steps, micro_bs 2, checkpointing off, 46.7 GiB, 2.4 s/step), losers 18 min (399 of 403 pairs kept),
DPO 18 min (100 steps, checkpointing on after an OOM in preflight, 19.4 GiB, 8.1 s/step), eval 13 min.

**Training.**

| | SFT 1–100 | SFT 301–400 | DPO 1–25 | DPO 76–100 |
|---|---|---|---|---|
| mean loss | 0.2438 | 0.2332 | 0.705 | 0.630 |
| dpo_acc | | | 0.46 | 1.00 |
| gap_w / gap_l | | | -0.00002 / 0.00000 | -0.00134 / +0.00028 |

Size of the weight change, `||BA||_F` over the 226 modules: SFT 100 4.05, SFT 200 5.62, SFT 400 6.26, DPO 25 0.18,
DPO 100 0.64.

**Benchmark** (16 prompts, alpha 1.0, one seed; means over the column).

| column | color | contrast | sharpness | siglip prompt |
|---|---|---|---|---|
| base | 30.6 | 52.7 | 948 | 0.169 |
| sft 100 | 39.2 | 48.2 | 586 | 0.153 |
| sft 200 | 46.3 | 45.5 | 1476 | 0.116 |
| sft 300 | 52.2 | 47.0 | 1198 | 0.124 |
| sft 400 | 53.8 | 47.6 | 1275 | 0.111 |
| dpo 25 | 30.8 | 52.8 | 950 | 0.169 |
| dpo 50 | 31.0 | 52.8 | 952 | 0.170 |
| dpo 75 | 31.3 | 52.8 | 956 | 0.169 |
| dpo 100 | 31.6 | 52.8 | 959 | 0.169 |

**Style composition** (13 refs + h05_old, 32 renders, taste at alpha 0.6 under v5; private sheet).

| column | color | siglip prompt | siglip ref |
|---|---|---|---|
| v5 alone | 71.2 | 0.152 | 0.695 |
| v5 + sft 100 | 74.5 | 0.138 | 0.698 |
| v5 + sft 200 | 75.4 | 0.131 | 0.698 |
| v5 + dpo 50 | 71.3 | 0.152 | 0.694 |

**Read (by eye, no blind rating).**
- DPO did nothing visible at any step, alone or under v5. It moved the weights 6x less than SFT 100 and 10x less than
  SFT 400: lr 1.5e-5 for 100 steps against 1e-4 for 400 (sum of lr about 25x smaller). This says nothing about flow-dpo
  as a loss; this setting was too small to test it.
- SFT 100 shifts toward muted painterly renders and mostly keeps the content, but already turns the library staircase
  into another scene and restyles the two graphic prompts.
- SFT 200–400 is a strong painterly / collage style that breaks content: the heron nearly vanishes, the pears become a
  collage with garbled lettering, a portrait becomes a magazine cover, the NIGHT lettering is lost.
- Under v5 both SFT checkpoints damage content (the k37b horse, the k354 face, h03 lettering at 200) and do not move
  the ref similarity. Neither arm fixes the h05 face. **Do not stack either one on v5 as it stands.**
- The siglip prompt score also penalises style (winners 0.150, base losers 0.186), so its drop overstates content loss.

**Not done / next.** Cheap probes, eval only: DPO 100 at alpha 4–6 (its delta is about 1/6 of SFT 100) to see what it
learned before retraining; SFT 100 at alpha 0.25–0.4 under v5. A fair DPO retrain needs more lr x steps.

**Outputs.** `out/eval/` (ignored by git): `taste_pairs_grid.jpg`, `sft_grid.jpg`, `dpo_grid.jpg`,
`style_compose_grid.jpg` (+ `_sft200`), `eval_summary.json`, `sft_history.json`, `dpo_history.json`. Hub:
`tensorkelechi/chameleon-taste-dpo` (`runs/`, `losers/`, `eval/`), private `tensorkelechi/chameleon-private-eval`
(`taste_eval/`). Left in `kelechi2`: MysteryBox secret `tastedpo-hf` (holds the HF token) and the default network.

### 2026-12-11 — strength probe staged, not run (blocked on Nebius sign-in)

- `probe_taste.py` (commit `b9fbfbd`): DPO 100 at alpha 1/3/5/7 on the 16 prompts, and v5 + SFT 100 at 0.25/0.4,
  v5 + DPO 100 at 3/5 on 8 rows (`h03_f h05_old_f h01_a h13_a k087_a k354_f k37b_a kdba_a`). Reuses the cached base,
  DPO 100 @ 1.0 and v5-alone renders. `tests/test_probe.py` runs the whole probe on a tiny fake
  dit (cpu, 2 passed; fake judges and hub); nothing ran on a gpu.
- **Why it does not merge:** `eval_taste` adds `alpha * BA` into the bf16 weights, where a small enough delta rounds
  away. This could have shrunk the earlier "v5 + taste at 0.6" columns, DPO most of all. Not measured yet. The probe
  stacks the factors unmerged and records `merge_retention` (what a merge would have kept) in `probe_summary.json`.
- **Blocker:** the `kelechi2` federation login expired; no job was created. After signing in, pick the cheaper of H100
  and H200 spot, then:
  `PROBE=1 TIMEOUT=30m MAX=25m SECRET=mbsec-e00pbr8yx7dhy5mzan PLATFORM=gpu-h100-sxm bash experiments/tastedpo/nebius_job.sh`
  (H200: `PLATFORM=gpu-h200-sxm`). Then check 0 running jobs, instances and disks.

### 2026-12-11 — strength probe + rank 4 / 8 SFT retrain (owner claude-sonnet-5-5/claude-code/c3575829, T3 sub-agent)

**Run.** One preemptible serverless job on `kelechi2`, `aijob-e00jkrbec82g6hgdft`, commit `e92d430`,
`gpu-h100-sxm 1gpu-16vcpu-200gb` (spot $2.285/h against $2.50 for the H200), `RANK48=1`. `COMPLETED`, no preemption;
0 running jobs, 0 instances, 0 disks afterwards. Created 05:30:36, running 05:33:56 → 06:37:52 UTC: probe 14 min
(with the base download), r4 + r8 training 36 min, eval 13 min. About $2.45 at the spot rate (estimate, not a bill).

**Part 1, probe** (unmerged; `eval/probe/`, private `taste_eval/probe/`).
- A bf16 merge keeps: SFT 100 at 0.6, 84% of the delta norm (15% of weights changed); DPO 50 at 0.6, 33% (1.8%);
  DPO 100 at 1.0, 54% (4.4%). So the earlier merged "v5 + taste at 0.6" columns were weakened, DPO most. The DPO
  benchmark columns were attached unmerged, so "invisible at alpha 1" still holds.
- DPO 100 at alpha 3-7 does have a direction: more saturation (color 30.6 → 35.6 / 41.4 / 46.6 at 3 / 5 / 7), redder
  accents, more fine detail and clutter. Contrast and siglip prompt score stay flat. Content holds to 5; at 7 faces
  harden and objects deform.
- Under v5: color 84 → 94 (DPO @ 3) and 102 (@ 5); at 5 it puts colour into the monochrome ink ref and oneig falls
  0.74 → 0.61. SFT 100 at 0.25 / 0.4 is mild, but the k37b horse already loses its head at 0.25.

**Part 2, rank 4 and 8** (`rank_taste.py`; `runs/sft_r4/`, `runs/sft_r8/`, `eval/rank48/`). Same data, seed, draws and
steps as r16, lr 5e-5 → 5e-6 instead of 1e-4 → 1e-5. **Rank and lr both changed, so no difference below can be put on
rank alone.**

| | `\|\|BA\|\|_F` at 100 / 200 / 300 / 400 | siglip prompt at 100 / 200 / 300 / 400 | loss 301-400 |
|---|---|---|---|
| base | | 0.169 | |
| r4 | 2.02 / 2.71 / 2.90 / 2.97 | 0.169 / 0.161 / 0.161 / 0.156 | 0.2353 |
| r8 | 2.29 / 3.09 / 3.31 / 3.40 | 0.166 / 0.156 / 0.154 / 0.155 | 0.2347 |
| r16 | 4.05 / 5.62 / - / - | 0.153 / 0.116 / 0.124 / 0.111 | 0.2332 |

Nearest training image (siglip image cosine, mean over the 16 renders): base 0.710, r4 200 0.725, r8 200 0.724,
r16 100 0.738, r16 200 0.771.

**Read (by eye, one seed, no blind rating).**
- The r16 breakages are gone at every r4 / r8 step: no magazine cover on `portrait_2`, no castle city on `scene_2`, no
  watercolour fox or pear collage. Every r4 / r8 checkpoint is also a smaller weight change than r16 100, which does
  not show those either.
- Not gone: `architecture_1` turns the library staircase into the same ruined hall with light shafts (and a small
  logo-like mark top left) at r4 200, r8 200 and r16 100 / 200. It is not a copy of its nearest winner (`taste_0200`,
  a cathedral with light shafts, cosine 0.74-0.81), more a shared pull of the data. `still_life_2` also drifts to the
  same deformed white bicycle in all of them, and the heron shrinks.
- r4 and r8 look nearly the same. From 200 on, the NIGHT lettering is garbled. r4 100 keeps content (prompt score equal
  to base) but changes little; r4 200 is a visible warm painterly shift that still keeps most scenes, and keeps the
  crayon drawing that r16 100 turns into a collage.
- Under v5 (r4 / r8 200 at 0.4 / 0.6): no gain by eye. The k37b horse loses its head in all four, the k354 face turns
  into a mask, h13 gets busier. Means over 8 rows: siglip ref 0.727 → 0.738-0.748, csd 0.697 → 0.669-0.692, oneig
  0.740 → 0.695-0.727, prompt 0.155 → 0.127-0.135. **Do not stack any of these adapters on v5.**

**Outputs.** `out/eval/` (ignored by git): `dpo_strength_probe.jpg`, `v5_light_compose_probe.jpg`, `probe_summary.json`,
`sft_r4_grid.jpg`, `sft_r8_grid.jpg`, `rank_compare_grid.jpg`, `v5_rank_compose_grid.jpg`, `rank48_summary.json`.

### 2026-12-11 — Taste-DPO v2 (rank 8, higher lr), run with the v6-PDR sprint

`dpo_v2.py`: the same 399 kept (winner, base loser) pairs, loss and draws as the v1 DPO run; rank 8 / alpha 8,
lr 6e-5 → 8e-6 (v1: 1.5e-5 → 2e-6), warmup 15, 100 steps. Job `aijob-e00mgmn2b5gdk8hqh0` (shared with v6-PDR train),
preemptible H100. Checkpointing on (78.2 GiB without it), 7.5–8.4 s/step, about 14 min of training.

| column | `||BA||_F` | color | contrast | sharpness | siglip prompt |
|---|---|---|---|---|---|
| base | | 30.6 | 52.7 | 948 | 0.1690 |
| dpo v2 50 | 1.46 | 34.6 | 52.3 | 1000 | 0.1713 |
| dpo v2 75 | 1.88 | 36.1 | 51.7 | 1080 | 0.1703 |
| dpo v2 100 | 2.01 | 36.5 | 51.2 | 1111 | 0.1716 |
| (v1 dpo 100) | 0.64 | 31.6 | 52.8 | 959 | 0.169 |

Training: `gap_w` / `gap_l` at step 50 are -0.0048 / +0.0036 (v1 at 76–100: -0.0013 / +0.0003). From step 60 on, most
of the margin comes from `gap_l` (the loser getting worse, +0.036 at 100), and `gap_w` is no longer steadily negative.

**Read (by eye, one seed, no blind rating).** Visible at strength 1.0, unlike v1, and content holds on all 16 prompts:
warmer accents (red trim on the cyclist, coloured NIGHT lettering), a little more surface detail. From step 75 on,
flat skies get blotchy mottling (clear in 200 px crops of `portrait_1` and `figure_2`); step 50 is nearly clean. The
effect is small next to SFT. **Composed step: 50**, chosen by eye for the mottling, before any composition number.

**Later the same day.** Step 100 (not 50) was composed with v5 and m2 under a style reference and lowered the style
judges at cfg 1; table and notes in `experiments/v6_pdr/NOTES.md`.

**Later still: step 50 under v6-PDR** (`experiments/v6_pdr/NOTES.md`, compose entry): composed unmerged at 0.5 and 1.0
it did not raise style similarity on locked12 (OneIG down, CSD flat); on the 56 handpicked renders CSD rose a little.

