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
