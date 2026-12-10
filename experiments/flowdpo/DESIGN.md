# Flow-DPO Pipeline Design (`experiments/flowdpo/`)

Everything in this folder is **strictly isolated** from `src/chameleon/`. It imports upstream `chameleon.v5` utilities (`model`, `infer`, `judges`, `faces`, `common`) without modifying them. Only code and markdown notes are tracked in git at milestones (never images, weights, or caches).

## 1. Core Idea (Why Flow-DPO Works Here)
Supervised flow matching (`v5`) only shows the model *good* targets (`real_target`). It never explicitly penalizes:
- **Photorealistic face bleed** when the reference is painted/illustrated.
- **Visual/prompt collapse** (washed-out or missing subject).
- **Content copying** (high DINO similarity to the reference).
- **Timid style transfer** (falling back to Qwen-Image's generic stock finish).

Flow-DPO compares a **Winner** ($x_0^w$) and a **Loser** ($x_0^l$) conditioned on the exact same `(ref, caption)`, at the **same noise $\epsilon$ and same timestep $t$**:

$$\Delta = \big(\mathcal{L}_\theta(x_t^w) - \mathcal{L}_{\text{ref}}(x_t^w)\big) - \big(\mathcal{L}_\theta(x_t^l) - \mathcal{L}_{\text{ref}}(x_t^l)\big)$$

$$\mathcal{L}_{\text{Flow-DPO}} = -\log \sigma\left(-\frac{\beta}{2} \Delta\right) + \lambda_{\text{SFT}} \, \mathcal{L}_\theta(x_t^w)$$

- All loss terms and statistics are computed in **fp32** even when the DiT runs in **bf16**.
- Timestep $t$ uses v5's `+0.15` logit-normal high-noise shift (confirmed critical by the 2026-12-10 inference probes: early steps lock in style).
- The small SFT anchor ($\lambda_{\text{SFT}} \approx 0.05$) prevents the well-known DPO "likelihood displacement" failure mode where both winner and loser velocities degrade together.

## 2. Zero-Extra-VRAM Reference Policy & Exact LoRA Export
`Qwen/Qwen-Image-2.1` + v5 LoRA already uses ~54 GiB VRAM during training. Keeping a second copy of the DiT for $v_{\text{ref}}$ would OOM on 80 GB GPUs.

**Solution:**
1. Load undistilled bf16 `Qwen/Qwen-Image-2.1` (`d26bb61231c349cf6b7896fa83353113880e1ba3`).
2. Merge `v5 step 800` LoRA (`rank=32, alpha=32, scale=1.0`) directly into `dit`'s linear weights (fp32 accumulate → bf16). Now the frozen `dit` **is** $v_{\text{ref}}$.
3. Attach a fresh zero-init delta `LoraLinear` (`rank=16, alpha=16, scale=1.0`) on the exact same `lora_names(n_blocks)` targets via `chameleon.v5.model.attach`.
4. During each micro-step:
   - Reference forward: set `m.scale = 0.0` for all delta modules, run under `torch.no_grad()`.
   - Policy forward: set `m.scale = 1.0`, run with grad.
5. **Exact zero-loss export:** Since $W_{\text{v5}} + \Delta W = B_{\text{v5}} A_{\text{v5}} + B_\Delta A_\Delta = [B_{\text{v5}}, B_\Delta] \begin{bmatrix} A_{\text{v5}} \\ A_\Delta \end{bmatrix}$ with `alpha = rank = 48` (`scale = 1.0`), concatenating the v5 and delta factors produces a **single standard diffusers/PEFT `.safetensors` LoRA** that drops straight into `chameleon.v5.infer` and `sparrow` with zero SVD approximation error. We also save `delta_r16.safetensors` separately so we can sweep delta strength at inference.

## 3. Data Strategy — Option 1 (Pilot → Full)
We already have 945 curated `(ref, target)` pairs across 420 style units in `runs/qwen_v5/dataset/manifest.json` (hosted at `tensorkelechi/chameleon-krea2-cache`) and 804 captions in `runs/qwen_v5/dataset/captions.json`.

- **Winner ($x_0^w$):** The real curated `target` image from the v5 dataset.
- **Loser ($x_0^l$):** Render from undistilled bf16 `Qwen/Qwen-Image-2.1` + `v5 step 800` on `(ref, caption)` at 768 px, 20 Euler steps, cfg=1.
- **Multi-Judge Scoring (fp32):**
  - `siglip_t`: SigLIP-2 (`google/siglip2-so400m-patch14-384`) image-text score (prompt alignment & collapse gate).
  - `oneig` & `csd`: style similarity to `ref` (via `chameleon.v5.judges.Judges`).
  - `dino`: content-copying similarity to `ref` (lower is better).
  - `face_margin`: stylized-vs-photo face margin on detected face crops (`chameleon.v5.faces.Faces` + SigLIP-2 text probes).
- **Filtering / Margin:** Keep pairs where `real_target` clearly beats `v5_gen` on the failure modes we want to fix (style gap, face realism bleed, high DINO leak, or visual/prompt collapse), while rejecting any broken/mismatched real targets.

## 3b. M1 curation (replaces the pilot's failure tags)
`style = mean(oneig, csd)` against the reference. All thresholds live in `config.CurateConfig`.
1. **Winners first.** Every eligible pair of mj, comix, oldbook, wikiart and k1 is judged before anything is rendered. Moodboard is excluded: its pixels are private and the output repo is public. A winner needs `style >= 0.60`, `siglip_t >= 0.08`, `dino <= 0.65` and csd < 0.70 to every held-out reference. At most 420 are rendered, in the order mj+comix, oldbook+wikiart, k1.
2. **Losers.** v5 step 800 at scale 1. Up to 50 stylized portraits also get a `face_contrast` loser with the adapter turned down (scale 0.0, or 0.25 if the two-portrait probe says 0.0 is unusable).
3. **Keep gate.** Reject a loser more than 0.02 closer in style, or an incoherent winner. Keep only on `style_gap >= 0.08`, a face gap (>= 0.03, winner >= 0.025), a leak gap (>= 0.08) or collapse (siglip_t drop >= 0.04, clip_t drop >= 0.05, or laplacian variance < 0.35 of the winner's). The last three need `style_gap >= -0.02`.

## 4. Module Map (`experiments/flowdpo/`)
| File | Role |
|---|---|
| `NOTES.md` | Rolling lab notebook (decisions, results, failures, next steps) |
| `DESIGN.md` | This architecture & math spec |
| `config.py` | Frozen dataclasses for pilot/full selection, scoring, and DPO training |
| `select.py` | Pair pool and pilot selector (disjoint from `locked12` / `handpicked_v2`) |
| `curate.py` | Pure gates: winner coherence, keep rule, collapse / blur, render order, face slice |
| `report.py` | Funnel, winner/loser means, kept / rejected contact sheets |
| `siglip.py` | SigLIP-2 (`so400m-patch14-384`) prompt & face-stylization scorer |
| `build_pairs.py` | Two-stage build: judge winners, render losers, judge, curate, upload to `tensorkelechi/chameleon-flowdpo-data` `m1/` |
| `runpod_runner.py` + `runpod_m1.sh` | RunPod community launcher, watchdog and teardown; the pod-side job |
| `dpo_train.py` | Zero-extra-VRAM Flow-DPO trainer + exact rank-48 merged LoRA exporter |
| `modal_pilot.py` | Thin Modal A100-80GB runner wrapping `build_pairs.py` (built the pilot) |
| `tests/test_flowdpo_math.py` | Fast CPU tests: rank-concat exactness, DPO signs, selectors, curation gates, curated-only loading |

## 5. Milestones & Git Discipline
- **M0 (Now):** Scaffold `experiments/flowdpo/`, pass CPU unit tests, run **24-pair pilot** dataset build, push pilot artifacts to public HF repo `tensorkelechi/chameleon-flowdpo-data`, and visually inspect the contact sheet + score distributions locally.
- **M1:** Adjust filtering thresholds / loser generation if needed, commit clean `experiments/flowdpo/` code to GitHub, run full ~350–400 pair dataset build.
- **M2:** Run Flow-DPO training (200–300 steps, eff bs 8, `beta=200`, `sft_weight=0.05`, `lr=1.5e-5`), evaluate on `locked12` + `handpicked_v2` + `h03` face metric, plot against v1–v5 frontier.
- **M3:** Only if M2 beats v5 cleanly, graduate Flow-DPO into `src/chameleon/`.
