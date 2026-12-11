# Chameleon v6-PDR (position-decoupled reference keys): lab notes

Isolated experiment (`experiments/v6_pdr/`); `src/chameleon/` is imported read-only.

## What v6-PDR is

The v5 recipe on the v5 release pairs, with one change: reference image tokens get `(y, x) = (0, 0)` in the 3D rope,
in training and in inference. They keep their frame index (the one upstream gives them), so the DiT still tells the
reference from the target. Target and text positions are unchanged.

- **Where upstream builds positions.** `qport.dit.rope_positions`: text advances one counter on all three axes; an image
  block freezes the frame index and lays a zero-centred (y, x) grid. `rope_axes = (16, 56, 56)`, so complex columns 0-7
  are the frame and 8-63 are y and x. `pdr.py` sets columns 8+ of the reference rows to 1 (rotation by position 0).
- **Hook.** `layout` is imported by name into `v5.train` and `qport.model`; those two names are replaced. Patching
  `qport.dit.layout` would do nothing.
- **What it removes, and what it does not.** On the DiT side the reference latents become a set: no target token can
  address a reference token by its place (test: permuting the reference latent rows moves the target velocity by 2e-7
  relative with PDR, 4e-2 without, on the tiny fake DiT). It does not remove content: each latent token still holds its
  16x16 px patch, and the Qwen3-VL prompt states attend to the reference with that encoder's own 2D positions. Spatial
  copying through DiT position matching is blocked; copying in general is not impossible.
- **Against v5, more than PDR may differ.** v5 was released from an older trainer. The config fields are the same, the
  pairs are the stored release list (786), but there is no no-PDR control trained from today's code.

## Files

`config.py`, `pdr.py`, `train_v6.py` (upstream `v5.train.run` with the release pair list, private resume state, public
adapters), `eval_v6.py` (upstream `v5.evaluate` per arm; unmerged v6 + taste), `job.sh` / `pod.sh` / `nebius_job.sh`,
`tests/test_v6_pdr.py`.

`eval_cfg_taste.py` (eval only, `STAGES=cfgtaste`): factorized 3-branch CFG with APG, and unmerged Taste-DPO v2
step 100, on v5 step 800 and m2 step 100. Per step, in fp32:
`v = v_uncond + w_text (v_text - v_uncond) + w_style(t) apg(v_full - v_text)`; full = trigger + caption with the ref,
text = bare caption without a ref (v5's `no_ref` mode), uncond = empty prompt without a ref. v5 never trained the
uncond branch (its `empty_caption` mode keeps trigger and ref), so it is the base's unconditional with the adapter on.
APG projects on `v_full` (the conditional of the style step, as in the paper), `eta = 0`, no norm clip. Fixed before
the run: flat `w_text = w_style = 2`; taper `w_style` 2.2, falling linearly to 1.0 over the last 6 of 20 steps.
Tests: `tests/test_cfg_apg.py` (with unit weights and `eta = 1` the sampler reproduces `qm.edit_mix`).

Declared rules, fixed before the run: composed v6 step = `experiments.flowdpo.m2_eval.pick_best` against the v5 anchor
rendered in the same job; composed taste step = 100 unless the caller passes another.

Tests: `PYTHONPATH=src:.:tests pytest experiments/v6_pdr/tests experiments/tastedpo/tests` (CPU).

## Log

### 2026-12-11 — v6-PDR trained and evaluated: style collapses

Job `aijob-e00mgmn2b5gdk8hqh0` (shared with Taste-DPO v2), preemptible H100, commit `4839ccc`; 800 steps at about
3.1 s/step, peak 54 GiB, loss flat at 0.23-0.25. Eval: upstream `v5.evaluate`, v5 re-rendered on the same GPU.
`out/eval/summary.json`.

| arm | locked12 OneIG | CSD | DINO leak | CLIP-T | h03 CSD | face kept |
|---|---|---|---|---|---|---|
| v5 s800 (same GPU) | 0.5219 | 0.5475 | 0.0906 | 0.2405 | 0.7051 | 0.82 |
| v6-PDR s600 | 0.3731 | 0.3541 | 0.0705 | 0.2473 | 0.2982 | 0.94 |
| v6-PDR s800 | 0.4181 | 0.4113 | 0.0806 | 0.2410 | 0.4501 | 0.94 |

- Picked s800 by the declared rule. The compose stage (v6 + taste) was first skipped because v6 is far below v5;
  it was run later the same day (next entry but one).
- **By eye (one seed):** v6 keeps a rough palette but loses the medium. `s63` cyanotype gains warm bread colours, `s25`
  sumi-e gets an orange fox, `s74` 32-bit dither turns flat green, `s89` high-key becomes a normal watercolour, `s43`
  cut paper becomes flat halftone. The lower DINO leak comes with the lower style, not instead of it.
- **Diagnosis (a hypothesis, not tested).** With every reference token at `(y, x) = (0, 0)` the DiT sees the reference
  as an unordered set of 16x16 px patches. Brushwork, hatching, dither and edge treatment live in how neighbouring
  patches relate, which the DiT can no longer read, and the base model never saw such a layout. The test of this would
  be a partial version (positions jittered or coarsened, not erased).
- **What it does not prove.** There is no no-PDR control from today's trainer (see above), so the whole gap cannot be
  pinned on PDR; a trainer or data-pipeline difference against the v5 release is not ruled out.

### 2026-12-11 — eval only: 3-branch CFG + APG, and Taste-DPO v2 on v5 and m2

Job `aijob-e00n4vqychgtccc45s`, preemptible H100 ($2.37/h spot; H200 $2.50), commit `b733d4f`, 11:18:51 → 11:39:43 UTC
(about $0.83 by run time). No failures; no job, instance or disk left afterwards. `out/eval_cfg_taste/`; public:
`tensorkelechi/chameleon-v6-pdr/eval_cfg_taste/`. h03 renders are in the private repo only.

| arm (locked12) | OneIG | CSD | DINO leak | CLIP-T | SigLIP-T | color | sharpness | s/image |
|---|---|---|---|---|---|---|---|---|
| v5 s800 | 0.5231 | 0.5487 | 0.0937 | 0.2412 | 0.1802 | 67.9 | 1711 | 2.2 |
| v5 + CFG flat | **0.7167** | 0.6072 | 0.0999 | **0.2644** | 0.2050 | 68.4 | 1778 | 6.1 |
| v5 + CFG taper | 0.6648 | 0.6191 | 0.0996 | 0.2574 | 0.2023 | 69.8 | 1889 | 6.1 |
| v5 + taste | 0.4379 | 0.5193 | 0.0881 | 0.2293 | 0.1692 | 82.3 | 1742 | 2.2 |
| v5 + taste + CFG taper | 0.6077 | **0.6233** | 0.0986 | 0.2557 | 0.1971 | 75.9 | 1993 | 6.1 |
| m2 s100 | 0.6726 | 0.5720 | 0.1044 | 0.2550 | 0.1945 | 70.9 | 3026 | 2.2 |
| m2 + taste | 0.6193 | 0.5343 | 0.0982 | 0.2502 | 0.1839 | 84.8 | 3169 | 2.2 |
| m2 + taste + CFG taper | 0.6815 | 0.6105 | 0.1080 | 0.2631 | 0.1978 | 78.4 | 3208 | 6.1 |

n = 12, one seed; compare within this job only and treat differences under about 0.03 as noise.

- **CFG at scale 2 is the win, not the factorization.** In the flat arm `w_text = w_style = 2` and APG removes next to
  nothing after step 0, so `u + 2(t - u) + 2(f - t) = u + 2(f - u)`: plain CFG at scale 2 against the empty, no-ref
  unconditional. v5 + flat against v5: OneIG +0.19 (11 of 12 cases up), CSD +0.06 (9 of 12), CLIP-T +0.023, DINO
  +0.006. It is level with or above m2 at cfg 1 on every judge; the OneIG edge over m2 is not robust (6 of 12 up), the
  CSD one is more so (9 of 12). Cost: 2.8x the time per image. Only the taper arms split text and style guidance, and
  they show no benefit yet.
- **APG did almost nothing here.** The part of the style delta parallel to `v_full` holds 13% of its energy at step 0
  and under 1% from step 5 on, so `eta = 0` removes next to nothing: this is close to plain 3-branch CFG. No `eta = 1`
  arm was run to measure it.
- **Taper:** against flat, OneIG -0.05, CSD +0.01, leak unchanged. The two also differ in peak weight (2.2 vs 2.0), so
  this does not isolate the taper. No reason to prefer it.
- **Taste-DPO v2 under a style ref hurts** at cfg 1: v5 OneIG -0.09, CSD -0.03, CLIP-T -0.012 (down in 10 of 12); m2
  OneIG -0.05, CSD -0.04 (down in 10 of 12). By eye it adds saturation and artifacts (red line in `s89`, coloured grass
  in the `s25` ink drawing). With CFG the CSD loss goes away but OneIG stays lower than CFG alone.
- **By eye:** CFG renders objects more completely and drops the reference's building fragments from the `s43`
  chameleon; on private h03 the lines are heavier, closer to the ref.
- **Taste step:** 100 was run, as asked. The v2 notes had picked 50 by eye for sky mottling, before any composition
  number; step 50 under a ref is untested.
- **Weights were not tuned:** one setting, fixed before the run. Next, on v5: a sweep with `w_text != w_style` (for
  example 1.5 / 3 and 3 / 1.5), plain CFG at the same scale as the control, and an `eta = 1` arm for APG.
- Peak memory per arm is not comparable here (the judges load after the first arm).

### 2026-12-11 — compose: v6-PDR + unmerged Taste-DPO v2 (owner claude-sonnet-5-5/claude-code/6553f2e8)

Job `aijob-e00a9qwnm34e44qryy`, preemptible H100, commit `10c903e`, 12:22 → 12:43 UTC (about $0.80); no preemption.
v5 and v6 arms reused from job `e00mgmn2b5gdk8hqh0`. v6 step 800 by the declared pick rule. **Taste step 50 is a
deviation from the declared rule (100):** chosen by eye on the v2 benchmark sheet, for the mottled skies at 75 / 100,
before any composition number existed. Stack = one fp32 rank-40 adapter (concatenated factors), nothing merged.

| locked12 (n = 12) | OneIG | CSD | DINO leak | CLIP-T | face dino (n = 17) | face kept |
|---|---|---|---|---|---|---|
| v5 s800 (same GPU) | 0.5219 | 0.5475 | 0.0906 | 0.2405 | 0.4173 | 0.82 |
| m2 s100 (A40, earlier run) | 0.6762 | 0.5834 | 0.1066 | 0.2610 | 0.4222 | 0.94 |
| v6-PDR s600 | 0.3731 | 0.3541 | 0.0705 | 0.2473 | 0.4922 | 0.94 |
| v6-PDR s800 | 0.4181 | 0.4113 | 0.0806 | 0.2410 | 0.4617 | 0.94 |
| v6 s800 + taste v2 @ 0.5 | 0.3474 | 0.4228 | 0.0854 | 0.2344 | 0.4375 | 0.94 |
| v6 s800 + taste v2 @ 1.0 | 0.3292 | 0.4154 | 0.0956 | 0.2284 | 0.4226 | 0.94 |

| handpicked (56, public refs) | OneIG | CSD | DINO leak |
|---|---|---|---|
| v5 s800 | 0.6586 | 0.5826 | 0.1443 |
| v6-PDR s800 | 0.4693 | 0.4332 | 0.1073 |
| v6 s800 + taste @ 0.5 | 0.4626 | 0.4551 | 0.1104 |
| v6 s800 + taste @ 1.0 | 0.4546 | 0.4732 | 0.1187 |

handpicked_v2 subset (12 private-sheet rows): v5 OneIG .734 / CSD .681 / leak .282; v6 .548 / .500 / .177; + 0.5
.586 / .513 / .170; + 1.0 .557 / .517 / .179.

- **Taste does not rescue v6.** locked12 OneIG falls further (-0.07, -0.09), CSD is flat, CLIP-T drops a little. On the
  56 handpicked renders CSD rises (+0.02, +0.04) while OneIG is flat to slightly down. The judges disagree; by eye it
  adds saturation and stray colours. face dino falls (0.46 → 0.42), which here is the added colour, not better faces.
- **h03 by eye:** v5 keeps the angular two-colour ink drawing. v6 does not: the astronaut row turns into a navy and
  pink halftone print and the portrait row into a conventional pretty face with multicolour strokes. Taste adds more
  colours the reference does not have (OneIG on `h03_a`: v5 .26, v6 .05, + 1.0 -.11).
- **h05_old by eye:** all four arms give a generic painted portrait; none carries the reference's mosaic texture, and
  v6 is further from it than v5 (OneIG .78-.83 → .57-.63).
- **Copying, the one thing that did improve:** v6 stops carrying reference shapes over (the flower inside the sun on
  `kdba_a`, the seated figure's structure on `h03_a`), which the lower DINO leak on the 12 private rows reflects. It is
  bought with the medium.
- **A narrower variant to try, not run.** `decouple` removes (y, x) from every attention involving the reference,
  including reference → reference, so the reference cannot see its own local structure in any of the 32 blocks. Keeping
  2D rope for reference self-attention and removing it only from the keys the target queries see would be the "position
  decoupled keys" proper. It needs two key sets per block, so a custom block forward, not a layout patch. Second open
  point: v6 was still rising from step 600 to 800.
- **Cost of the two v6 / taste jobs:** about $3.49 + $0.80 at $2.253/h (estimate from run time, not a bill).

Chart: `chart.py` → `out/tradeoff_v1_to_v6.png`. Sheets: `out/locked12_v6_compare.jpg` (public copy under
`tensorkelechi/chameleon-v6-pdr/eval/`), `out/handpicked_v6_compose.jpg` (private:
`tensorkelechi/chameleon-private-eval/v6_pdr/eval/`).

