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

Declared rules, fixed before the run: composed v6 step = `experiments.flowdpo.m2_eval.pick_best` against the v5 anchor
rendered in the same job; composed taste step = 100 unless the caller passes another.

Tests: `PYTHONPATH=src:.:tests pytest experiments/v6_pdr/tests experiments/tastedpo/tests` (CPU).

## Log
