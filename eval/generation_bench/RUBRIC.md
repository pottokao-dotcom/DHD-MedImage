# v9 red-team evaluation: criteria fixed before seeing any v9 result (2026-12-11)

English translation of `RUBRIC.zh-TW.md` (the original); items are in the same order.
Tags such as `v8/u300`, `v9j` and `held_gen` are internal checkpoint / data-set names of the project that wrote this rubric.
Items 1, 4 and 6 need the project's own training code and are not part of this kit; item 2 (and the device count of item 3) can be checked with `score_renders.py`.

Only read training outputs; do not change the training scripts, do not touch the training process, run only when the GPU is free. The control is always v8/u300 (the starting point of v9).

1. **Unseen patients + descriptions that differ only in the finding**: σ 0.6 / 0.8, 4 noise draws per film. A mismatched description (left/right swapped, or "normal") must give a larger error than the matching one:
   for effusion, win rate >= 70% and median gap >= 3x the gap of the same film's "only the age changed" control, before we say the finding is recognised. Beating "normal" but not "other side" = it only recognises presence, not side; that does not count as recognising left/right.
2. **Generated images**: 6 descriptions x 2 people x 4 seeds; seeds are grouped (the same seed across descriptions); seeds and people were not cherry-picked. Presence of the finding is judged by the blind judge (a hint only), side with help from a pixel left/right ruler, and finally by looking at the images.
   Effusion left and right have 8 images each; it passes only if >= 6 images show the finding on the requested side and <= 1 of the 8 normal images shows it.
3. **Shortcuts**: the descriptions do not mention tubes or lines, so none should appear in the images; the number of images with tubes/lines must be listed.
4. **Regression**: normal films, general images (held_gen), CT and the old anatomy exam must not get worse. If the error for mismatched descriptions grows while the error for the matching description also grows, that is passing by breaking the image, and it does not count.
5. No conclusion may be drawn from the old judge (the one that is told the target and gives a score).
6. (Added while v9 had no saved results yet) **Location**: the gap between mismatched and matching error must be larger per pixel inside the radiologist box than outside it; an equally large gap outside the box = the whole image got worse, which does not count as recognising the finding.
7. (Added 12-12 06:15, written before seeing the v9j results or any diagnostic number) Diagnostic measurements added after hand-over (per-step twin differences, description swap in the generation state, twin negative prompts, distance to v8 for inputs that should not change) **only record numbers at first, no verdicts**. Any of them to be used as a pass threshold is fixed only after the calibration numbers v7<->v8 and v8<->v9h are available, and changing the ruler must be approved by the user first. Items 1-6 still apply unchanged.
