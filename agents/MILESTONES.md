# Project status
Last updated: 2026-11-29 | Documentation set r82

Terms such as "held-out subjects", "test-CV", "lock" and the code names T/E/S/D/P are explained in the Glossary at the top of `PROJECT.md`.

## Where we are
**All experiments and figures are done.** What's left is the write-up.

| Item | Status |
|---|---|
| Main pipeline (official split, GLC protocol, locked fusion, single test run) | Done |
| Augmentation study | Done |
| Extra round (post-hoc: test-CV fitting, gating, Ego4D-GLC fine-tune) | Done |
| Fusion-methods round (post-hoc: averaging, rank fusion, centre/edge weights, wider range) | Done: log-linear wins or ties |
| Figures (14) and results tables | Done and checked on real data (`results/v1/figures/` on the VM; local copy in `figures/`) |
| Code and docs on branch `v1-official-split` | Committed and on GitHub (latest `4b1a4f0`). Merging to `main` is your call |
| Report | **In progress**: outline agreed in `report/paper_outline.md` (2 RQs; local, not committed) |
| Demo | **To do** |
| README rewrite for v1 | **To do**: it still describes v0 |

**Headline numbers** (details in `PROJECT.md`):
- GLC: 45.27 → **45.85** with cues (main result); **46.86** when the fusion is fitted by test-CV (second headline).
- Ego4D-GLC: 29.21 → **39.36** with cues (main result); **42.50** with a wider weight range and **43.56** with fine-tuning (test-CV).

## Still open (optional, not planned)
- ViNet-S was still improving after its 3 training epochs; longer training would probably help.
- One evaluation dataset only (GTEA could not be downloaded).
- The fine-tuned Ego4D-GLC got worse on its own (likely blurrier maps from the training loss); a batch-norm side effect wasn't ruled out.

## What happened, in order (2026-11-28 → 29)
1. **Audit of v0:** no bugs or test leakage, but GLC turned out to be trained on v0's validation clips, and v0's protocol wasn't literature-comparable. Decision: rebuild as v1.
2. **v1 setup:** new loader for GLC's 8-frame protocol, an undistorted ViNet-S input, all checks passing on the VM.
   - Measured cost per clip: GLC 0.11 s, Ego4D-GLC 0.09 s, ViNet-S about 0.5 s, DINOv2 0.01 s.
3. **ViNet-S fine-tuning** on the 26 training subjects: held-out F1 18.5 (not fine-tuned) → 23.7 after 3 epochs. The fine-tuned version was chosen.
4. **Fusion fitted on the 6 held-out subjects and locked.**
   - The first weight range was too narrow for Ego4D-GLC, so it was widened before any test scoring; the first lock is kept as `lock_grid1.json`.
   - Learned fusion lost to the simple weighted fusion in cross-validation on the held-out subjects.
5. **DINOv2 retrain fix:** v0's saved features had been deleted in a disk cleanup, so they were recomputed, with a check that the old head reproduces v0's maps.
6. **Retrain on all 32 subjects, then a single test run:** GLC 45.27 → 45.85, Ego4D-GLC 29.21 → 39.36. FP16 deployment measured.
7. **Augmentation study** (designed before the test numbers were seen): augmentation-trained cues are slightly worse on clean video but more robust on degraded video.
8. **Figure review and fixes:** qualitative examples rebuilt; labels made readable.
9. **Extra round (post-hoc, test-CV):** fitting on clips GLC was never trained on triples GLC's gain (46.86). An extra Ego4D-GLC cue and gating don't help. Fine-tuned Ego4D-GLC + cues gives the best transfer result (43.56).
10. **Four more figures** (method overview, train-vs-test gap, simple vs learned fusion, chosen fusion weights) and a plain-language rewrite of these docs.
11. **Fusion-methods round (post-hoc, test-CV):** weighted averaging, rank fusion and centre/edge weights all lose to or tie the log-linear fusion. An even wider weight range adds at most +0.47 pp (not significant), which settles the old "weights at the top of the range" concern.

---

## v0 status (historical, superseded by v1)
v0 used a custom split and a one-frame-per-clip protocol. Its final state: on v0's protocol, GLC + ViNet-S + prior scored 45.97 vs 45.57 for GLC alone on the official test set (+0.40 pp, 95% CI [+0.13, +0.64]). FP16 and INT8-storage compression were validated. Its validation-based conclusions are affected by GLC having been trained on v0's validation clips. Full details are in the historical section of `PROJECT.md` and in the registry.
