# Live progress
Last updated: 2026-11-28 | Documentation set r76

## Status — v1 EXPERIMENTS COMPLETE (2026-11-29)
- Main pipeline and augmentation study are both done; results are recorded in PROJECT (v1 sections) and the registry r45.
- Remaining work:
  1. review the real figures (pending download);
  2. commit stage 2: augmentation-study code, runner script and docs;
  3. report;
  4. demo;
  5. README rewrite for v1;
  6. repo cleanup on the VM (restore the deleted v0 scripts; optional).
- Optional extensions: more S epochs (still rising at e3); widen E's grid past the S/D bounds.

## Earlier plan (completed)
See the PROJECT "v1 rebuild" section. Next steps, in order:
1. VM self-tests and smoke.
2. In parallel: S fine-tune on A | T/E/D caches on B and T/E caches on test.
3. In parallel: S refit on all 32 | S caches on B, then the D/P refit, then D caches on test.
4. `v1_fusion fit`, then review `lock.json`.
5. S-refit caches on test.
6. `score-test`, `deploy`, `figures`.

- **Step 1 done (VM, user console, 2026-11-28):** all v1 self-tests PASS; smoke PASS.
  - Per-clip GPU time with flips: T .112 s, E .085 s, S stretched .518 s / letterbox .510 s, D .012 s; decode .055 s.
  - Peak memory: T/E about 460 MiB, S 1.4–1.5 GiB.
  - S training step: decoder only (8 tensors), peak 410 MiB.
  - Caching estimate: 1.9 h for all 4 sets in a single job.

- **Step 2 done (VM, user console):**
  - S on the B subset (adaptive F1 %): frozen stretched 18.497, frozen letterbox 16.534; fine-tuned letterbox e1 18.917, e2 20.974, **e3 23.666 → chosen**. Still rising at e3, the edge of the planned 3 epochs, so it's likely under-trained (limitation).
  - Plain-map F1 % on B, clean vs augmented: T 50.824 / 49.015, E 24.185 / 23.389, D 26.093 / 24.922.
  - Fixation frames: B_clean 5,520, B_aug 5,485, test_clean 8,297, test_aug 8,248.
  - All 10 caches PASS.

- **Step 3 (VM):**
  - S refit on all 32 PASS. S caches on B PASS.
  - First fit, lock archived as `lock_grid1.json`:
    - **T:** loglinear S .2, D 0, P 0, anchor TTA on, threshold .01; B 51.243 vs T alone 50.824.
    - **E:** S .6, D .3, P .2 (all on the grid upper bounds), anchor TTA on, threshold .02; B 30.601 vs 24.185.
    - Learned fusion lost to loglinear in 3-fold B CV for both anchors. Best learned was anchored KL+softF1: T 47.98 vs 51.20; E 26.45 vs 30.60.
  - The original v1_refit_cues failed: v0 DINOv2 features had been removed by hygiene. The rewrite recomputes them from the v0 target frames, with a v0-map reproduction gate.
  - **Widened grid** (S ≤1.3, D ≤.6, P ≤.45; 1,428 configurations), refit on B before any test scoring. Final lock:
    - **T:** unchanged (S .2, D 0, P 0, anchor TTA, threshold .01; B 51.243).
    - **E:** S 1.3, D .6 (both again on the upper bound), P .3, anchor TTA, threshold .006; B 33.929 vs 24.185 alone; B CV 33.881.
    - Learned fusion still loses in CV.
    - Recommendation: accept the lock and report the E boundary as a limitation, because the cue-dominated optimum for a weak cross-domain anchor makes the E gain a lower bound.
  - Deploy timing fix: the anchor flip pass is skipped when the spec doesn't use it.

- **Augmentation study redesigned (user, 2026-11-29: the most valuable option, long unattended run OK):** a controlled replica of the main pipeline in which the cue models are trained with clip-consistent augmentation.
  - Sa = ViNet-S fine-tuned with augmentation: epoch chosen on the same B subset, refit on all 32.
  - Da = DINOv2 head on clean + 3 augmented copies per frame: an A-only head for B and an all-32 head for test.
  - A loglinear lock on B (`lock_augcues.json`).
  - Fusion fitted on B_clean ∪ B_aug for both cue sets (`lock_both_{clean,aug}.json`).
  - Scored once on test in `summary_aug.json`, with paired bootstrap and Holm, plus degraded-test robustness. Main results are unchanged.
  - Runner: `scripts/v1_aug_pipeline.sh`. Estimated 4–5 h wall time.
  - The rubric doesn't require a second dataset; training/accuracy curves were added to the figures.

Cut order if late: test_aug robustness, then the augmentation study. The S refit is not cuttable. Report, demo and repo cleanup come later.

## v0 status (historical, superseded by v1)
Compression complete on validation: both BatchNorm-safe stages PASS, all ten compressed candidates within proposed .10 pp loss tolerance; registry r43/199. P+ST FP16 51.500036% fixed F1, 152.354 MiB serialized, 511.108 MiB peak allocated, 72.831/140.114 ms model/E2E; INT8 storage 51.457809%, 77.346 MiB, same runtime VRAM. FP16 recommended, not adopted. Locked AMP EGTEA results unchanged (2021 clips/993 fixations). No next commands or experiments until user explicitly resumes. On resumption review compression adoption, then qualitative/failure analysis, demo, figures/report, deferred external evaluation (GTEA inaccessible, Ego4D alternate subject to scope/license/protocol).

| ID | Status | Outstanding |
|---|---|---|
| M1 | EGTEA verified | GTEA dataset/loader pending; historical excluded clip now decodes, exclusion retained/disclosed |
| M2 | Original inference and DINOv2 screening complete | Replacement round and standardized profiling complete |
| M3 | Original adaptation and D head complete | No further head training approved |
| M4 | Selected and DINOv2 feature caches complete | Motion/object caches complete; historical training caches partial |
| M5 | Validation complete | Architecture/precision/threshold lock approved |
| M6 | Original ablations complete | Ten-config final batch includes two new cached subsets; DT duplicates TD .05 |
| M7 | FP32/AMP complete | FP16 and INT8 storage validation complete; adoption and compressed test evaluation not approved; optimized streaming not measured |
| M8 | EGTEA complete | GTEA absent, original archive DNS failure; external evaluation deferred |
| M9 | Partial | Hygiene done per user; VM 54→25 GiB, README/env/patches generated; r45 sync verified, new files/docs sync pending; clean-source patch reconstruction PASS (not full environment reproduction); demo/Q&A |
| M10 | Pending | Paper, figures, rubric/submission |

## Final standardized profiling
See PROJECT and `results/final_selection/summary.json` for full FP32/AMP profiles and uncertainty. P+ST AMP has 79.683M parameters; P+STD 101.782M; T 70.182M. AMP retains FP32 weights. Model-only/E2E timings and allocated/reserved memory are distinct; no real-time streaming claim.

Paper guardrails: validation intervals include zero; EGTEA locked test P+ST vs T +.399 pp (95% paired bootstrap .127–.644), vs weighted CSAT +.203 pp (−.004–.406). Unadjusted intervals, subject overlap and possible released checkpoint exposure; no independent-subject, equivalence or published GLC superiority claim. KL worsens. Measured cost savings apply to benchmark only. Compression validation complete; qualitative analysis, demo, external evaluation and report pending. Work paused.
