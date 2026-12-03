# Agent entry point (Claude, Codex, Gemini)

1. **Read `plan.md` first, all of it.** It is the single source of truth: problem, evidence, theory,
   laws (§5.4), method, experiments, compute, layout and the run log.
2. Work only on the stage `plan.md` names as current (header table, "Current stage"). The execution
   horizon is S0–S2; after S2, stop at review gate G2 (plan.md §11.1).
3. After every run (GitHub Actions, Kaggle or laptop), add an entry to `plan.md` §20 (Run log) using
   its template. Log failed runs too.
4. If you change a design choice, update the relevant section and add a dated row to §19 (Decision log).
5. **Diagnose by law** (plan.md §5.4–§5.6): name the law a check tests, write the predicted sign and
   size before running, and walk the diagnostic ladder in order.
6. **Main baselines are peer-reviewed only** (plan.md §4.6). Preprints are secondary.
7. Do not create new planning `.md` files. Do not edit `research/archive/`.
8. **The laptop is not a data store.** No raw data or model weights locally. CPU jobs run on GitHub
   Actions, GPU jobs on Kaggle (accounts A1–A6, both T4s, plan.md §12.7).
9. **What goes in git** (plan.md §0 rule 9): code, configs, paper PDFs, small processed data
   (< 50 MB per file). Never: credentials, model weights, raw data, `third_party/*/` clones. The repo
   is public. Never read, print or write Kaggle keys; they live in GitHub Actions secrets and outside
   the repo.
10. Not part of this project, do not touch: `c/` (holds `base_papers/motif_transfer/` and `input/`).

Code lives in `src/mnarfm/`, configs in `configs/`, entry points in `scripts/`, tests in `tests/`,
workflows in `.github/workflows/`, Kaggle launchers in `notebooks/kaggle/`. Upstream reference code:
`third_party/` (re-create with `scripts/clone_third_party.sh`). Run outputs go to GitHub Releases /
Kaggle outputs; aggregated tables go to `results/tables/`.
