# Agent entry point (Claude, Codex, Gemini)

1. **Read `plan.md` first, all of it.** It is the single source of truth: problem, evidence, theory,
   method, experiments, compute, layout and the run log.
2. Work only on the stage `plan.md` names as current (header table, "Current stage").
3. After every run (GitHub Actions, Kaggle or laptop), add an entry to `plan.md` §20 (Run log) using
   its template. Log failed runs too.
4. If you change a design choice, update the relevant section and add a dated row to §19 (Decision log).
5. Do not create new planning `.md` files. Do not edit `research/archive/`.
6. **The laptop is not a data store.** No raw data or model weights locally. CPU jobs run on GitHub
   Actions, GPU jobs on Kaggle (accounts A1–A6), data lives in Kaggle Datasets (plan.md §12).
7. Never commit `data/`, model weights, paper PDFs or credentials. The repo is public. Never read,
   print or write Kaggle keys; they live in GitHub Actions secrets and outside the repo.
8. Not part of this project, do not touch: `c/` (holds `base_papers/motif_transfer/` and `input/`).

Code lives in `src/mnarfm/`, configs in `configs/`, entry points in `scripts/`, workflows in
`.github/workflows/`, Kaggle launchers in `notebooks/kaggle/`. Run outputs go to GitHub Releases /
Kaggle outputs; aggregated tables go to `results/tables/`.
