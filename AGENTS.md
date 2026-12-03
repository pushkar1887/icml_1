# Agent entry point (Claude, Codex, Gemini)

1. **Read `plan.md` first, all of it.** It is the single source of truth: problem, evidence, theory,
   method, experiments, compute, layout and the run log.
2. Work only on the stage `plan.md` names as current (header table, "Current stage").
3. After every run, local or Kaggle, add an entry to `plan.md` §20 (Run log) using its template.
   Log failed runs too.
4. If you change a design choice, update the relevant section and add a dated row to §19 (Decision log).
5. Do not create new planning `.md` files. Do not edit `research/archive/`.
6. Never commit `data/`, model weights or credentials.
7. Not part of this project, do not touch: `base_papers/motif_transfer/`, `input/`.

Code lives in `src/blindpeak/`, configs in `configs/`, entry points in `scripts/`, Kaggle launchers
in `notebooks/kaggle/`, outputs in `results/runs/<run_id>/`.
