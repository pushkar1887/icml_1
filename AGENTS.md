# Agent entry point (Claude, Codex, Gemini)

1. **Read `plan.md` first, all of it.** It is the single source of truth: problem, evidence, theory,
   laws (§5.4), method, experiments, compute, layout and the run log.
2. Work only on the stage `plan.md` names as current (header table, "Current stage"). The execution
   horizon is S0–S2; after S2, stop at review gate G2 (plan.md §11.1).
3. After every run (GitHub Actions, Kaggle or laptop), add an entry to `plan.md` §20 (Run log) using
   its template, update the header ("Current stage", "Next action"), and tell Pushkar which stage the
   project is in. Log failed runs too.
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

## Working as a team of agents (plan.md §12.8)

Work like a senior research group: one lead who owns the science, specialists who execute precisely.

- **Orchestrator = the strongest model (Opus).** It owns `plan.md`, every design decision, diagnosis by
  law, integration of subagent output, commits, pushes, Kaggle launches and anything near credentials.
  It does complex or risky work itself: a failed law, theory, a design change, G2, anything where a
  wrong answer costs a rerun.
- **Delegate when the task is bounded, the brief is shorter than doing it, and the files are disjoint.**
  Pick the cheapest model that will get it right the first time:

  | Work | Model | Effort |
  |---|---|---|
  | Lookups with a yes/no or a URL answer: HTTP status, licence text, venue, repo exists, file inventory, log summaries | Haiku | low |
  | Fact-finding that needs judgment: does the code do X, is the dataset coded as we assume, literature checks | Sonnet | medium |
  | Bounded implementation from upstream source: a model wrapper, a data builder, tests | Sonnet | high |
  | Diagnosis, theory, design, integration, final review | Opus (orchestrator) | high |

- **A brief is self-contained.** It names (a) the goal and what "done" looks like, (b) the exact
  `plan.md` sections and files to read (never "read all of plan.md"), (c) the files the agent owns and
  the files it must not touch, (d) the output format: facts with sources, each tagged [verified] or
  [to verify]. Subagents never commit, push, launch Kaggle jobs, touch credentials or write planning
  files; shared files (`src/mnarfm/models/__init__.py`, `pyproject.toml`, `plan.md`) are integrated by
  the orchestrator.
- **Run agents in parallel only on disjoint files.** Independent lookups go to one agent with a list,
  not one agent per item.
- **Trust, then verify.** Before anything from a subagent enters `plan.md` or a run: run the tests,
  spot-check one source per claim, read the diff. A subagent's report is a claim, not a result.
- **Senior-researcher standard for everyone:** name the law, write the prediction before the run, log
  negative results, never upgrade [to verify] to [verified] without a source, and prefer a
  model-agnostic check to a special case (example: the numerical noise floor ν in `smoke_model.py`).

Code lives in `src/mnarfm/`, configs in `configs/`, entry points in `scripts/`, tests in `tests/`,
workflows in `.github/workflows/`, Kaggle launchers in `notebooks/kaggle/`. Upstream reference code:
`third_party/` (re-create with `scripts/clone_third_party.sh`). Run outputs go to GitHub Releases /
Kaggle outputs; aggregated tables go to `results/tables/`.
