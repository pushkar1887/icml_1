"""TabPFN-TS wrapper (secondary baseline, plan.md §7.4 "Foundation models" row; two-sided track §7.1).

TabPFN-TS frames forecasting as tabular regression: every time step is a row, the features are the running index,
calendar terms and FFT-detected seasonal sin/cos pairs, the target is the value; the pretrained TabPFN regressor
(in-context, no training) predicts the target for the rows to forecast. This wrapper builds that table itself (it
reuses the package's own feature generators and its per-series inference routine) so that one code path serves both
tracks:

- causal ``predict_quantiles``: training rows = recorded context steps, test rows = the next H steps;
- retrospective ``impute_quantiles``: training rows = every recorded step of the window (before AND after a gap),
  test rows = the unrecorded steps; recorded steps echo their value with zero spread (as ``LinearInterp`` does).

Facts about the upstream package (checked 2026-12-14). Tags: [verified: source] / [to verify].

Package and licence
- PyPI ``tabpfn-time-series`` 1.4.0 (uploaded 2026-10-28), import name ``tabpfn_time_series``, Python >= 3.10.
  [verified: https://pypi.org/pypi/tabpfn-time-series/json]
- Code licence Apache-2.0. [verified: https://github.com/PriorLabs/tabpfn-time-series/blob/main/LICENSE]
- Weights are licensed separately and are NON-COMMERCIAL for TabPFN-3.5 (the LOCAL default); first use needs a
  PriorLabs account that has accepted the licence, and headless runs read ``TABPFN_TOKEN``.
  [verified: https://github.com/PriorLabs/TabPFN README, sections "License" and the licence/token FAQ]
- Paper: Hoo, Müller, Salinas, Hutter, "From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting",
  arXiv:2501.02945 (v5, 2026-11-23); earlier versions at the NeurIPS 2024 TRL and TSALM workshops.
  [verified: https://arxiv.org/abs/2501.02945 and the package README news]. Archival peer-reviewed venue: [to verify]
  (none found; treat as a preprint, hence secondary per plan.md §4.6).

How NaN in the context are handled (the model's own documented missing path)
- ``TabPFNTSPipeline.predict`` drops every context row whose target is NaN; a series with <= 1 valid value has its
  NaNs filled with 0 instead. [verified: tabpfn_time_series/pipeline.py:68-100 (_handle_missing_values), :103-112]
- Features are computed AFTER the drop, and ``RunningIndexFeature`` and ``AutoSeasonalFeature`` index rows by
  ``groupby(item_id).cumcount()`` over the concatenated (kept context rows, then horizon rows) frame, so a gap
  compresses the running index and shifts the seasonal phase; calendar features read the true timestamps.
  [verified: features/basic_features.py:15, features/auto_features.py:78, features/feature_transformer.py:41]
  ``time_aligned=True`` (default here) keeps every step in the frame while computing features, so the index and
  phase are the true time positions; ``time_aligned=False`` reproduces the shipped compressed behaviour.
  The recorded rows that train TabPFN are identical in both settings.
- ``AutoSeasonalFeature`` detects periods by FFT on the recorded values only (NaNs dropped, so a gappy series is
  analysed as if contiguous). [verified: features/auto_features.py:165-168]
- The TabPFN regressor itself accepts NaN in features; the target is never NaN in a fit. [verified:
  upstream assert, feature_transformer.py:73-76; PriorLabs/TabPFN README FAQ "Can TabPFN handle missing values?"]

Quantiles
- The adapter calls ``TabPFNRegressor.predict(..., output_type="main", quantiles=q)`` and reads
  ``raw["quantiles"][i]`` for the i-th requested level. [verified: worker/model_adapters/tabpfn_adapter.py:48-52,
  :69-82]
- Any level in [0, 1] is accepted (``0 <= q <= 1`` real, default 0.1..0.9), taken from TabPFN's predicted bar
  distribution. [verified: PriorLabs/TabPFN src/tabpfn/regressor.py, ``predict`` quantile check; predictor.py:173-180]
  So ``native_levels`` is the 99-level grid 0.01..0.99. Tail quality at 0.01 / 0.99 (the bar distribution's outer
  borders bound the support): [to verify] on a run.

Two-sided (retrospective) use
- Feasible: the regressor is a plain row-wise in-context learner and nothing in the features is causal, so
  post-gap recorded steps can be training rows. The shipped ``pipeline.predict`` cannot be used as is, because
  its future frame is appended after the context (running index = row count, not time position); this wrapper
  builds the full-window frame instead. [verified: pipeline.py:344-410, basic_features.py:15]
  How well TabPFN interpolates inside a window is an empirical question: [to verify].

Compute and install
- Local inference runs one fit+predict per series, sequentially per GPU worker, with a fresh ``TabPFNRegressor``
  each time; it warns that CPU is slow. [verified: worker/model_adapters/base.py:96-135,
  worker/parallel_workers/gpu_worker.py:139-147, predictor.py:34-51] Cost per window on a T4: [to verify].
- Constructing the pipeline downloads the checkpoint if it is not in the cache (so ``TabPFNTS(...)`` needs
  internet and a licence token). [verified: worker/model_adapters/tabpfn_adapter.py:96-125]
- ``compile=False`` is passed: the upstream default enables torch.compile per process (~1 min) and this wrapper
  builds a new regressor per window. Telemetry is switched off (``TABPFN_DISABLE_TELEMETRY=1``, set before import).
- Kaggle: ``pip install tabpfn-time-series==1.4.0`` pulls ``tabpfn>=9.2.0``, ``tabpfn-client``, ``gluonts``,
  ``statsmodels``, ``datasets>=4``, ``fev>=0.8.0``. [verified: PyPI JSON requires_dist]; whether it replaces
  Kaggle's torch / numpy: [to verify]; the PyPI 1.4.0 metadata says ``tabpfn-client>=0.5.3`` while the repo's main
  branch says ``>=0.11.1``: [to verify].

Test seam: ``inference_routine`` and ``feature_generators`` can be injected, in which case the package is not
imported (the unit tests do this; no weights are touched).
"""

from __future__ import annotations

import os

import numpy as np

from .base import Forecaster, select_levels

_LEVELS = tuple(np.round(np.arange(0.01, 1.0, 0.01), 2))


class TabPFNTS(Forecaster):
    name = "tabpfn-ts"
    missing_path = (
        "NaN-target rows dropped from the regression table (training rows = recorded steps; features at their true "
        "time positions); two-sided: post-gap recorded steps are also training rows"
    )
    native_levels = _LEVELS
    supports_loc_scale = False
    supports_retrospective = True

    def __init__(
        self,
        device: str = "cuda",
        freq: str = "h",
        start: str = "2000-01-01",
        time_aligned: bool = True,
        tabpfn_model_version: str | None = None,
        min_recorded: int = 2,
        inference_routine=None,
        feature_generators=None,
        **_,
    ):
        self.device = device
        self.freq = freq
        self.start = start
        self.time_aligned = bool(time_aligned)
        self.tabpfn_model_version = tabpfn_model_version
        self.min_recorded = int(min_recorded)
        self._pipeline = None
        if inference_routine is None or feature_generators is None:
            os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")  # must be set before tabpfn is imported
            from tabpfn_time_series import TabPFNMode, TabPFNTSPipeline  # lazy: Kaggle GPU sessions only

            # 1.4.0 takes the checkpoint through ``tabpfn_model_config["model_path"]`` (absent -> the package's
            # default TABPFN_MODEL_VERSION); it has no ``tabpfn_model_version`` argument [verified: wheel 1.4.0,
            # pipeline.py:245-255, defaults.py:8-14; R019 TabPFN smoke TypeError, 2026-12-26]
            config = {} if tabpfn_model_version is None else {"model_path": tabpfn_model_version}
            self._pipeline = TabPFNTSPipeline(
                tabpfn_mode=TabPFNMode.LOCAL,
                tabpfn_output_selection="median",
                tabpfn_model_config=config,
                compile=False,
            )
            if inference_routine is None:
                inference_routine = self._pipeline.predictor.inference_routine
            if feature_generators is None:
                feature_generators = self._pipeline.feature_transformer.feature_generators
        self._infer = inference_routine
        self._generators = list(feature_generators)

    def describe(self) -> dict:
        d = super().describe()
        d["config"] = {"freq": self.freq, "start": self.start, "time_aligned": self.time_aligned,
                       "tabpfn_model_version": self.tabpfn_model_version, "min_recorded": self.min_recorded}
        return d

    # -- data shaping -------------------------------------------------------------------------------------
    def _featurize(self, x: np.ndarray, is_test: np.ndarray, keep: np.ndarray):
        """One frame for a batch of windows -> (X (rows, F), y (rows,), is_test (rows,), per-window row slices).

        x (n, T) with NaN where not recorded (and at the test steps); is_test (n, T) marks the rows to predict;
        keep (n, T) marks the rows put in the frame. Timestamps are the same regular index for every window (the
        interface carries none): calendar features are synthetic, ``freq`` / ``start`` set them.
        """
        import pandas as pd

        n, total = x.shape
        stamps = pd.date_range(self.start, periods=total, freq=self.freq)
        ids = np.repeat(np.arange(n), keep.sum(1))
        ts = np.concatenate([stamps[keep[i]] for i in range(n)]) if n else stamps[:0]
        index = pd.MultiIndex.from_arrays([ids, pd.DatetimeIndex(ts)], names=["item_id", "timestamp"])
        df = pd.DataFrame({"target": x[keep], "_is_train": ~is_test[keep]}, index=index)
        for gen in self._generators:
            df = gen(df)
        generated = [c for c in df.columns if c not in ("target", "_is_train") and df[c].dtype == np.float64]
        if generated:
            df = df.astype({c: np.float32 for c in generated})  # as upstream's FeatureTransformer does
        feats = df.drop(columns=["target", "_is_train"]).to_numpy()
        counts = keep.sum(1)
        bounds = np.concatenate([[0], np.cumsum(counts)])
        return feats, df["target"].to_numpy(dtype=float), is_test[keep], bounds

    def _fill(self, x: np.ndarray, is_test: np.ndarray, qs: list, keep: np.ndarray, batch_size) -> np.ndarray:
        """Predict ``qs`` at every ``is_test`` step of every row of x; (N, T, K), NaN elsewhere and for rows with
        fewer than ``min_recorded`` recorded steps."""
        n_win, total = x.shape
        out = np.full((n_win, total, len(qs)), np.nan, dtype=np.float32)
        recorded = np.isfinite(x) & ~is_test
        usable = np.flatnonzero((recorded.sum(1) >= self.min_recorded) & is_test.any(1))
        step = int(batch_size) if batch_size else 32
        for lo in range(0, len(usable), step):
            rows = usable[lo : lo + step]
            xb = np.where(recorded[rows], x[rows], np.nan)
            feats, y, test_flag, bounds = self._featurize(xb, is_test[rows], keep[rows])
            positions = [np.flatnonzero(keep[r]) for r in rows]
            for j, r in enumerate(rows):
                sl = slice(bounds[j], bounds[j + 1])
                f, yy, te = feats[sl], y[sl], test_flag[sl]
                train = ~te & np.isfinite(yy)  # unrecorded steps kept in the frame (time_aligned) are not training rows
                res = self._infer(f[train], yy[train], f[te], quantiles=qs)
                preds = np.stack([np.asarray(res[q], dtype=float).reshape(-1) for q in qs], axis=-1)
                out[r, positions[j][te]] = preds.astype(np.float32)
        return out

    # -- interface ----------------------------------------------------------------------------------------
    @staticmethod
    def _levels(taus) -> list:
        select_levels(np.zeros(len(_LEVELS)), _LEVELS, taus)  # refuse levels off the native grid
        return [float(t) for t in taus]

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        if loc_scale is not None:
            raise NotImplementedError("tabpfn-ts has no (loc, scale) normaliser; the oracle hook does not apply")
        qs = self._levels(taus)
        ctx = np.asarray(contexts, dtype=np.float64)
        if ctx.ndim != 2:
            raise ValueError(f"contexts must be (N, L), got shape {ctx.shape}")
        ctx = np.where(np.isfinite(ctx), ctx, np.nan)
        n_win, length = ctx.shape
        x = np.concatenate([ctx, np.full((n_win, H), np.nan)], axis=1)
        is_test = np.zeros(x.shape, dtype=bool)
        is_test[:, length:] = True
        keep = np.ones(x.shape, dtype=bool) if self.time_aligned else (np.isfinite(x) | is_test)
        return self._fill(x, is_test, qs, keep, batch_size)[:, length:]

    def impute_quantiles(self, windows, taus, batch_size=None):
        qs = self._levels(taus)
        w = np.asarray(windows, dtype=np.float64)
        if w.ndim != 2:
            raise ValueError(f"windows must be (N, W), got shape {w.shape}")
        w = np.where(np.isfinite(w), w, np.nan)
        rec = np.isfinite(w)
        is_test = ~rec
        keep = np.ones(w.shape, dtype=bool)  # post-gap steps stay in the table: positions must be true positions
        out = self._fill(w, is_test, qs, keep, batch_size)
        out = np.where(rec[..., None], w[..., None].astype(np.float32), out)  # recorded steps echo, zero spread
        out[~rec.any(1)] = np.nan
        return out
