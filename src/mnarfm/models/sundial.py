"""Sundial (THUML, ICML 2025) wrapper (plan.md §8.1, §5.5).

Upstream = HF remote code of ``thuml/sundial-base-128m`` at commit
``3212e42564493f520593e5414af4367fc4b49226`` (files cited below as ``hf:<file>:<line>``; read from
https://huggingface.co/thuml/sundial-base-128m/tree/3212e42564493f520593e5414af4367fc4b49226).
The GitHub repo ``thuml/Sundial`` holds no model code, only the README and a notebook.

Missing path [verified in code]: the generation code has no NaN handling, so we feed a linearly
interpolated context (``mnarfm.tasks.interp_fill``: ``np.interp`` over recorded points, constant
extension at both edges; an all-NaN row becomes zeros). The network sees no missingness mask: the
patch embedding concatenates an all-ones mask to every patch (``hf:modeling_sundial.py:42,53``; it is
only zero for left-padding when L is not a multiple of 16). Interpolated points are therefore
indistinguishable from recorded ones (class "interpolated-moment", plan.md §5.5).

Normaliser [verified in code]: RevIN lives outside the network, in ``TSGenerationMixin.generate``:
``means = inputs.mean(-1)``, ``stdev = inputs.std(-1, unbiased=False) + 1e-5`` over the whole context,
``(x - means) / stdev`` before and ``out * stdev + means`` after (``hf:ts_generation_mixin.py:30-33,35-38``).
The in-network ``revin`` flag defaults to False and ``generate`` never forwards it
(``hf:modeling_sundial.py:428,511,570``; the in-network variant would use a different rule,
``stdev > 1e-2 else 1``, ``:438-442``). Because the normalisation is not inside the network, the H4
oracle hook is exact and needs no patching: we apply our own (loc, scale) and call the model with
RevIN off. ``own_loc_scale`` returns (mean, std + 1e-5) of the interpolated context, which is what
upstream computes.

Sampling [verified in code]: Sundial is generative. ``flow_loss.sample`` repeats the condition
``num_samples`` times, draws ``noise = torch.randn(B * S, 720)`` on the **CPU** default generator and
moves it to the device (``hf:flow_loss.py:41-43``), then integrates 50 Euler flow-matching steps
(``:44-49``) and returns (B, S, 720), sliced to the first H steps (``hf:modeling_sundial.py:492-495``).
Quantiles are the empirical quantiles of ``num_samples = 100`` sample paths, linear interpolation
between order statistics (same rule as ``torch.quantile``, which the upstream notebook uses,
``third_party/Sundial/examples/quickstart_zero_shot_generation.ipynb``). They never cross.

Determinism: the only random draw in inference is that CPU ``randn`` (dropout is off in eval mode; no
other ``rand*`` call in ``flow_loss.py``/``modeling_sundial.py``). We seed the CPU generator with a fixed
seed and restore the caller's RNG state afterwards, so the draws are reproducible and identical across GPUs.
**Batch independence (V2 S0, R019, 2026-12-22):** upstream lays the noise out as ``z.repeat(S, 1)``, so window b
gets rows b, b + B, b + 2B, ... (``hf:flow_loss.py:41-42``, read at the pinned revision) and its draw depended on
(N, batch_size, position) — the R019 smoke's ``batch_order`` check moved forecasts by 0.70 window-sd. Now every
window receives the **same** S base noise vectors (one CPU ``randn(S, 720)`` from ``seed``), substituted for
upstream's draw: a window's forecast no longer depends on its batch-mates, batch size or position; f(a + b x) and
f(x) share noise exactly (L6); and every arm of a window (B0 / B4 / M0 / C / OS) uses common random numbers. The
price: Monte Carlo error is shared across windows (a common offset that largely cancels in paired arm differences).

Generation path: we call ``model.forward`` directly with ``num_samples=S, max_output_length=H`` instead of
``model.generate``. For H <= 720 (one output token) this is the same computation as ``generate``
(``hf:ts_generation_mixin.py:139-145,149,238`` calls ``self(...)`` once with the same arguments and returns
``logits[:, :, :H]``) and it avoids the ``_greedy_search`` override, which transformers >= 4.41 never calls
(see the install note in ``Sundial.describe``).

Normalisation is done here in float64 (loc, scale, z-scores, de-normalisation) and only the z-scored
context is cast to fp32 for the network. Upstream does the same arithmetic in fp32, so results agree to
~1e-7 relative but are not bit-identical to ``generate``; the float64 path makes law L6 hold to the
upstream epsilon (below) rather than to fp32 rounding. Residual L6 deviation: the ``+ 1e-5`` in the scale
is not affine-equivariant, giving ~ 5e-6 * |z_out| / s_i in units of 2 s_i (negligible unless s_i < ~0.1).
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .base import Forecaster, select_levels, set_deterministic

_EPS = 1e-5  # hf:ts_generation_mixin.py:32
_MAX_H = 720  # config.output_token_lens = [720] (hf config.json); one output token


class Sundial(Forecaster):
    name = "sundial"
    model_id = "thuml/sundial-base-128m"
    revision = "3212e42564493f520593e5414af4367fc4b49226"  # commit read for this wrapper; pins remote code
    missing_path = (
        "NaN -> linear interpolation (tasks.interp_fill, constant edge extension) before the model; "
        "mask-blind (patch mask all ones); RevIN mean/std (population, +1e-5) over the whole interpolated context"
    )
    native_levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    supports_loc_scale = True

    def __init__(self, device: str = "cuda", model_id: str | None = None, batch_size: int = 128,
                 num_samples: int = 100, seed: int = 0, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        set_deterministic(torch)
        self.batch_size = batch_size
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.device = torch.device(device)
        rev = revision if revision is not None else (self.revision if model_id is None else None)
        self._repo = model_id or self.model_id
        self.model = AutoModelForCausalLM.from_pretrained(self._repo, revision=rev, trust_remote_code=True)
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval()
        cfg = self.model.config
        if tuple(cfg.output_token_lens) != (_MAX_H,):
            raise RuntimeError(f"unexpected Sundial output_token_lens {cfg.output_token_lens}")
        self._revision = rev

    # ---------------------------------------------------------------- missing path and normaliser
    @staticmethod
    def _interp(contexts) -> np.ndarray:
        from ..tasks import interp_fill  # lazy: tasks pulls pandas and the data layer

        x = np.asarray(contexts, np.float64)
        if x.ndim != 2:
            raise ValueError(f"contexts must be (N, L), got {x.shape}")
        return np.stack([interp_fill(r) for r in x]) if len(x) else x.copy()

    @staticmethod
    def _stats(x: np.ndarray) -> np.ndarray:
        """Upstream RevIN statistics of the (already interpolated) context: (N, 2) = (mean, std + 1e-5)."""
        return np.stack([x.mean(axis=-1), x.std(axis=-1) + _EPS], axis=-1)  # np.std is population (ddof=0)

    def own_loc_scale(self, contexts) -> np.ndarray:
        return self._stats(self._interp(contexts))

    @contextmanager
    def _oracle(self, loc_scale, n: int):
        """H4 hook. RevIN is outside the network (see module docstring), so no model patch is needed:
        yield the supplied (loc, scale) after checking alignment with the batch, or None for the model's own."""
        if loc_scale is None:
            yield None
            return
        ls = np.asarray(loc_scale, np.float64)
        if ls.shape != (n, 2):
            raise RuntimeError(f"oracle loc_scale {ls.shape} is not aligned with the {n} contexts")
        if not np.isfinite(ls).all() or (ls[:, 1] <= 0).any():
            raise ValueError("oracle loc_scale must be finite with scale > 0")
        yield ls

    # ---------------------------------------------------------------- sampling
    @contextmanager
    def _shared_noise(self, B: int):
        """Replace upstream's ``torch.randn(B * S, C)`` (rows laid out as ``z.repeat(S, 1)``) by the same S base
        vectors for every window, drawn from ``self.seed``; every other ``randn`` call passes through."""
        torch, S = self.torch, self.num_samples
        original = torch.randn

        def randn(*args, **kwargs):
            if not kwargs and len(args) == 2 and all(isinstance(a, int) for a in args) and args[0] == B * S:
                g = torch.Generator().manual_seed(self.seed)
                base = original(S, args[1], generator=g)  # (S, C)
                return base.unsqueeze(1).expand(S, B, args[1]).reshape(S * B, args[1]).clone()
            return original(*args, **kwargs)

        torch.randn = randn
        try:
            yield
        finally:
            torch.randn = original

    def _sample(self, z: np.ndarray, H: int) -> np.ndarray:
        """z: (B, L) float32 z-scored contexts -> (B, S, H) float64 samples in z-score units."""
        torch = self.torch
        with self._shared_noise(len(z)):
            out = self.model(
                input_ids=torch.from_numpy(z).to(self.device), revin=False, use_cache=False, return_dict=True,
                max_output_length=H, num_samples=self.num_samples,
            )
        s = out.logits
        if tuple(s.shape) != (len(z), self.num_samples, H):
            raise RuntimeError(f"unexpected Sundial output shape {tuple(s.shape)}")
        return s.double().cpu().numpy()

    def predict_quantiles(self, contexts, H, taus, loc_scale=None, batch_size=None):
        if not 1 <= H <= _MAX_H:
            raise ValueError(f"H={H} outside 1..{_MAX_H} (single output token)")
        bs = batch_size or self.batch_size
        torch = self.torch
        x = self._interp(contexts)
        n = len(x)
        levels = np.asarray(self.native_levels, np.float64)
        if n == 0:
            return select_levels(np.zeros((0, H, len(levels)), np.float32), self.native_levels, taus)
        out = []
        with self._oracle(loc_scale, n) as ls, torch.no_grad(), torch.random.fork_rng(devices=[]):
            if ls is None:
                ls = self._stats(x)
            loc, scale = ls[:, 0:1], ls[:, 1:2]
            z = ((x - loc) / scale).astype(np.float32)
            torch.manual_seed(self.seed)  # CPU generator: the only RNG consumed (hf:flow_loss.py:42)
            for i in range(0, n, bs):
                s = self._sample(z[i : i + bs], H)  # (B, S, H) z-score units
                y = s * scale[i : i + bs, :, None] + loc[i : i + bs, :, None]
                q = np.quantile(y, levels, axis=1, method="linear")  # (K, B, H)
                out.append(np.moveaxis(q, 0, -1).astype(np.float32))  # (B, H, K)
        return select_levels(np.concatenate(out), self.native_levels, taus)

    def describe(self) -> dict:
        d = super().describe()
        try:
            import transformers

            tv = transformers.__version__
        except ImportError:
            tv = None
        d.update({
            "num_samples": self.num_samples, "seed": self.seed, "quantile_method": "np.quantile linear over samples",
            "repo": getattr(self, "_repo", None), "revision": getattr(self, "_revision", None),
            "transformers": tv,
            "note": "needs transformers==4.40.1 (model card); remote ts_generation_mixin overrides _greedy_search, "
                    "which transformers >= 4.41 no longer calls. This wrapper calls forward() directly.",
        })
        return d
