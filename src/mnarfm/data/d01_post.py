"""H13 / Q18: D1's post-release period (2025-11 → 2026-10) as its own dataset (V2 S0, 2026-12-15).

The main D1 build already holds this period (``split_index["post_release"]``, USGS Water Data API, after every core
model's release). It is cut out into its own file so that its masks are made and calibrated on the holdout itself,
with their own ids, never mixed with the test-span masks of ``d01_camelsh``. Nolichucky 03465500 has no post-release
truth (RATINGDEV, plan.md §9.1): its series is all NaN here and it is reported, not dropped, so entity indices match.
"""

import json
from pathlib import Path

from .. import io

NAME = "d01_camelsh_post"


def build(raw_dir):
    from . import ensure

    raw_dir = Path(raw_dir)
    src = raw_dir.parents[1] / "processed" / "v2" / "d01_camelsh.parquet"
    ensure(src)
    meta = json.loads(src.with_suffix(".json").read_text(encoding="utf-8"))
    lo, hi = meta["split_index"]["post_release"]
    ys = [y[lo:hi] for y in io.load_series(src)]
    n = hi - lo
    import numpy as np

    empty = [meta["entities"][e] for e, y in enumerate(ys) if not np.isfinite(y).any()]
    out = {"name": NAME, "entities": meta["entities"], "freq": meta.get("freq"), "time_zone": meta.get("time_zone"),
           "stamp": meta.get("stamp"), "units": meta.get("units"), "holdout_of": "d01_camelsh",
           "source_values_sha256": meta["values_sha256"], "source_index": [lo, hi],
           "split_index": {"holdout": [0, n]}, "entities_without_data": empty,
           "period_note": "D1 post-release (USGS provisional data as of the D1 V2 build); masks calibrated here",
           "licence": meta.get("licence"), "source": meta.get("source")}
    return ys, out
