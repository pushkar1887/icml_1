"""Watch Kaggle kernels quietly until every one has finished (plan.md §12.7).

    python scripts/kaggle_watch.py --cred-file-pattern "D:/a{n}.txt" \
        A1=units/v2/R021_s1_chronos2.json A2=units/v2/R021_s1_tirex.json

Each argument is ACCOUNT=UNITS, the same pair `kaggle_ops.py push` was given (add --smoke-only for smoke kernels).
The watcher asks Kaggle for each kernel's status every --every seconds and prints nothing while kernels are queued
or running. It prints one line when a kernel reaches a final state (COMPLETE, ERROR or cancelled) and exits when all
have, so a background run of it is a single "done" signal. A queued kernel is left alone (Pushkar, 2026-12-23: keep
the check silent, even if it stays queued). Usernames and credentials are never printed.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_ops as ops  # noqa: E402

FINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}


def status(account: str, cred_file: str | None, units: str, smoke_only: bool, agg: bool = False) -> tuple[str, str]:
    """(status name, failure message) of one kernel's latest version."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

    req = ApiGetKernelSessionStatusRequest()
    req.user_name = ops.username(account)
    req.kernel_slug = units[5:] if units.startswith("slug:") else ops.slug_for(units, smoke_only, agg)
    r = ops.client(account, cred_file).kernels.kernels_api_client.get_kernel_session_status(req)
    return r.status.name, r.failure_message or ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("kernels", nargs="+", help="ACCOUNT=UNITS (A1=units/v2/R021_s1_chronos2.json) or ACCOUNT=slug:<kernel slug>")
    ap.add_argument("--cred-file-pattern", default=None, help='credential file per account, e.g. "D:/a{n}.txt"')
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--agg", action="store_true", help="the aggregation (slim) kernels of these units")
    ap.add_argument("--every", type=int, default=300, help="seconds between checks")
    ap.add_argument("--max-hours", type=float, default=12.0, help="give up (and say so) after this long")
    a = ap.parse_args(argv)

    todo = {}
    for item in a.kernels:
        account, units = item.split("=", 1)
        cred = a.cred_file_pattern.format(n=account[1:]) if a.cred_file_pattern else None
        slug = units[5:] if units.startswith("slug:") else ops.slug_for(units, a.smoke_only, a.agg)
        todo[f"{account}/{slug}"] = (account, cred, units)

    stop = time.time() + a.max_hours * 3600
    failures = {k: 0 for k in todo}
    while todo and time.time() < stop:
        for name, (account, cred, units) in list(todo.items()):
            try:
                st, why = status(account, cred, units, a.smoke_only, a.agg)
                failures[name] = 0
            except Exception as exc:  # a network blip: try again next round, report only if it keeps failing
                failures[name] += 1
                if failures[name] == 5:
                    print(f"{name}: status check failing ({type(exc).__name__}), still trying", flush=True)
                continue
            if st in FINAL:
                print(f"{datetime.now():%H:%M} {name}: {st}{' - ' + why if why else ''}", flush=True)
                del todo[name]
        if todo:
            time.sleep(a.every)
    if todo:
        print(f"gave up after {a.max_hours} h; not finished: {', '.join(todo)}", flush=True)
        return 1
    print("all kernels finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
