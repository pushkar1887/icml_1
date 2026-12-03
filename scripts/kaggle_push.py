"""Push a Kaggle script kernel that runs one units file (plan.md §12.5–§12.7).

    python scripts/kaggle_push.py --account A1 --units units/R001_chronos2.json --extra chronos [--dry-run]

Credentials are never printed or written to the repo:
- A1–A3 (JSON keys): the kaggle CLI reads its own config. Locally, set KAGGLE_CONFIG_DIR to a folder
  holding that account's kaggle.json; on GitHub Actions, KAGGLE_USERNAME / KAGGLE_KEY come from secrets.
- A4–A6 (KGAT tokens): kagglesdk's Bearer client reads KAGGLE_API_TOKEN from the environment. Locally,
  ``--token-file`` loads it into this process's environment only.
The account username comes from KAGGLE_USERNAME_<A> (Actions) or configs/kaggle_accounts.local.yaml.

Neither the CLI nor kagglesdk 1.7.4.5 can choose the accelerator; ``enable_gpu`` gives Kaggle's default
GPU. The runner uses whatever is visible (2×T4 -> two workers). [S0 check: which GPU an API push gets]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/pushkar1887/icml_1"


def username(account: str) -> str:
    env = os.environ.get(f"KAGGLE_USERNAME_{account}")
    if env:
        return env
    local = ROOT / "configs" / "kaggle_accounts.local.yaml"
    return yaml.safe_load(local.read_text())[account]["username"]


def auth_kind(account: str) -> str:
    return "json" if account in {"A1", "A2", "A3"} else "kgat"


def render(units: str, extra: str, commit: str) -> str:
    tpl = (ROOT / "notebooks" / "kaggle" / "launcher_template.py").read_text()
    return tpl.replace("{repo}", REPO).replace("{commit}", commit).replace("{units}", units).replace("{extra}", extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--account", required=True, choices=[f"A{i}" for i in range(1, 7)])
    ap.add_argument("--units", required=True, help="path relative to the repo root; must be committed and pushed")
    ap.add_argument("--extra", required=True, help="pip extra of the model family, e.g. chronos, tirex")
    ap.add_argument("--commit", default=None, help="defaults to the local HEAD (must be pushed)")
    ap.add_argument("--token-file", default=None, help="A4–A6 only: file holding the KGAT token")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    commit = a.commit or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                        text=True, check=True).stdout.strip()
    user = username(a.account)
    stem = Path(a.units).stem.lower().replace("_", "-")
    slug = f"mnarfm-{stem}"[:50]
    text = render(a.units, a.extra, commit)
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}
    if a.dry_run:
        print(json.dumps(meta, indent=1))
        print(text)
        return

    if auth_kind(a.account) == "json":
        with tempfile.TemporaryDirectory() as d:
            Path(d, "run.py").write_text(text)
            Path(d, "kernel-metadata.json").write_text(json.dumps(meta))
            subprocess.run(["kaggle", "kernels", "push", "-p", d], check=True)
    else:
        if a.token_file:
            os.environ["KAGGLE_API_TOKEN"] = Path(a.token_file).read_text().strip()
        if not os.environ.get("KAGGLE_API_TOKEN"):
            sys.exit("KAGGLE_API_TOKEN is not set")
        from kagglesdk import KaggleClient
        from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest

        req = ApiSaveKernelRequest()
        req.slug = f"{user}/{slug}"
        req.new_title = slug
        req.text = text
        req.language = "python"
        req.kernel_type = "script"
        req.is_private = True
        req.enable_gpu = True
        req.enable_internet = True
        resp = KaggleClient().kernels.kernels_api_client.save_kernel(req)
        err = getattr(resp, "error", None)
        if err:
            sys.exit(f"push failed: {err}")
        print("pushed", getattr(resp, "url", ""), "version", getattr(resp, "version_number", ""))
    print(f"kernel {user}/{slug} at commit {commit[:8]}")


if __name__ == "__main__":
    main()
