"""Kaggle operations for all six accounts through one client (plan.md §12.5–§12.7).

    python scripts/kaggle_ops.py push   --account A1 --units units/v1/R001_S2_probe_chronos2.json --extra chronos
    python scripts/kaggle_ops.py status --account A1 --units units/v1/R001_S2_probe_chronos2.json
    python scripts/kaggle_ops.py pull   --account A1 --units units/v1/R001_S2_probe_chronos2.json --dest <dir>
    python scripts/kaggle_ops.py quota  --account A1
    python scripts/kaggle_ops.py aggregate --account A1 --units units/v1/R010_S3_b1_chronos2.json   (CPU, no GPU quota)
    python scripts/kaggle_ops.py pull   --account A1 --units units/v1/R010_S3_b1_chronos2.json --agg --dest <dir>
    python scripts/kaggle_ops.py pool   --account A4 --units u_p1.json,u_p2.json --slims p1/slim.parquet,p2/slim.parquet
    python scripts/kaggle_ops.py pull   --account A4 --units u_p1.json --pool --dest <dir>

One path for every account: ``kagglesdk >= 0.1.28`` (``KaggleClient``), whose ``ApiSaveKernelRequest``
has ``machine_shape``. "NvidiaTeslaT4" is Kaggle's "GPU T4 x2" (two GPUs; the runner starts one worker
per GPU). The kaggle CLI 1.7.4.5 has no accelerator field, so it is not used.

Credentials are read inside this process and never printed or written to the repo:
- A1–A3 (classic JSON key): env KAGGLE_USERNAME + KAGGLE_KEY (Actions secrets), or ``--cred-file`` =
  that account's kaggle.json, or ``cred_file`` in configs/kaggle_accounts.local.yaml (git-ignored).
- A4–A6 (KGAT token): env KAGGLE_API_TOKEN (Actions secret), or ``--cred-file`` / ``cred_file`` = a
  text file holding the token.
The username comes from KAGGLE_USERNAME_<A> (Actions) or configs/kaggle_accounts.local.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/pushkar1887/icml_1"
LOCAL = ROOT / "configs" / "kaggle_accounts.local.yaml"
MACHINES = ("NvidiaTeslaT4", "NvidiaTeslaP100")


def _local(account: str) -> dict:
    return (yaml.safe_load(LOCAL.read_text()) or {}).get(account, {}) if LOCAL.exists() else {}


def username(account: str) -> str:
    return os.environ.get(f"KAGGLE_USERNAME_{account}") or _local(account)["username"]


def auth_kind(account: str, path: str | None = None) -> str:
    """'json' for a legacy kaggle.json (username + key), 'kgat' for an API token. Decided from the credential file
    itself (2026-12-22: Pushkar replaced the tokens; any account may now hold either kind); without a file, A1–A3 are
    legacy and A4–A6 tokens as before. The file content is never printed."""
    if path and Path(path).is_file():
        text = Path(path).read_text(encoding="utf-8").strip()
        if text.startswith("{"):
            try:
                key = json.loads(text)
            except json.JSONDecodeError:
                return "kgat"
            return "json" if {"username", "key"} <= set(key) else "kgat"
        return "kgat"
    return "json" if account in {"A1", "A2", "A3"} else "kgat"


def _token_text(path: str) -> str:
    """An API token from its file: a bare token, or a JSON file holding it under "key" / "token" / "api_token"."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        key = json.loads(text)
        for k in ("api_token", "token", "key"):
            if key.get(k):
                return str(key[k]).strip()
    return text


def client(account: str, cred_file: str | None = None):
    """A KaggleClient authenticated as ``account``. Nothing secret is printed."""
    from kagglesdk import KaggleClient

    path = cred_file or _local(account).get("cred_file")
    if auth_kind(account, path) == "json":
        # KaggleHttpClient prefers any KAGGLE_API_TOKEN over basic auth, so it must not leak in here
        os.environ.pop("KAGGLE_API_TOKEN", None)
        if path:
            key = json.loads(Path(path).read_text())
            return KaggleClient(username=key["username"], password=key["key"])
        if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
            return KaggleClient(username=os.environ["KAGGLE_USERNAME"], password=os.environ["KAGGLE_KEY"])
        sys.exit(f"{account}: no JSON key (set KAGGLE_USERNAME/KAGGLE_KEY or --cred-file)")
    token = _token_text(path) if path else os.environ.get("KAGGLE_API_TOKEN")
    if not token:
        sys.exit(f"{account}: no KGAT token (set KAGGLE_API_TOKEN or --cred-file)")
    return KaggleClient(api_token=token)


def slug_for(units: str, smoke_only: bool = False, agg: bool = False, pool: bool = False) -> str:
    stem = Path(units).stem.lower()
    if pool:  # one pooled kernel per model: drop the part suffix (R010_S3_b1_sundial_p1 -> ..._sundial)
        stem = re.sub(r"_p\d+$", "", stem)
    stem = stem.replace("_", "-").replace(".", "-")  # Kaggle turns dots into dashes (timesfm2.5 -> timesfm2-5)
    return (f"mnarfm-{'smoke-' if smoke_only else ''}{'agg-' if agg else ''}{'pool-' if pool else ''}{stem}")[:50]


def render(units: str, extra: str, commit: str, smoke: str, template: str = "launcher_template.py",
           run_id: str = "") -> str:
    tpl = (ROOT / "notebooks" / "kaggle" / template).read_text(encoding="utf-8")
    fill = {"{repo}": REPO, "{commit}": commit, "{units}": units, "{extra}": extra, "{smoke}": smoke,
            "{run_id}": run_id}
    for k, v in fill.items():
        tpl = tpl.replace(k, v)
    if any(k in tpl for k in fill):
        raise ValueError("unfilled placeholder in the launcher")
    return tpl


def _head(commit: str | None) -> str:
    return commit or subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                    text=True, check=True).stdout.strip()


def cmd_push(a) -> None:
    commit, user = _head(a.commit), username(a.account)
    # --slug: push to an existing notebook, e.g. the one Pushkar attached the TabPFN-TS licence secret to (R027);
    # Kaggle secrets are attached per notebook in its editor, not through the API
    slug = a.slug or slug_for(a.units, a.smoke == "only")
    text = render(a.units, a.extra, commit, a.smoke)
    meta = {"slug": f"{user}/{slug}", "machine_shape": a.machine, "commit": commit, "smoke": a.smoke}
    if a.dry_run:
        print(json.dumps(meta, indent=1))
        print(text)
        return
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
    req.machine_shape = a.machine
    resp = client(a.account, a.cred_file).kernels.kernels_api_client.save_kernel(req)
    if getattr(resp, "error", None):
        sys.exit(f"push failed: {resp.error}")
    print(json.dumps({**meta, "url": resp.url, "version": resp.version_number}, indent=1))


def cmd_aggregate(a) -> None:
    """CPU kernel on the same account that attaches the finished run kernel of ``--units`` and aggregates it in
    place (notebooks/kaggle/aggregate_template.py); its output is tables + slim.parquet only."""
    commit, user = _head(a.commit), username(a.account)
    run_id = json.loads((ROOT / a.units).read_text(encoding="utf-8"))[0]["run_id"]
    slug, source = slug_for(a.units, agg=True), f"{user}/{slug_for(a.units)}"
    text = render(a.units, "", commit, "", template="aggregate_template.py", run_id=run_id)
    meta = {"slug": f"{user}/{slug}", "source": source, "commit": commit, "run_id": run_id}
    if a.dry_run:
        print(json.dumps(meta, indent=1))
        print(text)
        return
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest

    req = ApiSaveKernelRequest()
    req.slug = f"{user}/{slug}"
    req.new_title = slug
    req.text = text
    req.language = "python"
    req.kernel_type = "script"
    req.is_private = True
    req.enable_gpu = False
    req.enable_internet = True  # clone the repo; rebuild D8/D10 (not in git) for the OS-out arm
    req.kernel_data_sources = [source]
    resp = client(a.account, a.cred_file).kernels.kernels_api_client.save_kernel(req)
    if getattr(resp, "error", None):
        sys.exit(f"push failed: {resp.error}")
    print(json.dumps({**meta, "url": resp.url, "version": resp.version_number}, indent=1))


def _upload_dataset(api, user: str, slug: str, files: list[tuple[Path, str]]) -> None:
    """Private dataset ``user/slug`` from local files (name on Kaggle, local path); waits until it is READY."""
    import requests
    from kagglesdk.blobs.types.blob_api_service import ApiBlobType, ApiStartBlobUploadRequest
    from kagglesdk.datasets.types.dataset_api_service import (ApiCreateDatasetRequest, ApiDatasetNewFile,
                                                              ApiGetDatasetStatusRequest)

    new = []
    for path, name in files:
        b = ApiStartBlobUploadRequest()
        b.type, b.name, b.content_length = ApiBlobType.DATASET, name, path.stat().st_size
        b.last_modified_epoch_seconds = int(path.stat().st_mtime)
        r = api.blobs.blob_api_client.start_blob_upload(b)
        with open(path, "rb") as fh:
            requests.put(r.create_url, data=fh, timeout=1800).raise_for_status()
        f = ApiDatasetNewFile()
        f.token = r.token
        new.append(f)
        print(f"uploaded {name} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    c = ApiCreateDatasetRequest()
    c.owner_slug, c.slug, c.title, c.license_name, c.is_private, c.files = user, slug, slug, "unknown", True, new
    resp = api.datasets.dataset_api_client.create_dataset(c)
    if getattr(resp, "error", None):
        sys.exit(f"dataset create failed: {resp.error} (an existing dataset of that name is not overwritten)")
    s = ApiGetDatasetStatusRequest()
    s.owner_slug, s.dataset_slug = user, slug
    st = "?"
    for _ in range(60):
        try:  # a KGAT token got 403 here right after create (R010 pool); the kernel push is the real test
            st = api.datasets.dataset_api_client.get_dataset_status(s).status.name
        except Exception as e:  # noqa: BLE001
            st = f"status unavailable ({type(e).__name__})"
        if st in ("READY", "FAILED", "DELETED") or st.startswith("status unavailable"):
            break
        time.sleep(10)
    if st in ("FAILED", "DELETED"):
        sys.exit(f"dataset {user}/{slug}: {st}")
    print(f"dataset {user}/{slug}: {st}", flush=True)


def _tars(dirs: list[Path], units: list[str]):
    """One tar per slim directory, made just before its upload and deleted just after (the laptop's disk, R024)."""
    import tarfile

    tmp_dir = ROOT / "data" / "tmp" / "_pool_tars"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for d, u in zip(dirs, units):
        tar = tmp_dir / f"{Path(u).stem}.slim.tar"
        with tarfile.open(tar, "w") as tf:
            for f in sorted(d.rglob("*")):
                if f.is_file():
                    tf.add(f, arcname=str(f.relative_to(d)))
        try:
            yield tar, tar.name
        finally:
            tar.unlink(missing_ok=True)


def cmd_pool(a) -> None:
    """Pool one model's slim files from several accounts (each part's aggregation kernel output, pulled) into one
    CPU kernel on ``--account``: upload them as a private dataset, then aggregate (notebooks/kaggle/pool_template.py)."""
    units, slims = a.units.split(","), [Path(p).resolve() for p in a.slims.split(",")]
    if len(units) != len(slims):
        sys.exit("one slim file per units file")
    commit, user = _head(a.commit), username(a.account)
    run_id = json.loads((ROOT / units[0]).read_text(encoding="utf-8"))[0]["run_id"]
    v2 = all(p.is_dir() for p in slims)  # V2: slim_v2 directories of every model, pooled into one aggregate_v2 run
    if v2 and not a.config:
        sys.exit("a V2 pool needs --config (the run's config, for the window caps)")
    slug = f"mnarfm-pool-{run_id.lower().replace('_', '-')}" if v2 else slug_for(units[0], pool=True)
    dslug = slug.replace("mnarfm-pool-", "mnarfm-slim-")
    text = render(a.units, a.config or "", commit, "", template="pool_template.py", run_id=run_id)
    meta = {"slug": f"{user}/{slug}", "dataset": f"{user}/{dslug}", "commit": commit, "run_id": run_id}
    if a.dry_run:
        print(json.dumps(meta, indent=1))
        print(text)
        return
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest

    api = client(a.account, a.cred_file)
    if a.reuse_dataset:
        print(f"reusing dataset {user}/{dslug} (no upload)", flush=True)
    else:
        files = (_tars(slims, units) if v2 else
                 [(p, f"{Path(u).stem}.slim.parquet") for p, u in zip(slims, units)])
        _upload_dataset(api, user, dslug, files)
    req = ApiSaveKernelRequest()
    req.slug = f"{user}/{slug}"
    req.new_title = slug
    req.text = text
    req.language = "python"
    req.kernel_type = "script"
    req.is_private = True
    req.enable_gpu = False
    req.enable_internet = True  # clone the repo; rebuild D8/D10 (not in git) for the OS-out arm
    req.dataset_data_sources = [f"{user}/{dslug}"]
    resp = api.kernels.kernels_api_client.save_kernel(req)
    if getattr(resp, "error", None):
        sys.exit(f"push failed: {resp.error}")
    print(json.dumps({**meta, "url": resp.url, "version": resp.version_number}, indent=1))


def cmd_status(a) -> None:
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest

    req = ApiGetKernelSessionStatusRequest()
    req.user_name = username(a.account)
    req.kernel_slug = a.slug or slug_for(a.units, a.smoke_only, a.agg, a.pool)
    r = client(a.account, a.cred_file).kernels.kernels_api_client.get_kernel_session_status(req)
    print(json.dumps({"kernel": f"{req.user_name}/{req.kernel_slug}", "status": r.status.name,
                      "failure": r.failure_message or ""}))


def cmd_pull(a) -> None:
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    api = client(a.account, a.cred_file).kernels.kernels_api_client
    req = ApiListKernelSessionOutputRequest()
    req.user_name = username(a.account)
    req.kernel_slug = a.slug or slug_for(a.units, a.smoke_only, a.agg, a.pool)
    req.page_size = 200
    files, log = [], None
    while True:
        r = api.list_kernel_session_output(req)
        log = log or r.log
        files += [(f.file_name, f.url) for f in r.files
                  if not a.only or any(s in f.file_name for s in a.only.split(","))]
        if not r.next_page_token:
            break
        req.page_token = r.next_page_token

    def fetch(item):
        name, url = item
        out = dest / name
        if out.exists() and out.stat().st_size > 0:  # a re-pull resumes (R010: one 502 stopped a 1,000-file pull)
            return
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".part")
        for k in range(5):
            with requests.get(url, timeout=120, stream=True) as resp:  # streamed: slims are ~1 GB (R015)
                if resp.status_code >= 500 and k < 4:
                    time.sleep(5 * 2 ** k)
                    continue
                resp.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(1 << 22):
                        fh.write(chunk)
            break
        tmp.replace(out)

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as ex:  # one file per request; sequential pulls took ~1 s per file
        list(ex.map(fetch, files))
    if log:
        (dest / "kernel_log.json").write_text(log if isinstance(log, str) else json.dumps(log), encoding="utf-8")
    print(f"pulled {len(files)} files to {dest}")


def cmd_quota(a) -> None:
    from datetime import timedelta

    from kagglesdk import kaggle_object
    from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest

    # kagglesdk 0.1.28 parses durations as "<s>.<frac>s" only and crashes on whole seconds ("108000s")
    kaggle_object.TimeDeltaSerializer._from_dict_value = staticmethod(lambda v: timedelta(seconds=float(v.rstrip("s"))))

    r = client(a.account, a.cred_file).kernels.kernels_api_client.get_accelerator_quota_statistics(
        ApiGetAcceleratorQuotaStatisticsRequest())
    g = r.gpu_quota
    hours = lambda td: None if td is None else round(td.total_seconds() / 3600, 2)  # noqa: E731
    print(json.dumps({"account": a.account, "gpu_used_h": hours(g.time_used), "gpu_allowed_h": hours(g.total_time_allowed),
                      "refresh": str(r.quota_refresh_time)}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("push", "status", "pull", "quota", "aggregate", "pool"):
        p = sub.add_parser(name)
        p.add_argument("--account", required=True, choices=[f"A{i}" for i in range(1, 7)])
        p.add_argument("--cred-file", default=None, help="kaggle.json (A1–A3) or KGAT token file (A4–A6)")
        if name != "quota":
            p.add_argument("--units", required=True, help="units file relative to the repo root (committed, pushed)")
        if name in ("status", "pull"):
            p.add_argument("--smoke-only", action="store_true", help="the smoke-only kernel of these units")
            p.add_argument("--agg", action="store_true", help="the aggregation kernel of these units")
            p.add_argument("--pool", action="store_true", help="the pooled kernel of these (part) units")
            p.add_argument("--slug", default=None, help="kernel slug, overriding the one derived from --units (V2 pool)")
    sub.choices["push"].add_argument("--extra", required=True, help="pip extra of the model family (chronos, tirex)")
    sub.choices["push"].add_argument("--commit", default=None, help="defaults to local HEAD (must be pushed)")
    sub.choices["push"].add_argument("--machine", default="NvidiaTeslaT4", choices=MACHINES)
    sub.choices["push"].add_argument("--smoke", default="first", choices=["first", "only", "skip"],
                                     help="run scripts/smoke_model.py before the units, instead of them, or not")
    sub.choices["push"].add_argument("--dry-run", action="store_true")
    sub.choices["push"].add_argument("--slug", default=None, help="push to this existing kernel slug (its secrets stay attached)")
    sub.choices["aggregate"].add_argument("--commit", default=None, help="defaults to local HEAD (must be pushed)")
    sub.choices["aggregate"].add_argument("--dry-run", action="store_true")
    sub.choices["pool"].add_argument("--slims", required=True, help="comma-separated slim.parquet, one per units file")
    sub.choices["pool"].add_argument("--config", default=None, help="V2: the run's config (window caps)")
    sub.choices["pool"].add_argument("--commit", default=None, help="defaults to local HEAD (must be pushed)")
    sub.choices["pool"].add_argument("--dry-run", action="store_true")
    sub.choices["pool"].add_argument("--reuse-dataset", action="store_true", help="the slim dataset exists: push only")
    sub.choices["pull"].add_argument("--dest", required=True)
    sub.choices["pull"].add_argument("--only", default=None, help="comma-separated substrings of files to keep")
    a = ap.parse_args()
    {"push": cmd_push, "status": cmd_status, "pull": cmd_pull, "quota": cmd_quota, "aggregate": cmd_aggregate,
     "pool": cmd_pool}[a.cmd](a)


if __name__ == "__main__":
    main()
