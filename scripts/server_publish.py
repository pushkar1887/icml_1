"""Publish one lab-server batch of an S3 run (plan.md §12.4, §19 2026-12-31): three destinations by size.

    raw runner outputs  -> Google Drive, by rclone (scope drive.file), checked by hash after upload
    slims (per model)   -> GitHub Release ``slims-<run>-<batch>`` (public, up to 2 GB per file)
    records             -> git branch ``server-results``, only under ``results/v2/server/<run>/<batch>/``
                           (manifest with each slim's sha256 and rows, the raw md5 list, runner logs, env.txt)

On the server (the code checkout stays on ``main`` and only pulls; records go through a second worktree):

    python scripts/server_publish.py setup                       # once: worktree, token and rclone checks
    python scripts/server_publish.py publish --run-id R030 --batch s0-g2 --out-dir ../runs/R030/g2 \
        --raw-remote gdrive:MNAR_IC/raw

On the laptop or GitHub Actions (public downloads, no token):

    python scripts/server_publish.py fetch --run-id R030 --batch s0-g2 --dest D:/icml/data/tmp/R030
    python scripts/server_publish.py check-branch --base origin/main   # CI on server-results

Every step can be rerun: rclone skips files already uploaded, assets already in the Release with the same size are
skipped, and the records commit is replaced in place. The GitHub token is read from a file outside the repo
(``MNARFM_GH_TOKEN_FILE``, default ``<repo>/../secrets/gh_token``, mode 600) and is never printed or put in argv.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent  # MNAR_IC on the lab server
REPO = "pushkar1887/icml_1"
BRANCH = "server-results"
FOLDER = "results/v2/server"
GIT_LIMIT = 45 * 1024 * 1024  # below the repo's 50 MB rule (tests/test_repo_rules.py)
ASSET_LIMIT = 1_900_000_000  # GitHub: < 2 GiB per Release asset
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


# ---------------------------------------------------------------- small pure helpers (tested)

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def asset_name(rel: str) -> str:
    """``slim_tfc_D1/part-slim-chronos2.parquet`` -> ``slim_tfc_D1__part-slim-chronos2.parquet`` (assets are flat)."""
    d, f = rel.split("/")
    assert "__" not in d and "__" not in f, rel
    return f"{d}__{f}"


def asset_rel(name: str) -> str:
    d, f = name.split("__", 1)
    return f"{d}/{f}"


def tag(run_id: str, batch: str) -> str:
    return f"slims-{run_id}-{batch}"


def bad_paths(changed: list[tuple[str, int]]) -> list[str]:
    """Paths (with sizes; -1 = deleted) that the server branch may not touch: anything outside FOLDER or >= 50 MB."""
    return [p for p, n in changed if not p.startswith(FOLDER + "/") or n >= 50 * 1024 * 1024]


def verify_assets(manifest: dict, run_dir: Path) -> list[str]:
    """Problems with downloaded slims under ``run_dir`` (= <dest>/<run_id>): missing file, size, sha256."""
    bad = []
    for a in manifest["assets"]:
        f = run_dir / asset_rel(a["name"])
        if not f.is_file():
            bad.append(f"missing {a['name']}")
        elif f.stat().st_size != a["size"] or sha256(f) != a["sha256"]:
            bad.append(f"checksum {a['name']}")
    return bad


def overlap(dest: Path, run_id: str) -> list[tuple[str, int]]:
    """Units (config_id, runner shard) present in more than one batch under ``dest/<batch>/<run_id>/``: executors get
    disjoint unit files (plan.md §19 2026-12-30), so any hit means a unit ran twice and would count twice."""
    import pandas as pd

    owner, twice = {}, set()
    for f in sorted(dest.glob(f"*/{run_id}/*/part-*.parquet")):
        batch = f.parents[2].name
        x = pd.read_parquet(f, columns=["config_id", "_shard"]).drop_duplicates()
        for key in zip(x.config_id, x._shard.astype(int)):
            if owner.setdefault(key, batch) != batch:
                twice.add(key)
    return sorted(twice)


def other_runs(out_dirs: list[Path], run_id: str) -> dict[str, int]:
    """Part files per run-id folder in the out dirs other than ``run_id``. A publish covers one run id, so these need
    their own publish (R029: 254 units of R027c_S2 sat beside the 1,527 of R027_S2)."""
    n: dict[str, int] = {}
    for od in out_dirs:
        for d in sorted(p for p in od.iterdir() if p.is_dir() and p.name != run_id):
            k = sum(1 for _ in d.glob("*/part-*.parquet"))
            if k:
                n[d.name] = n.get(d.name, 0) + k
    return n


def rclone(*args) -> list[str]:
    """rclone from MNAR_IC/bin with MNAR_IC's own config and cache, whether or not the venv is active: the shared
    account may hold another rclone and other configs outside MNAR_IC, which must never be used (plan.md §12.4)."""
    return [str(BASE / "bin" / "rclone"), "--config", str(BASE / "secrets" / "rclone.conf"),
            "--cache-dir", str(BASE / "cache" / "rclone"), *map(str, args)]


def need_rclone() -> None:
    for f in (BASE / "bin" / "rclone", BASE / "secrets" / "rclone.conf"):
        if not f.is_file():
            raise SystemExit(f"missing {f} (plan.md §12.4: rclone and its config live inside MNAR_IC)")


def read_token(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"no token file at {path} (Pushkar creates it; see plan.md §12.4)")
    if os.name == "posix" and path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SystemExit(f"{path} is readable by others: run chmod 600 on it")
    return path.read_text(encoding="utf-8").strip()


def token_path() -> Path:
    return Path(os.environ.get("MNARFM_GH_TOKEN_FILE", ROOT.parent / "secrets" / "gh_token"))


# ---------------------------------------------------------------- git, rclone, GitHub API

def sh(*cmd, cwd=None, check=True, **kw) -> str:
    r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, **kw)
    if check and r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(map(str, cmd[:3]))} ...\n{r.stderr[-2000:]}")
    return r.stdout


def git_push(wt: Path, tok: Path) -> None:
    assert "'" not in str(tok)
    helper = f"!f() {{ echo username=x-access-token; echo \"password=$(cat '{tok}')\"; }}; f"
    sh("git", "-c", "credential.helper=", "-c", f"credential.helper={helper}", "push", "origin", BRANCH, cwd=wt)


def api(method: str, url: str, token: str, body=None, data=None, ctype="application/json"):
    if not url.startswith("http"):
        url = f"https://api.github.com/repos/{REPO}/{url}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
               "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "mnarfm-publish"}
    if body is not None:
        data = json.dumps(body).encode()
    if data is not None:
        headers["Content-Type"] = ctype
    if hasattr(data, "read"):
        headers["Content-Length"] = str(os.fstat(data.fileno()).st_size)
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise SystemExit(f"GitHub API {method} {url.split('?')[0]}: {e.code} {e.read()[:300]!r}")


def release(token: str, run_id: str, batch: str) -> dict:
    t = tag(run_id, batch)
    r = api("GET", f"releases/tags/{t}", token)
    if r is None:
        r = api("POST", "releases", token, body={
            "tag_name": t, "target_commitish": "main", "name": t, "prerelease": True,
            "body": f"Per-window slims of {run_id}, lab-server batch {batch}. Checksums and row counts: "
                    f"`{FOLDER}/{run_id}/{batch}/manifest.json` on branch `{BRANCH}`. Raw outputs: Google Drive."})
    return r


def upload(token: str, rel: dict, files: list[tuple[str, Path]]) -> None:
    have, page = {}, 1
    while True:
        xs = api("GET", f"releases/{rel['id']}/assets?per_page=100&page={page}", token) or []
        have.update({a["name"]: a["size"] for a in xs})
        if len(xs) < 100:
            break
        page += 1
    base = rel["upload_url"].split("{")[0]
    for name, f in files:
        if have.get(name) == f.stat().st_size:
            continue
        if name in have:
            raise SystemExit(f"asset {name} already in the Release with another size: delete it there first")
        for attempt in range(3):
            try:
                with open(f, "rb") as fh:
                    api("POST", f"{base}?name={urllib.parse.quote(name)}", token, data=fh,
                        ctype="application/octet-stream")
                break
            except (OSError, urllib.error.URLError) as e:
                if attempt == 2:
                    raise SystemExit(f"upload of {name} failed: {e}")
                time.sleep(30)
        print("uploaded", name, f.stat().st_size)


def raw_to_drive(out_dirs: list[Path], run_id: str, batch: str, remote: str, rec: Path) -> list[dict]:
    """rclone copy each <out_dir>/<run_id> to <remote>/<run_id>/<batch>/<i>, then compare hashes (Drive keeps an
    md5 of every file, so the check reads no file back) and keep the remote md5 list in the records."""
    need_rclone()
    rows = []
    for i, od in enumerate(out_dirs):
        src, dst = od / run_id, f"{remote.rstrip('/')}/{run_id}/{batch}/{i}"
        sh(*rclone("copy", src, dst, "--transfers", "4", "--checkers", "8"))
        sh(*rclone("check", src, dst, "--one-way"))  # exits non-zero on any missing file or hash mismatch
        md5 = sh(*rclone("md5sum", dst))
        (rec / f"raw_md5_{i}.txt").write_text(md5, encoding="utf-8")
        rows.append({"out_dir_index": i, "remote": dst, "files": md5.count("\n"), "md5_list": f"raw_md5_{i}.txt"})
    return rows


def env_txt(path: Path) -> None:
    parts = [("git", ["git", "-C", str(ROOT), "rev-parse", "HEAD"]), ("git status", ["git", "-C", str(ROOT), "status",
             "--short"]), ("nvidia-smi -L", ["nvidia-smi", "-L"]), ("pip freeze", [sys.executable, "-m", "pip", "freeze"]), ("uv pip freeze", ["uv", "pip", "freeze"])]
    out = [f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}"]
    for title, cmd in parts:
        try:
            out += [f"## {title}", subprocess.run(cmd, capture_output=True, text=True).stdout.strip()]
        except OSError:
            out += [f"## {title}", "(not available)"]
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- commands

def build(out_dirs: list[Path], run_id: str, batch: str, work: Path) -> tuple[dict, Path, list[tuple[str, Path]]]:
    """Slim (one file per model) into ``work`` and write the records folder ``work/records``. No network."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import slim_v2

    if work.exists() and any(work.iterdir()):
        if not (work / "slim_manifest.json").is_file():
            raise SystemExit(f"{work} is not empty and holds no earlier publish: choose another --work")
        shutil.rmtree(work)
    m = slim_v2.slim([str(p) for p in out_dirs], run_id, str(work), by_model=True)
    run_dir, rec = work / run_id, work / "records"
    rec.mkdir()
    files = []
    for f in sorted(run_dir.glob("*/*.parquet")):
        rel = f.relative_to(run_dir).as_posix()
        if f.stat().st_size >= ASSET_LIMIT:
            raise SystemExit(f"{rel} is {f.stat().st_size / 1e9:.2f} GB, above a Release asset's limit")
        files.append((asset_name(rel), f))
    import pandas as pd

    m["assets"] = [{"name": n, "size": f.stat().st_size, "sha256": sha256(f),
                    "rows": len(pd.read_parquet(f, columns=["config_id"]))} for n, f in files]
    m.update(release_tag=tag(run_id, batch), batch=batch, repo=REPO,
             code_commit=sh("git", "-C", ROOT, "rev-parse", "HEAD", check=False).strip(),
             created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    for name in m.pop("logs"):
        src = work / name
        if src.stat().st_size >= GIT_LIMIT:
            with open(src, "rb") as a, gzip.open(rec / f"{name}.gz", "wb") as b:
                shutil.copyfileobj(a, b)
        else:
            shutil.copyfile(src, rec / name)
    for i, od in enumerate(out_dirs):  # GPU time per units file (scripts/server_run.sh), for the run's §20 entry
        if (od / "timing.tsv").is_file():
            shutil.copyfile(od / "timing.tsv", rec / f"timing_{i}.tsv")
        for e in sorted(od.glob("env_*.txt")):  # package list of each family environment (server_run.sh)
            shutil.copyfile(e, rec / f"{e.stem}_{i}.txt")
    env_txt(rec / "env.txt")
    return m, rec, files


def cmd_publish(a) -> None:
    for s in (a.run_id, a.batch):
        if not NAME.match(s):
            raise SystemExit(f"bad name {s!r}: letters, digits, . _ - only")
    if not a.raw_remote and not a.no_raw and not a.dry_run:
        raise SystemExit("give --raw-remote (Google Drive) or say --no-raw")
    work = Path(a.work or ROOT.parent / "cache" / "publish" / a.run_id / a.batch)
    out_dirs = [Path(p).resolve() for p in a.out_dir]
    others = other_runs(out_dirs, a.run_id)
    note = ("note: this publish covers " + a.run_id + " only; also in the out dir, each needing its own publish: "
            + ", ".join(f"{r} ({k} units)" for r, k in others.items())) if others else ""
    if note:
        print(note, flush=True)
    tok = token_path()
    token = None if a.dry_run else read_token(tok)  # fail before any upload
    m, rec, files = build(out_dirs, a.run_id, a.batch, work)
    if a.dry_run:
        (rec / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
        print(f"dry run: {len(files)} slim files, records in {rec}")
        return
    m["raw"] = raw_to_drive(out_dirs, a.run_id, a.batch, a.raw_remote, rec) if a.raw_remote else "not uploaded"
    upload(token, release(token, a.run_id, a.batch), files)
    (rec / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    wt = Path(a.worktree)
    if not (wt / ".git").exists():
        raise SystemExit(f"no records worktree at {wt}: run `server_publish.py setup` first")
    sh("git", "fetch", "origin", BRANCH, cwd=wt, check=False)
    if sh("git", "rev-parse", "--verify", "-q", f"origin/{BRANCH}", cwd=wt, check=False).strip():
        sh("git", "merge", "--ff-only", f"origin/{BRANCH}", cwd=wt)
    dst = wt / FOLDER / a.run_id / a.batch
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(rec, dst)
    sh("git", "add", "--", f"{FOLDER}/{a.run_id}/{a.batch}", cwd=wt)
    staged = sh("git", "diff", "--cached", "--name-only", cwd=wt).split()
    if bad_paths([(p, (wt / p).stat().st_size if (wt / p).exists() else -1) for p in staged]):
        raise SystemExit(f"refusing to commit outside {FOLDER}/: {staged}")
    if staged:
        sh("git", "-c", "user.name=pushkar1887", "-c", "user.email=pushkar1887@users.noreply.github.com", "commit",
           "-m", f"{a.run_id} {a.batch}: lab-server records ({len(files)} slims in Release {tag(a.run_id, a.batch)})",
           cwd=wt)
    git_push(wt, tok)
    print(f"published {a.run_id}/{a.batch}: {len(files)} slims, "
          f"{sum(r['files'] for r in m['raw']) if isinstance(m['raw'], list) else 0} raw files on Drive")
    if note:
        print(note)


def cmd_setup(a) -> None:
    wt = Path(a.worktree)
    sh("git", "fetch", "origin", cwd=ROOT)
    if not (wt / ".git").exists():
        if sh("git", "rev-parse", "--verify", "-q", f"origin/{BRANCH}", cwd=ROOT, check=False).strip():
            sh("git", "worktree", "add", wt, BRANCH, cwd=ROOT)
        else:
            sh("git", "worktree", "add", "-b", BRANCH, wt, "origin/main", cwd=ROOT)
    print("records worktree:", wt)
    token = read_token(token_path())
    print("token file: ok (mode 600)")
    if api("GET", f"https://api.github.com/repos/{REPO}", token) is None:
        raise SystemExit(f"GitHub does not accept the token for {REPO}: check its repository access")
    print(f"token: accepted by GitHub for {REPO} (write access is tested by the first publish)")
    need_rclone()
    print("rclone:", sh(*rclone("version"), check=False).splitlines()[:1] or "NOT FOUND")
    if a.raw_remote:
        sh(*rclone("lsd", a.raw_remote.split(":")[0] + ":"))
        print("rclone remote: ok")


def cmd_fetch(a) -> None:
    rel = f"{FOLDER}/{a.run_id}/{a.batch}/manifest.json"
    local = ROOT / rel
    if local.is_file():
        m = json.loads(local.read_text(encoding="utf-8"))
    else:
        sh("git", "fetch", "origin", BRANCH, cwd=ROOT)
        m = json.loads(sh("git", "show", f"origin/{BRANCH}:{rel}", cwd=ROOT))
    run_dir = Path(a.dest) / a.batch / a.run_id  # one folder per batch: aggregate_v2.load(out_dirs=[dest/<batch>, ...])
    base = f"https://github.com/{m['repo']}/releases/download/{m['release_tag']}/"
    for x in m["assets"]:
        f = run_dir / asset_rel(x["name"])
        if f.is_file() and f.stat().st_size == x["size"]:
            continue
        f.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(base + urllib.parse.quote(x["name"]), f)
    bad = verify_assets(m, run_dir)
    if bad:
        raise SystemExit("slims do not match the manifest: " + "; ".join(bad))
    print(f"{len(m['assets'])} slims of {a.run_id}/{a.batch} in {run_dir}, sha256 and sizes match")
    twice = overlap(Path(a.dest), a.run_id)
    if twice:
        raise SystemExit(f"{len(twice)} units appear in more than one batch, e.g. {twice[:3]}: unit files overlap")
    print("no unit appears in two batches under", a.dest)


def cmd_check_branch(a) -> None:
    out = sh("git", "diff", "--name-status", "--no-renames", f"{a.base}...HEAD", cwd=ROOT)
    changed = []
    for line in out.splitlines():
        st, p = line.split("\t", 1)
        changed.append((p, -1 if st == "D" else (ROOT / p).stat().st_size))
    bad = bad_paths(changed)
    if bad:
        raise SystemExit(f"{BRANCH} may only add files < 50 MB under {FOLDER}/; offending: {bad}")
    print(f"{len(changed)} changed paths, all under {FOLDER}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    wt_default = str(ROOT.parent / "publish")
    s = sub.add_parser("setup")
    s.add_argument("--worktree", default=wt_default)
    s.add_argument("--raw-remote", default=None)
    p = sub.add_parser("publish")
    p.add_argument("--run-id", required=True)
    p.add_argument("--batch", required=True, help="e.g. s0-g2 (mask seed 0, GPU 2)")
    p.add_argument("--out-dir", action="append", required=True)
    p.add_argument("--raw-remote", default=None, help="rclone remote for raw outputs, e.g. gdrive:MNAR_IC/raw")
    p.add_argument("--no-raw", action="store_true")
    p.add_argument("--work", default=None)
    p.add_argument("--worktree", default=wt_default)
    p.add_argument("--dry-run", action="store_true", help="slim and write records only; no upload, no git")
    f = sub.add_parser("fetch")
    f.add_argument("--run-id", required=True)
    f.add_argument("--batch", required=True)
    f.add_argument("--dest", required=True)
    c = sub.add_parser("check-branch")
    c.add_argument("--base", default="origin/main")
    a = ap.parse_args()
    {"setup": cmd_setup, "publish": cmd_publish, "fetch": cmd_fetch, "check-branch": cmd_check_branch}[a.cmd](a)


if __name__ == "__main__":
    main()
