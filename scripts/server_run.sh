#!/usr/bin/env bash
# Run unit files on ONE GPU of the shared lab server, every file kept inside <base> (plan.md §12.1, §12.4).
#
#   bash scripts/server_run.sh <name> <gpu|auto> <family>:<units.json> [<family>:<units.json> ...]
#
# base = the repository's parent (MNARFM_BASE overrides). <family> picks the Python environment
# <base>/envs/<family>/bin/python (configs/families.yaml; build it with bash scripts/server_env.sh <family>).
#
# Outputs: <base>/runs/<name>/ (runner output, runner_log.jsonl, env.json, env_<family>.txt: that environment's
# packages, timing.tsv: one line per units file with start, end, wall seconds, GPU, exit code); log: <base>/logs/<name>.log. Units already done are skipped, so a rerun
# resumes. Start it with nohup so it survives closing VS Code (plan.md §12.4 shows the command).
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$(cd "${MNARFM_BASE:-$(dirname "$REPO")}" && pwd)" || { echo "no base folder: ${MNARFM_BASE:-}"; exit 1; }
(( $# >= 3 )) || { echo "usage: bash scripts/server_run.sh <name> <gpu|auto> <family>:<units.json> [...]"; exit 1; }
NAME="$1"; GPU="$2"; shift 2
[[ "$NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "bad name: $NAME"; exit 1; }
pyof() { echo "$BASE/envs/$1/bin/python"; }  # scripts/envs.py env_dir / env_python
for pair in "$@"; do
    fam="${pair%%:*}"; u="${pair#*:}"
    [[ "$pair" == *:* && -f "$REPO/$u" ]] || { echo "bad item $pair: want <family>:<units file relative to the repo>"; exit 1; }
    [[ "$fam" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "bad family: $fam"; exit 1; }
    [[ -x "$(pyof "$fam")" ]] || { echo "no environment for $fam: run bash scripts/server_env.sh $fam"; exit 1; }
done

if [[ "$GPU" == auto ]]; then  # the GPU with the most free memory; at least 8 GB free (R027 peak <= 1.6 GiB per TSFM)
    read -r GPU FREE < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                         | sort -t, -k2 -nr | head -1 | tr -d ' ' | tr ',' ' ')
    (( FREE >= 8000 )) || { echo "no GPU has 8 GB free (best: GPU $GPU, $FREE MiB)"; exit 1; }
fi
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo "bad gpu: $GPU"; exit 1; }

# Every cache and config inside base: HOME too, so no library writes to the account's real home directory.
export CUDA_VISIBLE_DEVICES="$GPU" MNARFM_ALLOW_RAW=1
export HOME="$BASE/cache/home" XDG_CACHE_HOME="$BASE/cache/xdg" XDG_CONFIG_HOME="$BASE/cache/xdg-config"
export TORCH_HOME="$BASE/cache/torch" TRITON_CACHE_DIR="$BASE/cache/triton" MPLCONFIGDIR="$BASE/cache/mpl"
export CUDA_CACHE_PATH="$BASE/cache/nv" HF_HOME="${HF_HOME:-$BASE/cache/hf}" TMPDIR="${TMPDIR:-$BASE/cache/tmp}"
for v in HF_HOME TMPDIR; do
    [[ "${!v}" == "$BASE"/* ]] || { echo "refusing: $v=${!v} is outside $BASE"; exit 1; }
done
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$MPLCONFIGDIR" \
         "$CUDA_CACHE_PATH" "$HF_HOME" "$TMPDIR" "$BASE/runs/$NAME" "$BASE/logs"

OUT="$BASE/runs/$NAME"
LOG="$BASE/logs/$NAME.log"
TIMING="$OUT/timing.tsv"
[[ -f "$TIMING" ]] || printf 'units\tstart_utc\tend_utc\twall_s\tgpu\texit\n' > "$TIMING"
cd "$REPO"
echo "run $NAME on GPU $GPU, commit $(git rev-parse --short HEAD), $(date -u +%FT%TZ)" | tee -a "$LOG"
status=0
for pair in "$@"; do
    fam="${pair%%:*}"; u="${pair#*:}"
    t0=$(date +%s); s0=$(date -u +%FT%TZ)
    echo "== $u ($fam)" | tee -a "$LOG"
    if command -v uv >/dev/null; then uv pip freeze --python "$(pyof "$fam")" > "$OUT/env_$fam.txt" 2>/dev/null
    else "$(pyof "$fam")" -m pip freeze > "$OUT/env_$fam.txt" 2>/dev/null; fi  # versions, for the diagnostic ladder
    "$(pyof "$fam")" scripts/run_units.py --units "$u" --out "$OUT" >> "$LOG" 2>&1
    rc=$?
    t1=$(date +%s)
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$u" "$s0" "$(date -u +%FT%TZ)" "$((t1 - t0))" "$GPU" "$rc" >> "$TIMING"
    echo "== $u exit $rc, $((t1 - t0)) s" | tee -a "$LOG"
    (( rc == 0 )) || status=1
done
echo "done $NAME, $(date -u +%FT%TZ), exit $status" | tee -a "$LOG"
exit $status
