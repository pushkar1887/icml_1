#!/usr/bin/env bash
# Build one Python environment per model family on the lab server, inside MNAR_IC/envs/ (plan.md §12.4).
#
#   bash scripts/server_env.sh <family> [<family> ...]      families: chronos3 moirai sundial t0 timesfm tirex tsicl
#
# Why: the families' pins clash (Sundial needs transformers 4.40.1, Chronos-3 transformers 5 and chronos-forecasting 3),
# so Kaggle installs one family per kernel (notebooks/kaggle/launcher_template.py); this does the same, step for step:
# the main venv's torch (the cu128 wheel the Blackwell GPUs need) is kept, then `-e icml[<family>]`, then the same
# --no-deps extras. The "chronos" family (Chronos-2 and the classical baselines) uses the existing icml/.venv (R028).
# Model -> family: chronos2 chronos | chronos3-small chronos3 | moirai2 moirai | sundial sundial | t0 t0 |
# timesfm25 timesfm | tirex tirex | ts-icl tsicl.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$(dirname "$REPO")"
[[ "$BASE" == /mnt/nvme1/adinath/MNAR_IC ]] || { echo "refusing: the repo is not in /mnt/nvme1/adinath/MNAR_IC"; exit 1; }
MAIN="$REPO/.venv/bin/python"
[[ -x "$MAIN" ]] || { echo "no main venv at $REPO/.venv"; exit 1; }
(( $# >= 1 )) || { echo "usage: bash scripts/server_env.sh <family> [...]"; exit 1; }

# every cache inside MNAR_IC
export HOME="$BASE/cache/home" XDG_CACHE_HOME="$BASE/cache/xdg" XDG_CONFIG_HOME="$BASE/cache/xdg-config"
export TMPDIR="$BASE/cache/tmp" PIP_CACHE_DIR="$BASE/cache/pip" UV_CACHE_DIR="$BASE/cache/uv"
export UV_PYTHON_INSTALL_DIR="$BASE/cache/uv-python" UV_NO_PROGRESS=1
mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$TMPDIR" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$BASE/envs"

TORCH="$("$MAIN" -c 'import torch; print(torch.__version__)')"
CUDA_TAG="${TORCH##*+}"   # e.g. cu128
[[ "$CUDA_TAG" == cu* ]] || { echo "main venv torch $TORCH is not a CUDA wheel"; exit 1; }
INDEX="https://download.pytorch.org/whl/$CUDA_TAG"
echo "main venv: python $("$MAIN" -V 2>&1 | cut -d' ' -f2), torch $TORCH"

RELAX_TOKENIZERS='import importlib.util, pathlib
p = pathlib.Path(importlib.util.find_spec("transformers").submodule_search_locations[0]) / "dependency_versions_table.py"
s = p.read_text(); n = s.replace("\"tokenizers>=0.19,<0.20\"", "\"tokenizers>=0.19\"")
if n == s: assert "\"tokenizers>=0.19\"" in s, "tokenizers pin not found"; print("tokenizers pin already relaxed")
else: p.write_text(n); print("relaxed the tokenizers pin in", p)'

for FAM in "$@"; do
    case "$FAM" in chronos3|moirai|sundial|t0|timesfm|tirex|tsicl) ;; *) echo "unknown family: $FAM"; exit 1;; esac
    ENV="$BASE/envs/$FAM"
    PY="$ENV/bin/python"
    echo "=== $FAM -> $ENV"
    if command -v uv >/dev/null; then
        [[ -x "$PY" ]] || uv venv -q --python "$MAIN" "$ENV"
        PIP=(uv pip install -q --python "$PY")
    else
        [[ -x "$PY" ]] || "$MAIN" -m venv "$ENV"
        PIP=("$PY" -m pip install -q)
    fi
    echo "torch==$TORCH" > "$ENV/keep-torch.txt"
    "${PIP[@]}" "torch==$TORCH" --index-url "$INDEX"
    "${PIP[@]}" -c "$ENV/keep-torch.txt" --extra-index-url "$INDEX" -e "$REPO[$FAM]" \
        $(command -v uv >/dev/null && echo --index-strategy unsafe-best-match)
    case "$FAM" in
        moirai) "${PIP[@]}" --no-deps uni2ts==2.0.0 ;;
        sundial) "${PIP[@]}" --no-deps transformers==4.40.1; "$PY" -c "$RELAX_TOKENIZERS"
                 "$PY" -c "import tokenizers, transformers.models.auto; print('sundial imports: transformers', transformers.__version__, 'tokenizers', tokenizers.__version__)" ;;
        tsicl) "${PIP[@]}" --no-deps tsicl==0.2.1 ;;
    esac
    "$PY" -c "import torch, mnarfm; print('$FAM ok: torch', torch.__version__, 'cuda', torch.cuda.is_available())"
done
