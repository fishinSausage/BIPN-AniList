#!/usr/bin/env bash
# Same four stages as START.bat: LightGCN, recently_read, liked_author, liked_genre.
# Likes-only controls are handled inside the column searches; no standalone baseline.
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONDA_COMMAND="${CONDA_EXE:-}"
if [[ -z "$CONDA_COMMAND" ]]; then
    CONDA_COMMAND="$(command -v conda || true)"
fi
if [[ -z "$CONDA_COMMAND" ]]; then
    for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
        if [[ -x "$candidate" ]]; then
            CONDA_COMMAND="$candidate"
            break
        fi
    done
fi
if [[ -z "$CONDA_COMMAND" ]]; then
    echo 'ERROR: conda was not found. Initialize conda or set CONDA_EXE.' >&2
    exit 1
fi

# No output capture: keep file selection, terminal input and live progress usable.
exec "$CONDA_COMMAND" run --no-capture-output -n "${BIPN_CONDA_ENV:-bipn}" \
    python "$PROJECT_ROOT/scripts/dashboard.py" "$@"
