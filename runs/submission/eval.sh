#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/setup_eval.sh" >&2
exec python runs/submission/transfer.py "$@"
