#!/usr/bin/env bash
# One-liner entry point: activates the venv, loads .env, runs selfheal.
# Usage: ./run.sh heal | predict | fleet --jobs 3
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv/bin/activate
export $(cat .env | grep -v '^#' | xargs)
selfheal "$@"
