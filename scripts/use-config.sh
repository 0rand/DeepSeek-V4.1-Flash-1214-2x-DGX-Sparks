#!/usr/bin/env bash
# Switch the machine-local serving config between saved variants.
#
#   ./scripts/use-config.sh base          restore the frozen serving profile
#   ./scripts/use-config.sh experimental  split KV, 4M pool, guards at the floor
#   ./scripts/use-config.sh status        show which variant is active
#
# The variants are machine-local (gitignored) beside local.sh:
#   scripts/local.sh.base          the frozen profile (2M replicated, guards as shipped)
#   scripts/local.sh.experimental  split KV, 4M pool, derived guards lowered
#
# local.sh itself is the active file config.sh reads. This script only copies.
set -euo pipefail

cd "$(dirname "$0")/.."
S=scripts
ACTIVE="$S/local.sh"
BASE="$S/local.sh.base"
EXP="$S/local.sh.experimental"

usage() { echo "usage: $0 base|experimental|status" >&2; exit 2; }
[ $# -eq 1 ] || usage

case "$1" in
  base|experimental)
    src="$S/local.sh.$1"
    [ -f "$src" ] || { echo "missing $src" >&2; exit 1; }
    cp "$src" "$ACTIVE"
    echo "active config: $1"
    ;;
  status)
    if cmp -s "$ACTIVE" "$BASE"; then
      echo "active: base"
    elif cmp -s "$ACTIVE" "$EXP"; then
      echo "active: experimental"
    else
      echo "active: neither (local.sh differs from both saved variants)"
      diff -u "$BASE" "$ACTIVE" | head -20 || true
    fi
    ;;
  *) usage ;;
esac
