#!/usr/bin/env bash
# Build the Mia 1214 stack image only (prepare.sh step 2), no weights sync / assets / launch.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set -a
# shellcheck disable=SC1090
source scripts/config.sh
set +a
hash=$(image_hash)
echo "image_hash=$hash IMAGE=$IMAGE"
if docker image inspect -f '{{index .Config.Labels "tf.hash"}}' "$IMAGE" 2>/dev/null | grep -q "$hash"; then
  echo "image $IMAGE already built for this hash"
  exit 0
fi
state=${STATE_DIR:-$HOME/.local/state/dsv41-tensorfold}
mkdir -p "$state"
ctx=$(mktemp -d "$state/build.XXXXXX")
trap 'rm -rf -- "$ctx"' EXIT
cp zig/Dockerfile "$ctx/Dockerfile"
mkdir -p "$ctx/patches-upstream"
cp -r zig/patches-upstream/. "$ctx/patches-upstream/"
start=$(date +%s)
docker build -t "$IMAGE" -f "$ctx/Dockerfile" \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  --build-arg TF_REPO="$TF_REPO" \
  --build-arg TF_REF="$TF_REF" \
  --build-arg ZIG_VERSION="$ZIG_VERSION" \
  --build-arg ZIG_SHA256="$ZIG_SHA256" \
  --build-arg ZIG_MIRRORS="$ZIG_MIRRORS" \
  --build-arg IMAGE_HASH="$hash" \
  "$ctx"
echo "=== BUILD DONE in $(( $(date +%s) - start ))s ==="
docker image inspect -f '{{.Id}} {{json .Config.Labels}}' "$IMAGE"
