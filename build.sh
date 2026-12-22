#!/usr/bin/env bash
# nextcuda's build: the release binary, built in the platform's debian:trixie toolchain image so it links against the
# glibc 2.41 the GPU host (Debian 13) has. `./build.sh` -> dist/nextcuda plus what it needs beside it.
#   TOOLCHAIN_IMAGE   the image (default localhost/nextcuda-toolchain:<the Containerfile's hash>: Rust on debian:trixie;
#                     made from tooling/Containerfile when missing, so a changed Containerfile makes a new image; the
#                     untagged name follows the newest)
#   NS_LIB_DIST       a directory (under this one: the container sees it at /build) of built kernel libraries to embed
#                     in the binary (crates/sys/build.rs; tooling/deploy.sh with EMBED=1 sets it); default dist/
set -euo pipefail
cd "$(dirname "$0")"
IMAGE="${TOOLCHAIN_IMAGE:-localhost/nextcuda-toolchain:$(sha256sum tooling/Containerfile | cut -c1-12)}"
TOOL="${CONTAINER_TOOL:-$(command -v podman || command -v docker)}"
mkdir -p dist
# the web front ends first (node is the build's only use of it): the binary embeds dist/wfe (glue/serve/build.rs)
./wfe/build.sh >/dev/null
if ! "$TOOL" image exists "$IMAGE" 2>/dev/null; then
    "$TOOL" build -q -t "$IMAGE" -f tooling/Containerfile tooling >/dev/null
    # the plain name too, for a test run by hand in "the toolchain image"
    [ -n "${TOOLCHAIN_IMAGE:-}" ] || "$TOOL" tag "$IMAGE" localhost/nextcuda-toolchain
fi
# the libraries to embed, by value: a bare `-e NS_LIB_DIST` reached the container empty
LIBDIST=()
[ -z "${NS_LIB_DIST:-}" ] || LIBDIST=(-e "NS_LIB_DIST=$NS_LIB_DIST")
"$TOOL" run --rm -v "$PWD":/build:Z -w /build -e CARGO_TARGET_DIR=/build/target-trixie "${LIBDIST[@]}" "$IMAGE" \
    cargo build --release -p nextcuda
install -m 0755 target-trixie/release/nextcuda dist/nextcuda
# what the binary finds beside itself: the model cards, the docs it serves (dist/python: the sd-cli worker's, gone)
rm -rf dist/python dist/model-cards
cp -r model-cards dist/model-cards
echo ">> dist/nextcuda ready"
