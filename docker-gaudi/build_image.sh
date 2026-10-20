#!/bin/bash
# Builds (and optionally pushes) the gaudi builder images, without running the
# compile service:
#   chraac/llama-cpp-gaudi-builder:base    (Dockerfile.build — toolchain + TPC tools)
#   chraac/llama-cpp-gaudi-builder:latest  (Dockerfile.hlthunk — + hl-thunk-open)
#
# Usage:
#   ./build_image.sh [--no-cache] [--pull] [--push]
#
#   --no-cache   rebuild all layers from scratch
#   --pull       pull the ubuntu base image before building
#   --push       push both tags to the registry after a successful build

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_base_image='chraac/llama-cpp-gaudi-builder:base'
_route_image='chraac/llama-cpp-gaudi-builder:latest'
_no_cache=0
_pull=0
_push=0

# Parse command-line arguments
while (("$#")); do
    case "$1" in
        --no-cache)
            _no_cache=1
            shift
        ;;
        --pull)
            _pull=1
            shift
        ;;
        --push)
            _push=1
            shift
        ;;
        *) # preserve positional arguments
            echo "Invalid option $1"
            exit 1
        ;;
    esac
done

_flags=""
if [ $_no_cache -eq 1 ]; then
    _flags="$_flags --no-cache"
fi
if [ $_pull -eq 1 ]; then
    _flags="$_flags --pull"
fi

echo "------------------------------------------------------------"
echo "script_dir: $_script_dir"
echo "base_image: $_base_image"
echo "route_image: $_route_image"
echo "no_cache: $_no_cache"
echo "pull: $_pull"
echo "push: $_push"
echo "------------------------------------------------------------"

set -e

pushd "$_script_dir"

# 1) base image — shared by both route variants
docker build -f Dockerfile.build -t "$_base_image" $_flags .

# 2) route image (HLTHUNK)
docker build -f Dockerfile.hlthunk -t "$_route_image" $_flags .

# 3) sanity checks: the toolchain and thunk library are actually in the image
docker run --rm "$_route_image" tpc-clang --version | head -n 2
docker run --rm "$_route_image" test -f /usr/local/lib/libhl-thunk.so

if [ $_push -eq 1 ]; then
    docker push "$_base_image"
    docker push "$_route_image"
fi

popd

echo "image ready: $_route_image"
