#!/bin/bash
# Builds (and optionally pushes) the gaudi builder images, without running the
# compile service. Tags produced (version = Intel Gaudi Software Suite train):
#   chraac/llama-cpp-gaudi-builder:base-<version>   (Dockerfile.build)
#   chraac/llama-cpp-gaudi-builder:<version>        (Dockerfile.hlthunk)
#   chraac/llama-cpp-gaudi-builder:base / :latest   (rolling aliases)
#
# Usage:
#   ./build_image.sh [--no-cache] [--pull] [--push] [--version <x.y.z-b>]
#
#   --no-cache   rebuild all layers from scratch
#   --pull       pull the ubuntu base image before building
#   --push       push all tags to the registry after a successful build
#   --version    override the suite version (default 1.24.2-481)

_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
_image_repo='chraac/llama-cpp-gaudi-builder'
# Single source of truth for the suite version — drives the deb URLs and the
# image tags; keep in sync with the GAUDI_SUITE_VERSION ARG defaults in the
# Dockerfiles (they are only fallbacks when built outside this script).
_suite_version='1.24.2-481'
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
        --version)
            _suite_version="$2"
            shift 2
        ;;
        *) # preserve positional arguments
            echo "Invalid option $1"
            exit 1
        ;;
    esac
done

_base_image="${_image_repo}:base-${_suite_version}"
_route_image="${_image_repo}:${_suite_version}"

_flags=""
if [ $_no_cache -eq 1 ]; then
    _flags="$_flags --no-cache"
fi
if [ $_pull -eq 1 ]; then
    _flags="$_flags --pull"
fi

echo "------------------------------------------------------------"
echo "script_dir: $_script_dir"
echo "suite_version: $_suite_version"
echo "base_image: $_base_image"
echo "route_image: $_route_image"
echo "no_cache: $_no_cache"
echo "pull: $_pull"
echo "push: $_push"
echo "------------------------------------------------------------"

set -e

pushd "$_script_dir"

# 1) base image — shared by both route variants (versioned + rolling :base tag)
docker build -f Dockerfile.build \
    --build-arg GAUDI_SUITE_VERSION="${_suite_version}" \
    -t "$_base_image" -t "${_image_repo}:base" $_flags .

# 2) route image (HLTHUNK) — FROM the versioned base (versioned + :latest tag)
docker build -f Dockerfile.hlthunk \
    --build-arg GAUDI_SUITE_VERSION="${_suite_version}" \
    --build-arg BASE_IMAGE="${_base_image}" \
    -t "$_route_image" -t "${_image_repo}:latest" $_flags .

# 3) sanity checks: the toolchain and thunk library are actually in the image
# NOTE: the file check runs via bash -c — a bare /absolute/path argument would
# be rewritten by Git Bash MSYS path conversion before docker.exe sees it
docker run --rm "$_route_image" tpc-clang --version | head -n 2
docker run --rm "$_route_image" bash -c 'test -f /usr/local/lib/libhl-thunk.so'

if [ $_push -eq 1 ]; then
    docker push "$_base_image"
    docker push "${_image_repo}:base"
    docker push "$_route_image"
    docker push "${_image_repo}:latest"
fi

popd

echo "image ready: $_route_image (also tagged ${_image_repo}:latest)"
