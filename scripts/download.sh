#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.32 GB
# Estimated disk usage after extraction: 0.70 GB
#
# This script writes only workspace-local files so a fresh clone can be
# prepared without relying on machine-local caches.

set -e

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p data/downloads/cifar-10
if [ ! -f data/downloads/cifar-10/data_batch_1 ]; then
  tmp_archive="data/downloads/cifar-10-python.tar.gz"
  [ -f "$tmp_archive" ] || curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o "$tmp_archive"
  tar -xzf "$tmp_archive" -C data/downloads
  cp data/downloads/cifar-10-batches-py/* data/downloads/cifar-10/
fi

mkdir -p data/downloads/cifar-100
if [ ! -f data/downloads/cifar-100/train ]; then
  tmp_archive="data/downloads/cifar-100-python.tar.gz"
  [ -f "$tmp_archive" ] || curl -L https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz -o "$tmp_archive"
  tar -xzf "$tmp_archive" -C data/downloads
  cp data/downloads/cifar-100-python/* data/downloads/cifar-100/
fi
