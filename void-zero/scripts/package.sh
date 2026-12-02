#!/bin/sh
# Create a source archive of the committed tree (no model files, no build products, no secrets: only tracked files).
set -e
cd "$(dirname "$0")/.."
OUT=${1:-../void-zero-$(git rev-parse --short HEAD).zip}
git archive --format=zip --prefix=void-zero/ -o "$OUT" HEAD .
echo "$OUT"
