#!/bin/sh
# Full classified regression (PASS / FAIL / SKIPPED; hardware acceptance tests are listed as BLOCKED).
# Large-model suites need the VZM files under /home/user/models/vzm; synthetic suites run anywhere.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-results/phase17/test_results.json}
python3 tools/run_tests.py --json "$OUT" --md docs/TEST_RESULTS.md
