#!/usr/bin/env bash
# VOID ZERO — real-storage hardware suite. Phase 8.1: thin wrapper around tools/vz_hw_suite.py, which is SAFE:
# dry run by default, writes only inside its own new workspace directory, never overwrites/deletes files it did
# not create, does not drop the system page cache unless --allow-drop-caches is given. See the .py docstring.
#
#   tools/vz_hw_suite.sh /mnt/usb "Samsung T7" usb-ssd --budgets 768 1024 2048            # dry run (plan only)
#   sudo tools/vz_hw_suite.sh /mnt/usb "Samsung T7" usb-ssd --budgets 768 1024 2048 --execute --confirm-target /mnt/usb
set -euo pipefail
exec python3 "$(cd "$(dirname "$0")" && pwd)/vz_hw_suite.py" "$@"
