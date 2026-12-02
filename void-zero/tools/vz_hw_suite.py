#!/usr/bin/env python3
"""VOID ZERO — real-storage hardware suite (phase 8.1; replaces the unsafe phase-8 shell version).

    # 1) ALWAYS first: dry run (default). Prints every operation; writes nothing on the device.
    python3 tools/vz_hw_suite.py /mnt/usb "Samsung T7 USB 3.2" usb-ssd --budgets 768 1024 2048
    # 2) after checking the plan: execute. --confirm-target must repeat the target exactly (operator approval).
    sudo python3 tools/vz_hw_suite.py /mnt/usb "Samsung T7 USB 3.2" usb-ssd --budgets 768 1024 2048 \
         --execute --confirm-target /mnt/usb

What it does on the device (only inside vz_safe_io workspaces it creates; nothing else is touched):
  1. raw device benchmark (tools/vz_storage_bench.py, its own workspace, test file --size-gb)
  2. copies the VZM model INTO a new workspace (O_EXCL, BLAKE2b-verified; the source is opened read-only and
     its identity/size/mtime are checked unchanged afterwards)
  3. for every budget: phase-7 policy, phase-7B planner, phase-8 adaptive controller, model read from the device
  4. removes only the files it created (manifest + inode check); on a crash: vz_safe_io.py --cleanup-stale DIR
Between engine runs the copied model's pages are evicted with posix_fadvise (affects that file only). The
system-wide /proc/sys/vm/drop_caches is written ONLY with --allow-drop-caches (drops every program's cache).
Results: results/phase8_1/hardware/<label>_<UTC time>/ (a new directory: earlier results are never replaced).
Requirements for the engine runs: root + cgroup v1 memory controller (tools/vz_budget.py).
The phase-7 / 7B runs use --no-ppl: those policies keep no memory reserve, and the all-logits perplexity windows
(45-57 MB of scratch) got them OOM-killed at 1024 MB in the phase-8.1 virtual-disk check (decode had finished
with identical outputs). Their decode measurements are unaffected; the policies themselves are left unchanged.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_safe_io  # noqa: E402

ROOT = os.path.dirname(HERE)
DATA = "/home/user/models/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target_dir")
    ap.add_argument("label")
    ap.add_argument("kind", help="nvme | sata-ssd | usb-ssd | hdd | virtual (operator's statement; lsblk is recorded too)")
    ap.add_argument("--budgets", type=int, nargs="*", default=[768, 1024, 2048])
    ap.add_argument("--execute", action="store_true", help="actually write to the device (default: dry run)")
    ap.add_argument("--confirm-target", help="must equal target_dir: explicit approval of writes to that device")
    ap.add_argument("--allow-drop-caches", action="store_true", help="also drop the SYSTEM page cache between runs")
    ap.add_argument("--allow-rootfs", action="store_true")
    ap.add_argument("--expect-mount")
    ap.add_argument("--size-gb", type=float, default=8)
    ap.add_argument("--size-mb", type=int, default=0)
    ap.add_argument("--free-margin-mb", type=int, default=None,
                    help="free space to keep after writing (default: max(1 GiB, 5%% of the filesystem); minimum 256)")
    ap.add_argument("--thermal-seconds", type=int, default=120)
    ap.add_argument("--storage-quick", action="store_true")
    ap.add_argument("--storage-tiny", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", default=os.environ.get("VZ_MODEL", "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"))
    ap.add_argument("--skip-storage", action="store_true")
    ap.add_argument("--skip-engine", action="store_true")
    ap.add_argument("--results-root", default=os.path.join(ROOT, "results/phase8_1/hardware"))
    a = ap.parse_args()

    dry = not a.execute
    if a.execute and (not a.confirm_target or os.path.realpath(a.confirm_target) != os.path.realpath(a.target_dir)):
        raise SystemExit("refused: --execute needs --confirm-target equal to the target directory "
                         f"({os.path.realpath(a.target_dir)}) — run without --execute first and read the plan")
    try:
        info = vz_safe_io.validate_target(a.target_dir, allow_rootfs=a.allow_rootfs, expect_mount=a.expect_mount)
    except vz_safe_io.SafetyError as e:
        raise SystemExit(f"refused: {e}")
    safe_label = "".join(c if c.isalnum() or c in "_-" else "_" for c in a.label)
    out = os.path.join(a.results_root, f"{safe_label}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    plan = [f"results -> {out}/ (new directory)"]
    model_need = 0 if a.skip_engine else os.path.getsize(a.model)
    size = (a.size_mb << 20) if a.size_mb else int(a.size_gb * (1 << 30))
    cal = os.path.join(ROOT, "results/phase8/step3/calibration_mixed.json")
    cal7 = os.path.join(ROOT, "results/phase7b/calibration_olmoe_q4.json")
    seg = [f"{DATA}/olmoe_{d}_eval.npy" for d in ("en_wiki", "code", "ar_wiki", "chat")]
    py = sys.executable
    if not dry:
        os.makedirs(a.results_root, exist_ok=True)
        os.mkdir(out)                                  # fails if it exists
    log = []

    def run(cmd, name):
        plan.append("run " + " ".join(cmd))
        if dry:
            return None
        t = time.time()
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        with open(os.path.join(out, name + ".log"), "x") as f:
            f.write(p.stdout + "\n--- stderr ---\n" + p.stderr + f"\nexit={p.returncode}\n")
        log.append(dict(step=name, exit=p.returncode, seconds=time.time() - t))
        return p.returncode

    def cache_reset(ws, fname):
        ws.drop_own_cache(fname)
        r = vz_safe_io.drop_system_caches(allow=a.allow_drop_caches, dry_run=dry)
        plan.append(f"system drop_caches: {'yes' if a.allow_drop_caches else 'no (not allowed; own-file fadvise only)'}")
        return r

    # 1 ------------------------------------------------------------- raw device benchmark (own workspace)
    if not a.skip_storage:
        cmd = [py, os.path.join(HERE, "vz_storage_bench.py"), "--target-dir", info["target"], "--label", a.label,
               "--kind", a.kind, "--thermal-seconds", str(a.thermal_seconds), "--out", os.path.join(out, "storage.json")]
        cmd += ["--size-mb", str(size >> 20)]
        cmd += ["--free-margin-mb", str(a.free_margin_mb)] if a.free_margin_mb is not None else []
        cmd += ["--quick"] if a.storage_quick else []
        cmd += ["--tiny"] if a.storage_tiny else []
        cmd += ["--allow-rootfs"] if a.allow_rootfs else []
        cmd += ["--expect-mount", a.expect_mount] if a.expect_mount else []
        cmd += ["--dry-run"] if dry else []
        if dry:
            plan.append("run " + " ".join(cmd))
            p = subprocess.run(cmd, capture_output=True, text=True)
            plan.append("  storage bench dry run: " + (p.stdout.strip().replace("\n", " ")[:600] or p.stderr.strip()))
        else:
            run(cmd, "storage")

    # 2/3 ------------------------------------------------------------ engine runs reading the model from the device
    if not a.skip_engine:
        src_before = os.stat(a.model)
        with vz_safe_io.SafeWorkspace(info["target"], dry_run=dry, allow_rootfs=a.allow_rootfs,
                                      expect_mount=a.expect_mount, log=lambda s: None) as ws:
            ws.check_space(model_need, None if a.free_margin_mb is None else a.free_margin_mb << 20)
            vzm = ws.copy_in(a.model, "model.vzm") or os.path.join(ws.path, "model.vzm")
            ref = os.path.join(out, "reference.json")
            run([py, "tools/vz_adaptive_bench.py", "--make-reference", "--vzm", vzm, "--segments", *seg, "--out", ref], "reference")
            for b in a.budgets:
                for pol, cmd in (
                        ("phase7_policy", [py, "tools/vz_budget.py", "--vzm", vzm, "--calib", cal7, "--budget-mb", str(b),
                                           "--policy", "baseline", "--no-ppl"]),
                        ("phase7b_planner", [py, "tools/vz_budget.py", "--vzm", vzm, "--calib", cal7, "--budget-mb", str(b),
                                             "--policy", "planner", "--no-ppl"]),
                        ("phase8_adaptive", [py, "tools/vz_adaptive_bench.py", "--vzm", vzm, "--calib", cal, "--budget-mb",
                                             str(b), "--policy", "adaptive", "--segments", *seg, "--reference", ref])):
                    cache_reset(ws, "model.vzm")
                    run(cmd + ["--out", os.path.join(out, f"{pol}_{b}MB.json")], f"{pol}_{b}MB")
            plan.extend("workspace: " + o for o in ws.ops)
        src_after = os.stat(a.model)
        same = (src_before.st_ino, src_before.st_size, src_before.st_mtime_ns) == (src_after.st_ino, src_after.st_size, src_after.st_mtime_ns)
        plan.append(f"source model unchanged: {same}")
        if not same:
            raise SystemExit("SOURCE MODEL CHANGED — this must never happen; stop and report")

    summary = dict(dry_run=dry, target=info, label=a.label, kind_reported_by_operator=a.kind, budgets=a.budgets,
                   allow_drop_caches=a.allow_drop_caches, plan=plan, steps=log)
    if dry:
        print(json.dumps(summary, indent=1))
        print("\nDRY RUN: nothing was written. Re-run with --execute --confirm-target", info["target"], file=sys.stderr)
    else:
        with open(os.path.join(out, "suite.json"), "x") as f:
            json.dump(summary, f, indent=1)
        print("results in", out)


if __name__ == "__main__":
    main()
