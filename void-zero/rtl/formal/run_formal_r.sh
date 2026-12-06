#!/bin/sh
# R-phase formal re-run (Yosys built-in SAT, k-induction): multi-engine node agent (WN 1 and 2) and the AXI4-Lite ->
# mesh host bridge. Writes to results/a_items/formal/rerun/ so the curated result files (formal_node_agent.txt,
# formal_mesh_host_axil.txt, with their mutation checks) are never overwritten. "PROVEN" / "FAILED" / "TIMEOUT".
cd "$(dirname "$0")"
OUT=../../results/a_items/formal/rerun
mkdir -p "$OUT"
run() {   # name script
    s=$(date +%s)
    if timeout 3600 yosys -q -s "$2" > "$OUT/formal_$1.log" 2>&1; then r=PROVEN; else
        if grep -q "time out\|timed out" "$OUT/formal_$1.log"; then r=TIMEOUT; else r=FAILED; fi; fi
    echo "$1 $r $(( $(date +%s) - s ))s" | tee "$OUT/formal_$1.txt"
}
for wn in 1 2; do
    sed "s/WNV/$wn/" fv_node.ys > fv_node_tmp.ys
    run "node_agent_wn$wn" fv_node_tmp.ys
done
rm -f fv_node_tmp.ys
run mesh_host_axil fv_mesh_host_axil.ys
run ep_dispatch fv_ep_dispatch.ys
run task_pull fv_task_pull.ys
