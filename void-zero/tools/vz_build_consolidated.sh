#!/bin/sh
# Build the two consolidated documents (docs/VOID_ZERO_REPORT.pdf, docs/VOID_ZERO_REVIEW.pdf) from the repository's
# Markdown sources.  Needs pandoc and a renderer: $1 = CSS file, $2 = HTML->PDF script (node; argv: html pdf
# footer-title), $3 = work dir.
set -e
export LC_ALL=C.UTF-8 LANG=C.UTF-8
CSS=$1; R=$2; W=$3
cd "$(dirname "$0")/.."
build() {   # out title files...
    out=$1; title=$2; shift 2
    md=$W/$(basename "$out" .pdf).md
    : > "$md"
    for f in "$@"; do
        printf '\n\n<div style="page-break-before: always"></div>\n\n<!-- source: %s -->\n\n' "$f" >> "$md"
        sed -e 's/<!-- SELFDRAFT_[A-Z]* -->//' -e 's#](diagrams/#](hardware/void_zero_processor/diagrams/#g' "$f" >> "$md"
    done
    pandoc "$md" -o "$W/$(basename "$out" .pdf).html" -c "$CSS" --embed-resources --standalone --toc --toc-depth=1 \
        --metadata title="$title" --metadata pagetitle="$title"
    node "$R" "$W/$(basename "$out" .pdf).html" "$out" "$title"
    echo "built $out"
}
build docs/VOID_ZERO_REPORT.pdf "VOID ZERO - Consolidated Report (status and results)" \
    hardware/void_zero_processor/VZP1_IMPLEMENTATION_STATUS.md hardware/void_zero_processor/VZP1_RTL_COMPLETION_REPORT.md \
    hardware/void_zero_processor/VZP1_VERIFICATION_REPORT.md hardware/void_zero_processor/VZP1_AREA_AND_TIMING_REPORT.md \
    hardware/void_zero_processor/VZP1_SILICON_READINESS_CHECKLIST.md hardware/void_zero_processor/VZP1_FPGA_VALIDATION_GUIDE.md \
    hardware/void_zero_processor/VZP1_LINK_PROTOCOL.md \
    hardware/void_zero_processor/PROCESSOR_FINAL_REPORT.md hardware/void_zero_processor/QMV_MEMORY_AREA_STUDY.md hardware/void_zero_processor/00_AUDIT_AND_GAPS.md hardware/void_zero_processor/DRAWINGS.md \
    hardware/void_zero_processor/PROCESSOR_MASTER_ARCHITECTURE.md hardware/void_zero_processor/COMPONENT_REUSE_TABLE.md hardware/void_zero_processor/PHYSICAL_PACKAGE_DESIGN.md \
    hardware/void_zero_processor/MOTHERBOARD_ARCHITECTURE.md hardware/void_zero_processor/CPU_ARCHITECTURE.md hardware/void_zero_processor/AI_PROCESSING_ENGINE.md \
    hardware/void_zero_processor/MEMORY_AND_INTERCONNECT.md hardware/void_zero_processor/POWER_AND_THERMAL_DESIGN.md hardware/void_zero_processor/RTL_IMPLEMENTATION_PLAN.md \
    hardware/void_zero_processor/FABRICATION_TECHNOLOGY_COMPARISON.md hardware/void_zero_processor/BILL_OF_MATERIALS.md hardware/void_zero_processor/COST_ESTIMATION.md \
    hardware/void_zero_processor/DEVELOPMENT_ROADMAP.md hardware/void_zero_processor/HARDWARE_VERIFICATION_PLAN.md \
    docs/VOID_ZERO_EXECUTIVE_SUMMARY.md docs/VOID_ZERO_FINAL_TEST_REPORT.md docs/VOID_ZERO_MASTER_ARCHITECTURE.md \
    docs/VOID_ZERO_FINAL_COMPLETION_AUDIT.md docs/VOID_ZERO_MODEL_IMPORT_MANAGER.md docs/VOID_ZERO_MODEL_COMPATIBILITY.md \
    docs/VOID_ZERO_RUNTIME_ORCHESTRATOR.md docs/VOID_ZERO_LOCAL_INFRASTRUCTURE.md docs/VOID_ZERO_PROJECT_INTELLIGENCE.md \
    docs/VOID_ZERO_LOCAL_AI_CLOUD.md docs/VOID_ZERO_REMAINING_BLOCKERS.md docs/VOID_ZERO_EXECUTION_LOG.md \
    docs/VOID_AI_MASTER_ARCHITECTURE.md docs/VOID_HARDWARE_INDEPENDENCE.md docs/VOID_AI_MODEL_ROADMAP.md \
    docs/VOID_MODEL_TRAINING_PLAN.md docs/VOID_PROJECT_INTELLIGENCE.md docs/VOID_MEMORY_ARCHITECTURE.md docs/VOID_AI_BENCHMARKS.md \
    docs/VOID_KIMI_COMPATIBILITY.md docs/VOID_AI_EXECUTION_LOG.md VOID_ZERO_MASTER_PROGRESS.md \
    docs/VOID_ZERO_FINAL_PRE_HARDWARE_COMPLETION_REPORT.md docs/KIMI_SPEED_BOTTLENECKS.md \
    docs/VOID_ZERO_MULTIPLICATIVE_ACCELERATION.md results/kimi_k31/multiplicative_ledger.md docs/VOID_PARALLEL_BENCHMARKS.md \
    docs/VOID_ZERO_KIMI_BENCHMARK.md docs/VOID_ZERO_GPU_COMPARISON.md docs/CHANGELOG_PRE_HARDWARE.md
build docs/VOID_ZERO_REVIEW.pdf "VOID ZERO - Consolidated Technical Review" \
    docs/VOID_ZERO_EXECUTIVE_SUMMARY.md docs/VOID_ZERO_AUDIT_2026-12-04.md docs/ARCHITECTURE_REVIEW.md \
    docs/VOID_ZERO_SECURITY_REPORT.md docs/SECURITY_AUDIT.md docs/REPORT_FORMAL_VERIFICATION.md docs/research/EXTERNAL_PROJECTS_ANALYSIS.md \
    docs/research/VOID_ZERO_NEW_ARCHITECTURE.md docs/VOID_ZERO_MEMORY_ENGINE.md docs/VOID_ZERO_INTELLIGENCE_ENGINE.md \
    docs/VOID_ZERO_SPECULATIVE_DECODING.md docs/VOID_ZERO_MULTI_ENGINE.md \
    docs/VOID_ZERO_EXECUTION_ARCHITECTURE.md docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md docs/VOID_ZERO_RUNTIME_ARCHITECTURE.md
