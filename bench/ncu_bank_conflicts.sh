#!/usr/bin/env bash
# Shared-memory bank conflicts and DRAM throughput per kernel (needs GPU
# counter access: run with sudo, or set NVreg_RestrictProfilingToAdminUsers=0).
set -euo pipefail
cd "$(dirname "$0")/.."
NCU=${NCU:-$(command -v ncu)}
M="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed"
for b in 00_naive 01_tiled 02_padded 04_coarsened; do
  echo "== $b"
  "$NCU" --metrics "$M" -k regex:transpose -c 1 "build/$b" 4096 | grep -E 'l1tex|dram'
done | tee results/ncu_bank_conflicts.txt
