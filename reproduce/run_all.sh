#!/bin/bash
# Run every reproduction script in one mode:  bash reproduce/run_all.sh [quick|full]
# quick: about 1.5-2 hours in total on one GPU. full: several days of GPU time (see reproduce/README.md).
# The quality script needs its own environment and is not included; run reproduce/quality.sh separately.
set -uo pipefail
MODE=${1:-quick}
cd "$(dirname "$0")/.."
status=0
for s in kernels_single kernels_multi kernels_standard mixed_batching paging e2e_single e2e_multi_paging e2e_standard; do
    echo; echo "################ $s ($MODE)"
    bash "reproduce/$s.sh" "$MODE" || { echo "!! $s failed"; status=1; }
done
exit $status
