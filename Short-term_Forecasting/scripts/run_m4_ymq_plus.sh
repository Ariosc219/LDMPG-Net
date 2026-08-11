#!/usr/bin/env bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate LDMPG-Net
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "===== Running M4 Yearly -> Quarterly -> Monthly ====="
bash "${SCRIPT_DIR}/run_m4_yearly_plus.sh"
bash "${SCRIPT_DIR}/run_m4_quarterly_plus.sh"
bash "${SCRIPT_DIR}/run_m4_monthly_plus.sh"
echo "===== M4 Yearly/Quarterly/Monthly finished ====="
