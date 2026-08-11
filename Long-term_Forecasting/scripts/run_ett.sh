source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate LDMPG-Net

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SCRIPT_DIR}/ETTh1.sh"
bash "${SCRIPT_DIR}/ETTh2.sh"
bash "${SCRIPT_DIR}/ETTm1.sh"
bash "${SCRIPT_DIR}/ETTm2.sh"
