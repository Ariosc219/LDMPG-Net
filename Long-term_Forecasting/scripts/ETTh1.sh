source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate LDMPG-Net
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [[ "${task_root}" != "/" && ! -f "${task_root}/main.py" ]]; do
  task_root="$(dirname "${task_root}")"
done
path="$(cd "${1:-${task_root}}" && pwd)"
wd_project=""
gpu_id=0

cd "$path/scripts/ETTh1"

bash ./96-new3.sh "$path" "$wd_project" "$gpu_id"
bash ./192-new3.sh "$path" "$wd_project" "$gpu_id"
bash ./336-new3.sh "$path" "$wd_project" "$gpu_id"
bash ./720.sh "$path" "$wd_project" "$gpu_id"
