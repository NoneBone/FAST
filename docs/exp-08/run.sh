#!/usr/bin/env bash
set -euo pipefail

exp_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$exp_dir/../.."
python_tgnn=${PYTHON_TGNN:-/home/l8w/miniconda3/envs/cp38/bin/python}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
export MAX_JOBS=${MAX_JOBS:-2}
dataset=${1:-${DATASET:-REDDIT}}
dataset=${dataset^^}
groups=(1 2 3 4 5 6 7 8)
ibp_args=()
case "$dataset" in
    BITCOIN|GDELT)
        groups=(7 8)
        ibp_args=(--ibp_on_demand)
        ;;
esac
run_dir=${RUN_DIR:-"$exp_dir/logs/$(date +%Y%m%d-%H%M%S)-$$"}
mkdir -p -- "$run_dir"
run_dir=$(cd -- "$run_dir" && pwd)

if ! "$python_tgnn" -u - <<'PY' 2>&1 | tee "$run_dir/preflight.log"
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable: no training groups were started")
from fast_util.grid_ibp import packed_width
print("GPU:", torch.cuda.get_device_name())
print("IBP: local fixed-mask codec,", packed_width(172), "bytes per 172-column row")
PY
then
    "$python_tgnn" "$exp_dir/parse_logs.py" "$run_dir" --groups "${groups[@]}" | tee "$run_dir/results.md"
    exit 1
fi

# Keep the build log with the run so a stale sampler cannot skew the comparison.
if ! (
    cd getSamplerCore
    "$python_tgnn" setup.py build_ext --build-lib ..
) 2>&1 | tee "$run_dir/sampler-build.log"; then
    "$python_tgnn" "$exp_dir/parse_logs.py" "$run_dir" --groups "${groups[@]}" | tee "$run_dir/results.md"
    exit 1
fi

common=(
    --data "$dataset" --model_name TGAT --epochNum 1 --batch_size 2000
    --threadNum 8 --thread_bind 4 --online_random_features --feature_io_stats
    --tqdm_on 1 --fast_agg 1 --fast_esm 1 --fused_tgat_attention --fused_kv --fused_adam
)
failed=0
for group in "${groups[@]}"; do
    method=$(((group - 1) % 4))
    unique=$((method % 2))
    ibp=$((method / 2))
    cache_args=(--cache_method 0 --cache_ratio 0)
    if (( group >= 5 )); then
        cache_args=(--cache_method 2 --cache_ratio 0.2)
    fi
    command=("$python_tgnn" -u train.py "${common[@]}"
             "${cache_args[@]}" --use_ibp "$ibp" "${ibp_args[@]}"
             --csr_out "$unique" --slim_trans "$((2 * unique))")
    if ! {
        printf 'Group %d\nCommand:' "$group"
        printf ' %q' "${command[@]}"
        printf '\n'
        "${command[@]}"
        status=$?
        printf '\nExit status: %d\n' "$status"
        exit "$status"
    } 2>&1 | tee "$run_dir/group-$group.log"; then
        failed=1
    fi
done
"$python_tgnn" "$exp_dir/parse_logs.py" "$run_dir" --groups "${groups[@]}" | tee "$run_dir/results.md"
exit "$failed"
