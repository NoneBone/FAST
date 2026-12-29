#!/usr/bin/env bash
set -euo pipefail

exp_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$exp_dir/../.."
python_tgnn=${PYTHON_TGNN:-/home/l8w/miniconda3/envs/cp38/bin/python}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-11.8}
export MAX_JOBS=${MAX_JOBS:-2}
if [[ -n ${IBP_DIR:-} ]]; then
    export PYTHONPATH="$IBP_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi
run_dir=${RUN_DIR:-"$exp_dir/logs/$(date +%Y%m%d-%H%M%S)-$$"}
mkdir -p -- "$run_dir"
run_dir=$(cd -- "$run_dir" && pwd)

if ! "$python_tgnn" -u - <<'PY' 2>&1 | tee "$run_dir/preflight.log"
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable: no training groups were started")
import ibp
print("GPU:", torch.cuda.get_device_name())
print("IBP:", ibp.__file__)
PY
then
    "$python_tgnn" "$exp_dir/parse_logs.py" "$run_dir" | tee "$run_dir/results.md"
    exit 1
fi

# Keep the build log with the run so a stale sampler cannot skew the comparison.
if ! (
    cd getSamplerCore
    "$python_tgnn" setup.py build_ext --build-lib ..
) 2>&1 | tee "$run_dir/sampler-build.log"; then
    "$python_tgnn" "$exp_dir/parse_logs.py" "$run_dir" | tee "$run_dir/results.md"
    exit 1
fi

common=(
    --data LASTFM --model_name TGAT --epochNum 1 --batch_size 2000
    --threadNum 8 --thread_bind 4 --online_random_features --feature_io_stats
    --tqdm_on 0 --fast_agg 1 --fast_esm 1 --fused_tgat_attention --fused_kv --fused_adam
)
names=(raw unique ibp unique-ibp)
failed=0
for cache in 0 1; do
    cache_args=(--cache_method 0 --cache_ratio 0)
    if (( cache )); then
        cache_args=(--cache_method 2 --cache_ratio 0.2)
    fi
    for method in 0 1 2 3; do
        group=$((cache * 4 + method + 1))
        unique=$((method % 2))
        ibp=$((method / 2))
        command=("$python_tgnn" -u train.py "${common[@]}" "${cache_args[@]}"
                 --csr_out "$unique" --slim_trans "$((2 * unique))" --use_ibp "$ibp")
        if ! {
            printf 'Group %d (%s)\nCommand:' "$group" "${names[method]}"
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
done
"$python_tgnn" "$exp_dir/parse_logs.py" "$run_dir" | tee "$run_dir/results.md"
exit "$failed"
