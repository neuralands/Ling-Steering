#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${MODEL_DIR:?Set MODEL_DIR to the trusted FP8 checkpoint directory}"
MODEL_DIR="$(cd -- "$MODEL_DIR" && pwd)"
export MODEL_DIR
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
for file in config.json tokenizer.json; do
    [[ -r "$MODEL_DIR/$file" ]] || { echo "Missing $MODEL_DIR/$file" >&2; exit 1; }
done
export HOST="${HOST:-127.0.0.1}" PORT="${PORT:-30000}"
export STEERING_AUDIT="${STEERING_AUDIT:-$PWD/logs/$PORT.jsonl}"
mkdir -p "$(dirname "$STEERING_AUDIT")"
touch "$STEERING_AUDIT"
export PYTHONPATH="$PWD/python:$PWD/steering${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" PYTHONDONTWRITEBYTECODE=1
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HOME="$PWD" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache"
export HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$PWD/cache/torch" TORCH_EXTENSIONS_DIR="$PWD/cache/torch-extensions"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset LING_CONFIG LING_RECHECK_PROFILE VLLM_HOST_IP VLLM_WORKER_MULTIPROC_METHOD RANK WORLD_SIZE MASTER_ADDR MASTER_PORT TORCH_CUDA_ARCH_LIST TORCH_ALLOW_TF32_CUBLAS_OVERRIDE
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
if [[ -d /opt/ling/markdown_it ]]; then
    export PYTHONPATH="$PYTHONPATH:/opt/ling"
fi

export PROFILE="${PROFILE:-multimodal}"
case "${PROFILE}" in
  multimodal)
    _default_disable_mm=0
    _default_enable_hc=1
    _default_mem_frac=0.945
    _default_max_tokens=983040
    _default_cons=""
    ;;
  text_906k|pure_text)
    _default_disable_mm=1
    _default_enable_hc=0
    _default_mem_frac=0.963
    _default_max_tokens=917504
    _default_cons=0.2
    ;;
  *)
    echo "[ERROR] Unknown PROFILE=${PROFILE} (supported: multimodal, text_906k)" >&2
    exit 1
    ;;
esac

export DISABLE_MULTIMODAL="${DISABLE_MULTIMODAL:-${_default_disable_mm}}"

export ENABLE_HICACHE="${ENABLE_HICACHE:-${_default_enable_hc}}"
export HICACHE_SIZE="${HICACHE_SIZE:-64}"

export MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-4}"
export MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-20}"
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-${_default_mem_frac}}"
export MAX_TOTAL_TOKENS="${MAX_TOTAL_TOKENS:-${_default_max_tokens}}"
export CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-4096}"
export SCHEDULE_CONSERVATIVENESS="${SCHEDULE_CONSERVATIVENESS:-${_default_cons}}"
unset _default_disable_mm _default_enable_hc _default_mem_frac _default_max_tokens _default_cons

export SGLANG_CACHE_DIR="$PWD/cache/sglang" FLASHINFER_WORKSPACE_BASE="$PWD/cache/flashinfer"
export TRITON_CACHE_DIR="$PWD/cache/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" CUDA_CACHE_PATH="$PWD/cache/cuda"
_local_jit_root="${STEERING_LOCAL_CACHE_DIR:-/tmp/ling_flash_cache_${UID:-$(id -u)}_${PORT}}"
case "$(stat -f -c %T "$PWD" 2>/dev/null || true)" in
  ceph*|nfs*|lustre*|gpfs*|fuse*)
    mkdir -p "$_local_jit_root/sglang" "$_local_jit_root/flashinfer" "$_local_jit_root/triton" "$_local_jit_root/inductor" "$_local_jit_root/cuda"
    export SGLANG_CACHE_DIR="$_local_jit_root/sglang"
    export FLASHINFER_WORKSPACE_BASE="$_local_jit_root/flashinfer"
    export TRITON_CACHE_DIR="$_local_jit_root/triton"
    export TORCHINDUCTOR_CACHE_DIR="$_local_jit_root/inductor"
    export CUDA_CACHE_PATH="$_local_jit_root/cuda"
    ;;
esac
_ptxas_src="${TRITON_PTXAS_PATH:-$(python3 -c 'import pathlib, triton; p = pathlib.Path(triton.__file__).resolve().parent / "backends/nvidia/bin/ptxas"; print(p if p.is_file() else "")' 2>/dev/null || true)}"
if [[ -n "$_ptxas_src" && -f "$_ptxas_src" && "${STEERING_KEEP_PTXAS_PATH:-0}" != "1" ]]; then
  mkdir -p "$_local_jit_root/bin"
  _local_ptxas="$_local_jit_root/bin/ptxas"
  if [[ "$_ptxas_src" != "$_local_ptxas" ]]; then
    _ptxas_tmp="${_local_ptxas}.tmp.$$"
    if cp -L -- "$_ptxas_src" "$_ptxas_tmp" && chmod +x "$_ptxas_tmp" && mv -f "$_ptxas_tmp" "$_local_ptxas"; then
      export TRITON_PTXAS_PATH="$_local_ptxas"
    else
      rm -f "$_ptxas_tmp"
    fi
  else
    export TRITON_PTXAS_PATH="$_local_ptxas"
  fi
fi
unset _local_jit_root _ptxas_src _local_ptxas _ptxas_tmp

export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_MAX_KV_CHUNK_CAPACITY=16384
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

export SGLANG_OPT_PDL="${SGLANG_OPT_PDL:-1}"
export SGLANG_OPT_SCHEDULER_SHM_SYNC="${SGLANG_OPT_SCHEDULER_SHM_SYNC:-1}"
export SGLANG_OPT_CUSTOM_AR_FUSION="${SGLANG_OPT_CUSTOM_AR_FUSION:-1}"

EXTRA_FLAGS=()
if [[ "${SGLANG_OPT_CUSTOM_AR_FUSION}" == "1" ]]; then
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  EXTRA_FLAGS+=(--enforce-disable-flashinfer-allreduce-fusion)
else
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-1}"
fi

if [[ "${DISABLE_MULTIMODAL}" == "1" ]]; then
  EXTRA_FLAGS+=(--disable-multimodal)
fi

if [[ "${ENABLE_HICACHE}" == "1" ]]; then
  EXTRA_FLAGS+=(--enable-hierarchical-cache --hicache-size "${HICACHE_SIZE}")
fi

if [[ -n "${SCHEDULE_CONSERVATIVENESS}" ]]; then
  EXTRA_FLAGS+=(--schedule-conservativeness "${SCHEDULE_CONSERVATIVENESS}")
fi

yarn='{"text_config":{"max_position_embeddings":524288,"rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":262144,"partial_rotary_factor":0.5,"rope_theta":6000000,"mscale":1,"mscale_all_dim":0,"mrope_section":[8,12,12],"video_rope":true}}}'

python3 steering/selftest.py
exec python3 -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --served-model-name Ling-3.2-flash \
  --host "$HOST" \
  --port "$PORT" \
  --tp 8 \
  --ep-size 8 \
  --context-length 524288 \
  --json-model-override-args "$yarn" \
  --kv-cache-dtype fp8_e4m3 \
  --trust-remote-code \
  --tool-call-parser ling3 \
  --reasoning-parser ling3 \
  --disable-prefill-cuda-graph \
  --disable-shared-experts-fusion \
  --linear-attn-backend triton \
  --linear-attn-prefill-backend triton \
  --mamba-radix-cache-strategy extra_buffer \
  --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" \
  --enable-cache-report \
  --max-running-requests "$MAX_RUNNING_REQUESTS" \
  --mem-fraction-static "$MEM_FRACTION_STATIC" \
  --max-total-tokens "$MAX_TOTAL_TOKENS" \
  --attention-backend flashmla \
  --prefill-attention-backend fa3 \
  --decode-attention-backend flashmla \
  --speculative-attention-mode decode \
  --page-size 64 \
  --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
  --random-seed 41 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --moe-runner-backend triton \
  "${EXTRA_FLAGS[@]}"
