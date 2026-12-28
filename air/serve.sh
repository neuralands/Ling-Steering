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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" NCCL_NVLS_ENABLE=0

limit="${STEERING_CONTEXT_LENGTH:-1048576}"
case "$limit" in
  1048576|524288) ;;
  *) echo "STEERING_CONTEXT_LENGTH must be 524288 or 1048576" >&2; exit 2 ;;
esac
fraction=0.95
if [[ "$limit" == 524288 ]]; then
    fraction=0.91
    export STEERING_TP4_STABLE_KDA="${STEERING_TP4_STABLE_KDA:-1}"
    export STEERING_TP4_TUNE_MOE="${STEERING_TP4_TUNE_MOE:-1}"
    export SGLANG_OPT_SCHEDULER_SHM_SYNC="${SGLANG_OPT_SCHEDULER_SHM_SYNC:-0}"
    export SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS="${SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS:-1}"
    export SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD="${SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD:-1}"
    export SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH="${SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH:-1}"
    export SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED="${SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED:-1}"
    export SGLANG_OPT_SPEC_RELAY_IN_PLACE="${SGLANG_OPT_SPEC_RELAY_IN_PLACE:-1}"
    export SGLANG_ENABLE_METADATA_GLUE_GRAPH="${SGLANG_ENABLE_METADATA_GLUE_GRAPH:-0}"
fi
python3 steering/selftest.py
yarn='{"max_position_embeddings":1048576,"rope_scaling":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":262144,"rope_theta":6000000,"partial_rotary_factor":0.5}}'
exec python3 -m sglang.launch_server --model-path "$MODEL_DIR" \
  --served-model-name Ling-3.2-air --host "$HOST" --port "$PORT" \
  --tp 4 --context-length "$limit" --json-model-override-args "$yarn" --trust-remote-code \
  --tool-call-parser ling3 --reasoning-parser ling3 --disable-multimodal \
  --disable-prefill-cuda-graph --disable-shared-experts-fusion --linear-attn-backend triton \
  --mamba-radix-cache-strategy extra_buffer --max-mamba-cache-size 56 --enable-cache-report \
  --max-running-requests 8 --mem-fraction-static "$fraction" --chunked-prefill-size 4096 --random-seed 41 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 --moe-runner-backend triton \
  --linear-attn-prefill-backend triton --enforce-disable-flashinfer-allreduce-fusion
