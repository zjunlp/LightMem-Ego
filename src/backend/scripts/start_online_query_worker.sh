#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

if [ -f ".venv/bin/activate" ]; then
  source ".venv/bin/activate"
fi

if [ -f ".env" ]; then
  set -a
  source ".env"
  set +a
fi
# shellcheck disable=SC1091
source "$PROJECT_ROOT/scripts/llm_profile.sh"

# Query warmup and all queued/streaming queries share this worker's engine
# cache. Keep text embeddings in the dedicated service to avoid loading the
# Qwen3 model into every query-serving process.
# shellcheck disable=SC1091
source "$PROJECT_ROOT/scripts/text_embedding_profile.sh"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${EM2MEM_QUERY_CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="${EM2MEM_QUERY_CUDA_VISIBLE_DEVICES}"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  export CUDA_VISIBLE_DEVICES="3"
fi

DEFAULT_VLM2VEC_MODEL_PATH="$PROJECT_ROOT/models/VLM2Vec-V2.0"
if [ -z "${EM2MEM_VLM2VEC_MODEL_PATH:-}" ] || [ "${EM2MEM_VLM2VEC_MODEL_PATH:-}" = "/path/to/vlm2vec-v2" ]; then
  export EM2MEM_VLM2VEC_MODEL_PATH="${EM2MEM_VIS_EMBED_MODEL:-$DEFAULT_VLM2VEC_MODEL_PATH}"
fi
if [[ "${EM2MEM_AUTO_VISUAL_EMBEDDING:-1}" =~ ^(0|false|FALSE|no|NO|off|OFF)$ ]]; then
  export EM2MEM_PRELOAD_VLM2VEC="${EM2MEM_PRELOAD_VLM2VEC:-0}"
else
  export EM2MEM_PRELOAD_VLM2VEC="${EM2MEM_PRELOAD_VLM2VEC:-1}"
fi
export EM2MEM_QUERY_CACHE_MAX_SESSIONS="${EM2MEM_QUERY_CACHE_MAX_SESSIONS:-1}"
export EM2MEM_PRELOAD_RECENT_MEMORY_READY="${EM2MEM_PRELOAD_RECENT_MEMORY_READY:-1}"
export EM2MEM_QUERY_STRICT_LOAD_ONLY="${EM2MEM_QUERY_STRICT_LOAD_ONLY:-1}"
export EM2MEM_QUERY_SKIP_REINDEX="${EM2MEM_QUERY_SKIP_REINDEX:-1}"
export EM2MEM_QUERY_USE_CACHED_HIPPORAG="${EM2MEM_QUERY_USE_CACHED_HIPPORAG:-1}"
export EM2MEM_ALLOW_HF_DOWNLOAD="${EM2MEM_ALLOW_HF_DOWNLOAD:-0}"
if [ "${EM2MEM_ALLOW_HF_DOWNLOAD}" != "1" ]; then
  export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
fi

echo "[start_online_query_worker] PROJECT_ROOT=$PROJECT_ROOT"
echo "[start_online_query_worker] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "[start_online_query_worker] EM2MEM_QUERY_CACHE_MAX_SESSIONS=${EM2MEM_QUERY_CACHE_MAX_SESSIONS}"
echo "[start_online_query_worker] EM2MEM_QUERY_CACHE_TTL_SECONDS=${EM2MEM_QUERY_CACHE_TTL_SECONDS:-3600}"
echo "[start_online_query_worker] EM2MEM_VISUAL_BACKEND=${EM2MEM_VISUAL_BACKEND:-vlm2vec}"
echo "[start_online_query_worker] EM2MEM_VLM2VEC_MODEL_PATH=${EM2MEM_VLM2VEC_MODEL_PATH}"
echo "[start_online_query_worker] EM2MEM_ALLOW_HF_DOWNLOAD=${EM2MEM_ALLOW_HF_DOWNLOAD}"
echo "[start_online_query_worker] EM2MEM_PRELOAD_VLM2VEC=${EM2MEM_PRELOAD_VLM2VEC}"
echo "[start_online_query_worker] EM2MEM_QUERY_STRICT_LOAD_ONLY=${EM2MEM_QUERY_STRICT_LOAD_ONLY}"
echo "[start_online_query_worker] EM2MEM_QUERY_SKIP_REINDEX=${EM2MEM_QUERY_SKIP_REINDEX}"
echo "[start_online_query_worker] EM2MEM_QUERY_USE_CACHED_HIPPORAG=${EM2MEM_QUERY_USE_CACHED_HIPPORAG}"
echo "[start_online_query_worker] EM2MEM_TEXT_EMBED_BACKEND=${EM2MEM_TEXT_EMBED_BACKEND:-local}"
echo "[start_online_query_worker] EM2MEM_TEXT_EMBED_URL=${EM2MEM_TEXT_EMBED_URL:-http://${EM2MEM_TEXT_EMBED_HOST:-127.0.0.1}:${EM2MEM_TEXT_EMBED_PORT:-18096}}"
echo "[start_online_query_worker] EM2MEM_PRELOAD_QUERY_SESSIONS=${EM2MEM_PRELOAD_QUERY_SESSIONS:-}"
echo "[start_online_query_worker] EM2MEM_PRELOAD_RECENT_MEMORY_READY=${EM2MEM_PRELOAD_RECENT_MEMORY_READY}"
echo "[start_online_query_worker] sessions_root=${LIGHTMEM_MEDIA_ROOT:-$PWD/runtime/online_sessions}"
echo "[start_online_query_worker] task_queue_root=$(dirname "${LIGHTMEM_MEDIA_ROOT:-$PWD/runtime/online_sessions}")/online_tasks/query"

exec python -m harnesses.em2mem_online.workers.query_worker "$@"
