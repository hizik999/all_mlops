cat << 'EOF' > /workspace/run_perf.sh
#!/usr/bin/env bash
set -euo pipefail

# Triton gRPC endpoint (имя/порт из docker-compose)
SERVER_URL="mlops_triton-triton-1:8001"

# Какие модели гоняем
MODELS=("yolo_det" "yolo_seg" "yolo_ensemble")

# Какие batch size тестируем
BATCHES=(1 4 8 16)

# Куда складываем логи
LOG_DIR="/workspace/perf_logs"
mkdir -p "${LOG_DIR}"

for MODEL in "${MODELS[@]}"; do
  for BATCH in "${BATCHES[@]}"; do
    echo "===== MODEL: ${MODEL}, BATCH: ${BATCH} ====="

    # Правильный --shape для каждой модели
    if [ "${MODEL}" = "yolo_seg" ]; then
      SHAPE_ARG="--shape input:3,640,640"
    else
      SHAPE_ARG="--shape images:3,640,640"
    fi

    # Файлы для логов
    CSV_FILE="${LOG_DIR}/${MODEL}_b${BATCH}.csv"
    TXT_FILE="${LOG_DIR}/perf_${MODEL}_b${BATCH}.txt"

    echo "  -> CSV: ${CSV_FILE}"
    echo "  -> LOG: ${TXT_FILE}"

    # Запускаем perf_analyzer
    perf_analyzer \
      -m "${MODEL}" \
      -i grpc \
      -u "${SERVER_URL}" \
      -b "${BATCH}" \
      ${SHAPE_ARG} \
      --concurrency-range 1:8 \
      --measurement-interval 2000 \
      --stability-percentage 20 \
      --max-trials 20 \
      -f "${CSV_FILE}" \
      > "${TXT_FILE}" 2>&1 || echo "perf_analyzer FAILED for ${MODEL}, batch ${BATCH} (см. ${TXT_FILE})"

    echo
  done
done

echo "=== DONE. Результаты в ${LOG_DIR} ==="
EOF

chmod +x /workspace/run_perf.sh
