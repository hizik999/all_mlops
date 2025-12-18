# perf_analyzer для тритона

## команда для визуализации
```
python3 visualize_yolo.py --image ../images_tests/test2.jpg --output ../image_tests/test2_vis.jpg   
```

## вставка скрипта с тестами
```
cat << 'EOF' > /workspace/run_perf.sh
#!/usr/bin/env bash
set -euo pipefail

# triton grpc 
SERVER_URL="mlops_triton-triton-1:8001"

MODELS=("yolo_det" "yolo_seg" "yolo_ensemble")
BATCHES=(1 4 8 16)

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

    # файлы логов
    CSV_FILE="${LOG_DIR}/${MODEL}_b${BATCH}.csv"
    TXT_FILE="${LOG_DIR}/perf_${MODEL}_b${BATCH}.txt"
    echo "  -> CSV: ${CSV_FILE}"
    echo "  -> LOG: ${TXT_FILE}"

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

```

## запуск тестирования 

```
docker compose exec mlops_triton-triton_sdk-1 /workspace/run_perf.sh
```

## вывод

## обращение к серверу инференса
```
curl -X POST "http://localhost:8080/infer_batch" \                                           
  -F "images=@test1.jpg" \
  -F "images=@test2.jpg" | jq .
 >> output.txt
```