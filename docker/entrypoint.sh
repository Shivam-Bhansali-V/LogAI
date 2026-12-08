#!/bin/sh
# LogAI container modes: serve | analyze | evaluate | test
set -e
MODE="${1:-serve}"
shift || true
export PYTHONPATH=/app/src
case "$MODE" in
  serve)
    streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true &
    exec uvicorn logpulse.api.server:app --host 0.0.0.0 --port 8000
    ;;
  analyze)
    exec python scripts/run_pipeline.py --input /data/input --output /data/output --no-llm "$@"
    ;;
  evaluate)
    status=0
    for run in /data/output/*/; do
      [ -f "$run/run_meta.json" ] || continue
      python scripts/evaluate.py --run "$run" "$@" || status=1
    done
    exit $status
    ;;
  test)
    exec python -m pytest -q tests "$@"
    ;;
  *)
    echo "usage: serve | analyze [--max-lines N] | evaluate [--dataset ...] | test" >&2
    exit 2
    ;;
esac
