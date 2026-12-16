#!/usr/bin/env bash
# Start the API in the background, wait until it answers /health (models loaded), then run the dashboard
# in the foreground on the Space's public port. If the API dies, the container exits so Spaces restarts it.
set -euo pipefail

API_PORT="${API_PORT:-8000}"
APP_PORT="${PORT:-7860}"

uvicorn disasterlens.api.main:app --host 127.0.0.1 --port "${API_PORT}" &
API_PID=$!

python - "${API_PORT}" <<'EOF'
import sys, time, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/health"
for _ in range(300):  # up to ~5 minutes for the three models to load on a cold CPU
    try:
        urllib.request.urlopen(url, timeout=2)
        print("API ready", flush=True)
        sys.exit(0)
    except Exception:
        time.sleep(1)
sys.exit("API did not become ready")
EOF

# XSRF/CORS off: Spaces serve the app inside an iframe on another origin, which breaks uploads otherwise.
streamlit run app/streamlit_app.py \
  --server.port "${APP_PORT}" --server.address 0.0.0.0 --server.headless true \
  --server.enableXsrfProtection false --server.enableCORS false \
  --browser.gatherUsageStats false --client.toolbarMode minimal &
APP_PID=$!

wait -n "${API_PID}" "${APP_PID}"
exit 1
