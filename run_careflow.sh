#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Starting CareFlow FastAPI backend on http://localhost:8000 ..."
"${ROOT_DIR}/.venv/bin/uvicorn" backend.app.main:app --host 0.0.0.0 --port 8000 &
BACK_PID=$!

echo "Starting CareFlow Next.js dashboard on http://localhost:3000 ..."
cd "${ROOT_DIR}/frontend"
npm run start -- -p 3000 &
FRONT_PID=$!

trap 'kill ${BACK_PID} ${FRONT_PID} 2>/dev/null || true' EXIT
wait
