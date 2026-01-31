#!/bin/bash
# docker-entrypoint.sh

set -e

echo "🚀 Starting Bookshelf Occupancy Detection System..."

# Запуск backend
cd /app/backend
python app.py &

# Ожидание запуска backend
sleep 5

# Запуск frontend (production build)
cd /app/frontend
npx serve -s build -l 3000 &

echo "✅ System started!"
echo "📊 Backend API: http://localhost:5000"
echo "🌐 Frontend: http://localhost:3000"

# Держим контейнер активным
wait
