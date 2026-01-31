# Dockerfile
FROM python:3.10-slim

# Метаданные
LABEL maintainer="your-email@example.com"
LABEL description="Bookshelf Occupancy Detection System"

# Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Рабочая директория
WORKDIR /app

# Копирование requirements
COPY backend/requirements.txt /app/backend/
COPY frontend/package.json /app/frontend/

# Установка Python зависимостей
RUN pip install --no-cache-dir -r backend/requirements.txt

# Установка Node.js и зависимостей фронтенда
RUN apt-get update && apt-get install -y curl && \
    curl -fsSL https://deb.nodesource.com/setup_18.x | bash - && \
    apt-get install -y nodejs && \
    cd /app/frontend && npm install && \
    rm -rf /var/lib/apt/lists/*

# Копирование проекта
COPY . /app/

# Сборка фронтенда
RUN cd /app/frontend && npm run build

# Открываем порты
EXPOSE 5000 3000

# Скрипт запуска
COPY docker-entrypoint.sh /app/
RUN chmod +x /app/docker-entrypoint.sh

ENTRYPOINT ["/app/docker-entrypoint.sh"]
