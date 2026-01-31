# 📚 Bookshelf Occupancy Detection System

Система анализа заполненности книжных полок на основе компьютерного зрения с использованием YOLO и RT-DETR.

## 🎯 Описание проекта

Приложение автоматически определяет:
- **Количество книг** на полках
- **Процент заполненности** по горизонтали
- **Классификацию** (пусто, свободна, частично заполнена, заполнена, забита)
- **Детекцию на изображениях, видео и веб-камере**

### Технологии
- **Backend**: Flask + Python
- **Frontend**: React
- **ML Models**: YOLOv8, RT-DETR (Ultralytics)
- **CV**: OpenCV, NumPy

## Установка и запуск (1 способ)

```bash
cd backend
python app.py

cd ../frontend

# Установка зависимостей
npm install
npm start
```

## Установка и запуск (2 способ)

Сборка образа
```bash
docker-compose build
```
Запуск контейнера
```bash
docker-compose up -d
```
Проверка статуса
```bash
docker-compose ps
docker-compose logs -f
```
Остановка
```bash
docker-compose down
```
