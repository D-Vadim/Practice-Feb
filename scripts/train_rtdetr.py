from ultralytics import RTDETR
import torch
import os
from pathlib import Path

# ========== КОНФИГУРАЦИЯ ==========
DATASET_YAML = "data.yaml"
OUTPUT_DIR = "models/RT-DETR"
MODEL_SIZE = "rtdetr-l.pt"
EPOCHS = 50
IMG_SIZE = 640
BATCH_SIZE = 16
PATIENCE = 5
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

print("=" * 60)
print(" ОБУЧЕНИЕ RT-DETR ДЛЯ ДЕТЕКЦИИ КНИГ")
print("=" * 60)
print(f"Модель: {MODEL_SIZE}")
print(f"Датасет: {DATASET_YAML}")
print(f"Эпохи: {EPOCHS}")
print(f"Размер изображения: {IMG_SIZE}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Устройство: {'GPU' if DEVICE == 0 else 'CPU'}")
print("=" * 60 + "\n")

# Проверка датасета
if not Path(DATASET_YAML).exists():
    print(f" ОШИБКА: Файл {DATASET_YAML} не найден!")
    print("\nСкачайте датасет:")
    print("python scripts/download_dataset.py")
    exit(1)

# ========== ЗАГРУЗКА МОДЕЛИ ==========
print(" Загрузка pretrained RT-DETR...")
model = RTDETR(MODEL_SIZE)

# ========== ОБУЧЕНИЕ ==========
print("\n Начало обучения...")
print("⏱  Примерное время: 20-30 минут на GPU, 2-3 часа на CPU\n")

results = model.train(
    data=DATASET_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,

    # Сохранение
    project=OUTPUT_DIR,
    name='weights',
    exist_ok=True,

    # Оптимизация
    patience=PATIENCE,
    save=True,
    save_period=5,

    # Визуализация
    plots=True,

    # Аугментации
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    degrees=3,
    translate=0.1,
    scale=0.3,
    mosaic=0.8,
    mixup=0.0,

    # Оптимизатор
    optimizer='AdamW',
    lr0=0.0001,
    lrf=0.01,

    # Скорость
    amp=True,
    workers=4,
)

# ========== ВАЛИДАЦИЯ ==========
print("\n Обучение завершено! Валидация...")
metrics = model.val()

print("\n" + "=" * 60)
print(" РЕЗУЛЬТАТЫ")
print("=" * 60)
print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")
print("=" * 60)

# ========== СОХРАНЕНИЕ ==========
best_model_path = Path(OUTPUT_DIR) / 'weights' / 'weights' / 'best.pt'
print(f"\n Лучшая модель: {best_model_path}")
print(f" Все файлы: {OUTPUT_DIR}/weights/")

print("\n Готово! Модель можно использовать в приложении.")
print(f"   Скопируйте {best_model_path} в models/RT-DETR/weights/best.pt")
