# backend/shelf_occupancy.py
# Анализ заполняемости по полкам/шкафу на основе bbox книг

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np


def classify_fill_ratio(book_count: int, fill_ratio: float) -> str:
    """
    Классификация заполненности полки:
    < 3% → пусто
    3-20% → практически свободна
    20-60% → частично заполнена
    60-85% → заполнена
    >= 85% → забита полностью
    """
    if book_count <= 0 or fill_ratio < 0.03:
        return "Пусто"
    if fill_ratio < 0.20:
        return "Практически свободна"
    if fill_ratio < 0.60:
        return "Частично заполнена"
    if fill_ratio < 0.85:
        return "Заполнена"
    return "Забита полностью"


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def xc(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def yc(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass
class ROI:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def h(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.w * self.h


def _clamp_roi(roi: ROI, W: int, H: int) -> ROI:
    """Обрезка ROI по границам изображения"""
    return ROI(
        x1=int(np.clip(roi.x1, 0, max(0, W - 1))),
        y1=int(np.clip(roi.y1, 0, max(0, H - 1))),
        x2=int(np.clip(roi.x2, 0, W)),
        y2=int(np.clip(roi.y2, 0, H)),
    )


def compute_iou(box1: Box, box2: Box) -> float:
    """Вычисление IoU между двумя боксами"""
    x1 = max(box1.x1, box2.x1)
    y1 = max(box1.y1, box2.y1)
    x2 = min(box1.x2, box2.x2)
    y2 = min(box1.y2, box2.y2)

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)

    area1 = box1.area
    area2 = box2.area
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def non_max_suppression(boxes: List[Box], iou_threshold: float = 0.4) -> List[Box]:
    """
    NMS для удаления перекрывающихся боксов.
    Оставляем боксы с наибольшей уверенностью.
    """
    if not boxes:
        return []

    # Сортировка по уверенности (убывание)
    sorted_boxes = sorted(boxes, key=lambda b: b.conf, reverse=True)

    keep = []

    while sorted_boxes:
        current = sorted_boxes.pop(0)
        keep.append(current)

        sorted_boxes = [
            box for box in sorted_boxes
            if compute_iou(current, box) < iou_threshold
        ]

    return keep


def yolo_result_to_boxes(yolo_result, conf_min: float) -> List[Box]:
    """Конвертация YOLO результата в список Box"""
    boxes: List[Box] = []
    if yolo_result.boxes is None:
        return boxes

    for b in yolo_result.boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        conf = float(b.conf[0]) if b.conf is not None else 0.0
        if conf < conf_min:
            continue
        boxes.append(Box(float(x1), float(y1), float(x2), float(y2), conf))
    return boxes


def filter_book_boxes(
        boxes: List[Box],
        img_shape: Tuple[int, int, int],
        min_height_px: int = 15,
        min_width_px: int = 5,
        min_area_px: int = 100,
) -> List[Box]:
    """
    Фильтрация bbox книг - убираем только явный мусор.
    """
    H, W = img_shape[:2]
    out: List[Box] = []

    for bx in boxes:
        if bx.h < min_height_px:
            continue
        if bx.w < min_width_px:
            continue
        if bx.area < min_area_px:
            continue

        out.append(bx)

    return out


def estimate_global_books_bounds(boxes: List[Box], W: int, H: int, pad_frac: float = 0.05) -> Optional[ROI]:
    """
    Общая область шкафа по всем книгам (min/max по x и y).
    """
    if not boxes:
        return None

    x1 = min(b.x1 for b in boxes)
    y1 = min(b.y1 for b in boxes)
    x2 = max(b.x2 for b in boxes)
    y2 = max(b.y2 for b in boxes)

    pad_x = int((x2 - x1) * pad_frac)
    pad_y = int((y2 - y1) * pad_frac)

    roi = ROI(int(x1) - pad_x, int(y1) - pad_y, int(x2) + pad_x, int(y2) + pad_y)
    return _clamp_roi(roi, W, H)


def cluster_boxes_into_shelves(
        boxes: List[Box],
        img_shape: Tuple[int, int, int],
        gap_factor: float = 0.8,
        min_books_per_shelf: int = 1,
) -> List[List[Box]]:
    """
    Группировка bbox в полки по вертикали (y-центры).
    """
    if not boxes:
        return []

    H, W = img_shape[:2]
    heights = np.array([b.h for b in boxes], dtype=np.float32)
    med_h = float(np.median(heights)) if len(heights) > 0 else max(30.0, H * 0.1)
    gap_px = max(20.0, gap_factor * med_h)

    boxes_sorted = sorted(boxes, key=lambda b: b.yc)

    clusters: List[List[Box]] = []
    cur: List[Box] = [boxes_sorted[0]]
    cur_median_y = boxes_sorted[0].yc

    for b in boxes_sorted[1:]:
        cur_median_y = float(np.median([x.yc for x in cur]))

        if abs(b.yc - cur_median_y) <= gap_px:
            cur.append(b)
        else:
            clusters.append(cur)
            cur = [b]

    clusters.append(cur)

    clusters = [c for c in clusters if len(c) >= min_books_per_shelf]

    for c in clusters:
        c.sort(key=lambda b: b.xc)

    return clusters

'''
def estimate_shelf_roi(
        shelf_boxes: List[Box],
        global_roi: ROI,
        img_shape: Tuple[int, int, int],
        y_quantile_top: float = 0.05,
        y_quantile_bottom: float = 0.95,
        y_pad_frac: float = 0.12,
) -> ROI:
    """
    ROI одной полки с учетом глобальной ширины шкафа.
    """
    H, W = img_shape[:2]

    y1s = np.array([b.y1 for b in shelf_boxes], dtype=np.float32)
    y2s = np.array([b.y2 for b in shelf_boxes], dtype=np.float32)

    y_top = float(np.quantile(y1s, y_quantile_top))
    y_bottom = float(np.quantile(y2s, y_quantile_bottom))

    shelf_h = max(1.0, y_bottom - y_top)
    pad = int(shelf_h * y_pad_frac)

    # По X используем ТОЛЬКО диапазон книг на этой полке
    x1 = min(b.x1 for b in shelf_boxes)
    x2 = max(b.x2 for b in shelf_boxes)

    # Небольшой паддинг по X
    x_pad = int((x2 - x1) * 0.05)

    roi = ROI(
        x1=int(x1) - x_pad,
        y1=int(y_top) - pad,
        x2=int(x2) + x_pad,
        y2=int(y_bottom) + pad,
    )
    return _clamp_roi(roi, W, H)
'''


def estimate_shelf_roi(
        shelf_boxes: List[Box],
        global_roi: ROI,
        img_shape: Tuple[int, int, int],
        y_quantile_top: float = 0.05,
        y_quantile_bottom: float = 0.95,
        y_pad_frac: float = 0.12,
        use_full_width: bool = True,  # <-- НОВЫЙ ПАРАМЕТР
) -> ROI:
    """
    ROI одной полки.
    """
    H, W = img_shape[:2]

    # ===== ПО ВЕРТИКАЛИ (Y) =====
    y1s = np.array([b.y1 for b in shelf_boxes], dtype=np.float32)
    y2s = np.array([b.y2 for b in shelf_boxes], dtype=np.float32)

    y_top = float(np.quantile(y1s, y_quantile_top))
    y_bottom = float(np.quantile(y2s, y_quantile_bottom))

    shelf_h = max(1.0, y_bottom - y_top)
    pad = int(shelf_h * y_pad_frac)

    # ===== ПО ГОРИЗОНТАЛИ (X) =====
    if use_full_width:
        x1 = 0
        x2 = W
    else:
        x1 = min(b.x1 for b in shelf_boxes)
        x2 = max(b.x2 for b in shelf_boxes)

    roi = ROI(
        x1=x1,
        y1=int(y_top) - pad,
        x2=x2,
        y2=int(y_bottom) + pad,
    )
    return _clamp_roi(roi, W, H)


def compute_fill_ratio_horizontal(
        boxes: List[Box],
        roi: ROI,
) -> float:
    """
    Заполненность полки.
    Считаем покрытие по оси X в пределах ROI.
    """
    if roi.w <= 0:
        return 0.0

    # Создаём 1D массив покрытия по X
    coverage = np.zeros(roi.w, dtype=np.uint8)

    for b in boxes:
        ix1 = max(int(b.x1), roi.x1)
        ix2 = min(int(b.x2), roi.x2)

        if ix2 <= ix1:
            continue

        rx1 = ix1 - roi.x1
        rx2 = ix2 - roi.x1

        rx1 = int(np.clip(rx1, 0, roi.w))
        rx2 = int(np.clip(rx2, 0, roi.w))

        if rx2 <= rx1:
            continue

        coverage[rx1:rx2] = 1

    filled_px = int(coverage.sum())
    total_px = roi.w

    if total_px <= 0:
        return 0.0

    return float(filled_px) / float(total_px)


def _draw_transparent_rect(img, roi: ROI, color=(255, 200, 0), alpha=0.15):
    """Полупрозрачный прямоугольник для визуализации полки"""
    overlay = img.copy()
    cv2.rectangle(overlay, (roi.x1, roi.y1), (roi.x2, roi.y2), color, thickness=-1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def analyze_bookshelf_fill(
        img_bgr,
        yolo_model,
        conf: float = 0.25,
        visualize: bool = True,
) -> Dict:
    """
    Главная функция анализа заполняемости книжного шкафа.
    """
    H, W = img_bgr.shape[:2]

    # 1. Детекция YOLO
    yres = yolo_model.predict(source=img_bgr, conf=conf, verbose=False)[0]
    raw_boxes = yolo_result_to_boxes(yres, conf_min=conf)

    print(f"[DEBUG] Raw boxes detected: {len(raw_boxes)}")

    # 2. Фильтрация
    boxes = filter_book_boxes(raw_boxes, img_bgr.shape)

    print(f"[DEBUG] After filtering: {len(boxes)}")

    # 3. NMS для удаления перекрытий (IoU 0.4)
    boxes = non_max_suppression(boxes, iou_threshold=0.4)

    print(f"[DEBUG] After NMS: {len(boxes)}")

    if not boxes:
        out = {
            "overall_books_count": 0,
            "overall_fill_ratio": 0.0,
            "overall_fill_class": "нет книг",
            "shelves": [],
        }
        if visualize:
            out["annotated_image_bgr"] = img_bgr
        return out

    # 4. Глобальная область
    global_roi = estimate_global_books_bounds(boxes, W=W, H=H)

    # 5. Кластеризация
    clusters = cluster_boxes_into_shelves(boxes, img_bgr.shape)

    print(f"[DEBUG] Shelves detected: {len(clusters)}")

    if not clusters:
        clusters = [boxes]

    shelves_out = []
    annotated = img_bgr.copy() if visualize else None

    total_weighted_fill = 0.0
    total_width = 0
    total_books = 0

    # 6. Анализ каждой полки
    for i, shelf_boxes in enumerate(clusters, start=1):
        roi = estimate_shelf_roi(shelf_boxes, global_roi, img_bgr.shape, use_full_width=True)

        # ЗАПОЛНЕННОСТЬ
        fill_ratio = compute_fill_ratio_horizontal(shelf_boxes, roi)

        books_count = len(shelf_boxes)
        fill_class = classify_fill_ratio(books_count, fill_ratio)

        shelves_out.append({
            "index": i,
            "roi": [roi.x1, roi.y1, roi.x2, roi.y2],
            "books_count": books_count,
            "fill_ratio": round(float(fill_ratio), 4),
            "fill_class": fill_class,
        })

        total_books += books_count
        total_weighted_fill += fill_ratio * roi.w
        total_width += roi.w

        # Визуализация
        if visualize and annotated is not None:
            # Полупрозрачный фон полки
            _draw_transparent_rect(annotated, roi, color=(255, 200, 0), alpha=0.15)

            # Граница полки
            cv2.rectangle(annotated, (roi.x1, roi.y1), (roi.x2, roi.y2), (255, 200, 0), 2)

            # Bbox каждой книги (БЕЗ ЦИФР)
            for b in shelf_boxes:
                cv2.rectangle(
                    annotated,
                    (int(b.x1), int(b.y1)),
                    (int(b.x2), int(b.y2)),
                    (0, 255, 0),
                    2
                )

    # 7. Общая заполненность
    overall_fill = (total_weighted_fill / total_width) if total_width > 0 else 0.0
    overall_class = classify_fill_ratio(total_books, overall_fill)

    out = {
        "overall_books_count": int(total_books),
        "overall_fill_ratio": round(float(overall_fill), 4),
        "overall_fill_class": overall_class,
        "shelves": shelves_out,
    }

    if visualize:
        out["annotated_image_bgr"] = annotated

    return out
