#!/usr/bin/env python3
# infer_and_analyze_shelves.py

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO
from tqdm import tqdm

import sys

sys.path.append('backend')
from backend.shelf_occupancy import analyze_bookshelf_fill


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to YOLO model .pt file')
    parser.add_argument('--src', required=True, help='Path to images directory')
    parser.add_argument('--out', default='results_shelves', help='Output directory')
    parser.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--save_vis', action='store_true', help='Save visualizations')
    args = parser.parse_args()

    model = YOLO(args.model)

    src = Path(args.src)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    vis_dir = out_dir / "vis"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    results_all = []

    for img_path in tqdm(list(src.glob('*'))):
        if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        analysis = analyze_bookshelf_fill(img, model, conf=args.conf, visualize=args.save_vis)

        row = {
            "image": img_path.name,
            "shelf_count": analysis["shelf_count"],
            "overall_books_count": analysis["overall_books_count"],
            "overall_fill_ratio": analysis["overall_fill_ratio"],
            "overall_fill_class": analysis["overall_fill_class"],
            "shelves": analysis["shelves"],
        }
        results_all.append(row)

        if args.save_vis:
            out_img = analysis["annotated_image_bgr"]
            cv2.imwrite(str(vis_dir / img_path.name), out_img)

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results_all, f, indent=2, ensure_ascii=False)

    print(f"\n Saved to {out_dir / 'results.json'}")

    # Статистика
    print("\n Статистика:")
    print(f"  Обработано изображений: {len(results_all)}")
    print(f"  Средняя заполненность: {np.mean([r['overall_fill_ratio'] for r in results_all]):.2%}")
    print(f"  Среднее количество полок: {np.mean([r['shelf_count'] for r in results_all]):.1f}")
    print(f"  Среднее количество книг: {np.mean([r['overall_books_count'] for r in results_all]):.1f}")


if __name__ == "__main__":
    import numpy as np

    main()
