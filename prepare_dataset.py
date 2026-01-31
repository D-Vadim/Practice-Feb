#!/usr/bin/env python3
# prepare_dataset.py
# Использование:
#   python prepare_dataset.py --src dataset --out dataset_split --val 0.1 --test 0.1 --dry_run
# Параметры: --src путь к вашей исходной папке (dataset/), где лежат images/ и labels/
#            --out путь к выходной структуре (будет created: out/train/images, out/train/labels, ...)

import argparse
from pathlib import Path
import random
import shutil
import math

IMAGE_EXTS = {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
LABEL_EXT = '.txt'

def parse_label_line(line: str):
    toks = line.strip().split()
    if len(toks) < 2:
        return None
    cls = toks[0]
    coords = toks[1:]
    try:
        floats = [float(x) for x in coords]
    except:
        return None
    if len(floats) == 4:
        return ('yolo', int(cls), floats)
    if len(floats) >= 6 and len(floats) % 2 == 0:
        return ('poly', int(cls), floats)
    return ('unknown', int(cls), floats)

def poly_to_yolo_bbox(poly_coords):
    xs = poly_coords[0::2]
    ys = poly_coords[1::2]
    min_x = min(xs); max_x = max(xs)
    min_y = min(ys); max_y = max(ys)
    xc = (min_x + max_x) / 2.0
    yc = (min_y + max_y) / 2.0
    w = max_x - min_x
    h = max_y - min_y
    return [xc, yc, w, h]

def convert_label_file_to_yolo(src_lbl: Path, dst_lbl: Path, dry_run=False):
    lines = src_lbl.read_text(encoding='utf-8').strip().splitlines()
    out_lines = []
    for line in lines:
        parsed = parse_label_line(line)
        if not parsed:
            continue
        typ, cls, vals = parsed
        if typ == 'yolo':
            out_lines.append(f"{cls} {vals[0]:.6f} {vals[1]:.6f} {vals[2]:.6f} {vals[3]:.6f}")
        elif typ == 'poly':
            bbox = poly_to_yolo_bbox(vals)
            out_lines.append(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}")
        else:
            continue
    if dry_run:
        return out_lines
    dst_lbl.write_text("\n".join(out_lines), encoding='utf-8')

def collect_images(src_dir: Path):
    imgs = []
    for p in sorted(src_dir.iterdir()):
        if p.suffix.lower() in IMAGE_EXTS and p.is_file():
            imgs.append(p)
    return imgs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='Исходная папка, где лежит images/ и labels/ (плоская структура)')
    parser.add_argument('--out', default='dataset_split', help='Папка вывода (train/valid/test создадутся)')
    parser.add_argument('--val', type=float, default=0.1)
    parser.add_argument('--test', type=float, default=0.1)
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    src = Path(args.src)
    imgs_dir = src / 'images'
    labels_dir = src / 'labels'
    if not imgs_dir.exists():
        raise SystemExit("Не найдена папка images/ в src")
    out = Path(args.out)
    random.seed(args.seed)

    imgs = collect_images(imgs_dir)
    n = len(imgs)
    print(f"Найдено {n} изображений")

    indices = list(range(n))
    random.shuffle(indices)
    n_test = max(1, int(n * args.test))
    n_val = max(1, int(n * args.val))
    n_train = n - n_val - n_test
    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train+n_val]
    test_idx = indices[n_train+n_val:]

    splits = [('train', train_idx), ('val', val_idx), ('test', test_idx)]

    for split_name, idxs in splits:
        images_out = out / split_name / 'images'
        labels_out = out / split_name / 'labels'
        if not args.dry_run:
            images_out.mkdir(parents=True, exist_ok=True)
            labels_out.mkdir(parents=True, exist_ok=True)
        print(f"{split_name}: {len(idxs)}")

        for i in idxs:
            img_path = imgs[i]
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            dst_img = images_out / img_path.name
            dst_lbl = labels_out / f"{img_path.stem}.txt"

            if args.dry_run:
                print(f"[DRY] copy {img_path} -> {dst_img}")
            else:
                shutil.copy2(img_path, dst_img)

            if lbl_path.exists():
                example_line = lbl_path.read_text(encoding='utf-8').splitlines()[0] if lbl_path.stat().st_size>0 else ""
                parsed = None
                if example_line:
                    parsed = parse_label_line(example_line)
                if parsed and parsed[0] == 'poly':
                    if args.dry_run:
                        print(f"[DRY] convert poly -> yolo {lbl_path} -> {dst_lbl}")
                    else:
                        convert_label_file_to_yolo(lbl_path, dst_lbl, dry_run=False)
                else:
                    if args.dry_run:
                        print(f"[DRY] copy label {lbl_path} -> {dst_lbl}")
                    else:
                        shutil.copy2(lbl_path, dst_lbl)
            else:
                if args.dry_run:
                    print(f"[DRY] write empty label {dst_lbl}")
                else:
                    dst_lbl.write_text("")

    print("Готово. Если dry_run=True — повторите с --dry_run отключенным для выполнения.")

if __name__ == '__main__':
    main()
