#!/usr/bin/env python3
# train_yolo.py
# Пример: `python train_yolo.py --data data.yaml --model yolov8n.pt --epochs 50 --img 640 --batch 16`

import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data.yaml', help='path to data yaml')
    parser.add_argument('--model', default='yolov8n.pt', help='pretrained model weights or model name')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--img', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--device', default=None)  # '0' или 'cpu'
    args = parser.parse_args()

    model = YOLO(args.model)  # load a pretrained model
    # train
    model.train(data=args.data, epochs=args.epochs, imgsz=args.img, batch=args.batch, device=args.device)
    print("Training finished.")

if __name__ == '__main__':
    main()

# python train_yolo.py --data data.yaml --model yolov8n.pt --epochs 50 --img 640 --batch 16
