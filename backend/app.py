#!/usr/bin/env python3
"""
Flask Backend для системы анализа заполняемости книжных полок
"""

import os
import json
import cv2
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import base64
from datetime import datetime
import shutil

from utils import get_model_info, process_video, generate_pdf_report
from shelf_occupancy import analyze_bookshelf_fill

app = Flask(__name__)
CORS(app)

# Конфигурация
UPLOAD_FOLDER = Path('uploads')
RESULTS_FOLDER = Path('results')
MODELS_FOLDER = Path('../models')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}
ALLOWED_MODEL_EXTENSIONS = {'pt'}

UPLOAD_FOLDER.mkdir(exist_ok=True)
RESULTS_FOLDER.mkdir(exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024

# Глобальное хранилище истории
HISTORY_FILE = RESULTS_FOLDER / 'history.json'


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def allowed_model_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_MODEL_EXTENSIONS


def load_history():
    """Загрузить историю запросов"""
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def save_history(entry):
    """Сохранить запись в историю"""
    history = load_history()
    history.append(entry)
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


@app.route('/api/models', methods=['GET'])
def get_models():
    """Получить список доступных моделей ТОЛЬКО из models/"""
    models = []
    seen_names = set()

    if not MODELS_FOLDER.exists():
        return jsonify({'models': []})

    for model_file in MODELS_FOLDER.rglob('*.pt'):
        relative_path = model_file.relative_to(MODELS_FOLDER)

        if len(relative_path.parts) > 1:
            model_name = relative_path.parts[0]
        else:
            model_name = model_file.stem

        if model_name in seen_names:
            continue

        seen_names.add(model_name)

        models.append({
            'name': model_name,
            'filename': model_file.name,
            'path': str(model_file.relative_to(MODELS_FOLDER.parent)),
            'size': model_file.stat().st_size
        })

    return jsonify({'models': models})


@app.route('/api/model-info/<path:model_path>', methods=['GET'])
def get_model_analysis(model_path):
    """Получить информацию о модели"""
    try:
        full_path = Path('..') / model_path

        if not full_path.exists():
            return jsonify({'error': 'Model not found'}), 404

        model = YOLO(str(full_path))
        info = get_model_info(model, str(full_path))

        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/upload-model', methods=['POST'])
def upload_model():
    """Загрузить свою модель в models/"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_model_file(file.filename):
            return jsonify({'error': 'Only .pt files allowed'}), 400

        filename = secure_filename(file.filename)
        model_name = filename.rsplit('.', 1)[0]

        model_dir = MODELS_FOLDER / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / filename
        file.save(model_path)

        return jsonify({
            'message': 'Model uploaded successfully',
            'model_name': model_name,
            'path': str(model_path.relative_to(MODELS_FOLDER.parent))
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/detect', methods=['POST'])
def detect():
    """Детекция на изображении или видео"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        model_path = request.form.get('model_path')
        conf_threshold = float(request.form.get('conf', 0.25))

        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400

        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_filename = f"{timestamp}_{filename}"
        filepath = UPLOAD_FOLDER / unique_filename
        file.save(filepath)

        full_model_path = Path('..') / model_path
        model = YOLO(str(full_model_path))

        file_ext = filename.rsplit('.', 1)[1].lower()

        if file_ext in {'png', 'jpg', 'jpeg'}:
            img = cv2.imread(str(filepath))

            analysis = analyze_bookshelf_fill(img, model, conf=conf_threshold, visualize=True)
            annotated = analysis["annotated_image_bgr"]

            result_filename = f"result_{unique_filename}"
            result_path = RESULTS_FOLDER / result_filename
            cv2.imwrite(str(result_path), annotated)

            _, buffer = cv2.imencode('.jpg', annotated)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            result_data = {
                'type': 'image',
                'timestamp': timestamp,
                'filename': filename,
                'model': model_path,

                'overall_books_count': analysis['overall_books_count'],
                'overall_fill_ratio': analysis['overall_fill_ratio'],
                'overall_fill_class': analysis['overall_fill_class'],
                'shelves': analysis['shelves'],

                'image': f"data:image/jpeg;base64,{img_base64}",
                'result_path': str(result_path)
            }

            save_history({
                'timestamp': datetime.now().isoformat(),
                'filename': filename,
                'model': model_path,
                'overall_books_count': analysis['overall_books_count'],
                'overall_fill_ratio': analysis['overall_fill_ratio'],
                'overall_fill_class': analysis['overall_fill_class'],
                'type': 'image'
            })

            filepath.unlink()

            return jsonify(result_data)

        elif file_ext in {'mp4', 'avi', 'mov'}:
            video_results = process_video(
                str(filepath),
                model,
                conf_threshold,
                RESULTS_FOLDER,
                unique_filename,
                analyze_bookshelf_fill
            )

            save_history({
                'timestamp': datetime.now().isoformat(),
                'filename': filename,
                'model': model_path,
                'avg_books': video_results['avg_books_count'],
                'avg_fill_ratio': video_results['avg_fill_ratio'],
                'frames_processed': video_results['frames_processed'],
                'type': 'video'
            })

            filepath.unlink()

            return jsonify(video_results)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/webcam-frame', methods=['POST'])
def webcam_frame():
    """Обработка кадра с веб-камеры"""
    try:
        data = request.get_json()
        image_data = data['frame'].split(',')[1]
        model_path = data['model_path']
        conf_threshold = float(data.get('conf', 0.25))

        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        full_model_path = Path('..') / model_path
        model = YOLO(str(full_model_path))

        analysis = analyze_bookshelf_fill(img, model, conf=conf_threshold, visualize=True)
        annotated = analysis["annotated_image_bgr"]

        _, buffer = cv2.imencode('.jpg', annotated)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'overall_books_count': analysis['overall_books_count'],
            'overall_fill_ratio': analysis['overall_fill_ratio'],
            'overall_fill_class': analysis['overall_fill_class'],
            'shelves': analysis['shelves'],
            'image': f"data:image/jpeg;base64,{img_base64}"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """Получить историю запросов"""
    history = load_history()
    return jsonify({'history': history})


@app.route('/api/history/clear', methods=['DELETE'])
def clear_history():
    """Очистить историю запросов"""
    try:
        if HISTORY_FILE.exists():
            HISTORY_FILE.unlink()
        return jsonify({'message': 'История очищена', 'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/export-pdf', methods=['POST'])
def export_pdf():
    """Экспорт отчета в PDF"""
    try:
        history = load_history()

        pdf_path = RESULTS_FOLDER / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        generate_pdf_report(history, str(pdf_path))

        return send_file(str(pdf_path), as_attachment=True)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/export-json', methods=['POST'])
def export_json():
    """Экспорт истории в JSON"""
    try:
        history = load_history()
        json_path = RESULTS_FOLDER / f"history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        return send_file(str(json_path), as_attachment=True)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
