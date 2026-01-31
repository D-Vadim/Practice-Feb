#!/usr/bin/env python3
"""
Утилиты для обработки данных
"""
import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import base64


def get_model_info(model, model_path):
    """Получить информацию о модели С МЕТРИКАМИ"""
    model_path = Path(model_path)

    # Определение имени модели
    parts = model_path.parts
    models_idx = -1
    for i, p in enumerate(parts):
        if p == 'models':
            models_idx = i
            break

    if models_idx >= 0 and len(parts) > models_idx + 1:
        model_name = parts[models_idx + 1]
    else:
        model_name = model_path.stem

    info = {
        'model_path': str(model_path),
        'model_name': model_name,
        'names': model.names if hasattr(model, 'names') else {},
    }

    # Параметры модели
    try:
        if hasattr(model, 'model'):
            total_params = sum(p.numel() for p in model.model.parameters())
            trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

            info['total_parameters'] = total_params
            info['trainable_parameters'] = trainable_params
            info['num_layers'] = len(list(model.model.modules()))
    except:
        pass

    # Поиск директории с результатами
    if 'weights' in model_path.parts:
        results_dir = model_path.parent.parent
    else:
        results_dir = model_path.parent

    # === МЕТРИКИ ===
    metrics_path = results_dir / 'results.csv'
    if metrics_path.exists():
        try:
            import pandas as pd
            df = pd.read_csv(metrics_path)
            df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)

            last_metrics = df.iloc[-1].to_dict()

            # Фильтруем нужные метрики
            key_metrics = {}
            for k, v in last_metrics.items():
                k_clean = k.strip()
                if k_clean in ['epoch']:
                    continue
                if isinstance(v, (int, float)) and not np.isnan(v):
                    key_metrics[k_clean] = float(v)

            info['training_metrics'] = key_metrics
        except Exception as e:
            info['training_metrics'] = None
            print(f"Error loading metrics: {e}")

    # === МАТРИЦА ОШИБОК ===
    info['charts'] = {}
    chart_path = results_dir / 'confusion_matrix.png'
    if chart_path.exists():
        try:
            with open(chart_path, 'rb') as f:
                img_data = base64.b64encode(f.read()).decode('utf-8')
                info['charts']['confusion_matrix'] = f"data:image/png;base64,{img_data}"
        except Exception as e:
            print(f"Error loading confusion_matrix.png: {e}")

    return info


def process_video(video_path, model, conf_threshold, output_dir, unique_filename, analyze_func):
    """Обработка видео"""
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Cannot open video file")

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    result_video_name = f"result_{unique_filename}"
    result_video_path = output_dir / result_video_name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(result_video_path), fourcc, fps, (width, height))

    frame_results = []
    frame_count = 0
    sample_rate = 5

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % sample_rate != 0:
            out.write(frame)
            continue

        analysis = analyze_func(frame, model, conf=conf_threshold, visualize=True)
        annotated = analysis["annotated_image_bgr"]

        frame_results.append({
            'frame': frame_count,
            'books_count': analysis['overall_books_count'],
            'fill_ratio': analysis['overall_fill_ratio'],
            'fill_class': analysis['overall_fill_class'],
        })

        out.write(annotated)

    cap.release()
    out.release()

    if frame_results:
        avg_books = np.mean([r['books_count'] for r in frame_results])
        avg_fill = np.mean([r['fill_ratio'] for r in frame_results])
    else:
        avg_books = avg_fill = 0

    return {
        'type': 'video',
        'frames_processed': len(frame_results),
        'total_frames': total_frames,
        'avg_books_count': round(avg_books, 2),
        'avg_fill_ratio': round(avg_fill, 4),
        'result_video_path': str(result_video_path),
        'frame_details': frame_results[:10]
    }


def generate_pdf_report(history, output_path):
    """Генерация PDF отчета с поддержкой UTF-8 (DejaVu Sans)"""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        # Поиск шрифта DejaVu Sans
        font_paths = [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',  # Linux
            'C:/Windows/Fonts/DejaVuSans.ttf',  # Windows
            '/System/Library/Fonts/Supplemental/DejaVuSans.ttf',  # macOS
            'DejaVuSans.ttf',  # Локально
        ]

        font_registered = False
        for font_path in font_paths:
            try:
                pdfmetrics.registerFont(TTFont('DejaVu', font_path))
                font_name = 'DejaVu'
                font_registered = True
                print(f"[PDF] Registered font: {font_path}")
                break
            except:
                continue

        if not font_registered:
            print("[PDF] Warning: DejaVu font not found, using Helvetica (no Cyrillic support)")
            font_name = 'Helvetica'

        doc = SimpleDocTemplate(str(output_path), pagesize=A4)
        elements = []
        styles = getSampleStyleSheet()

        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontName=font_name,
            fontSize=24,
            textColor=colors.HexColor('#134252'),
            spaceAfter=30,
            alignment=1
        )

        normal_style = ParagraphStyle(
            'CustomNormal',
            parent=styles['Normal'],
            fontName=font_name,
            fontSize=12,
        )

        elements.append(Paragraph("Отчет по анализу книжных полок", title_style))
        elements.append(Spacer(1, 0.3 * inch))

        summary_text = f"<b>Дата формирования:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>"
        summary_text += f"<b>Всего обработано:</b> {len(history)} запросов"
        elements.append(Paragraph(summary_text, normal_style))
        elements.append(Spacer(1, 0.3 * inch))

        if history:
            data = [['№', 'Дата', 'Файл', 'Книг', 'Заполненность', 'Класс']]

            for idx, entry in enumerate(history[-50:], 1):
                timestamp = entry.get('timestamp', '')[:19]
                filename = entry.get('filename', '')[:30]
                books = entry.get('overall_books_count', entry.get('avg_books', 0))
                fill = entry.get('overall_fill_ratio', entry.get('avg_fill_ratio', 0))
                fill_class = entry.get('overall_fill_class', entry.get('fill_class', 'N/A'))

                data.append([
                    str(idx),
                    timestamp,
                    filename,
                    str(books),
                    f"{fill:.1%}",
                    fill_class
                ])

            table = Table(data, colWidths=[0.5 * inch, 1.5 * inch, 2 * inch, 0.8 * inch, 1.2 * inch, 1.5 * inch])
            table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#20828D')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, -1), font_name),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('FONTSIZE', (0, 1), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black)
            ]))

            elements.append(table)

        doc.build(elements)
        return True

    except ImportError as e:
        print(f"[PDF] ReportLab not installed: {e}")
        # Текстовый fallback
        txt_path = str(output_path).replace('.pdf', '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("ОТЧЕТ ПО АНАЛИЗУ КНИЖНЫХ ПОЛОК\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Дата формирования: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Всего обработано: {len(history)} запросов\n\n")

            for idx, entry in enumerate(history, 1):
                f.write(f"\n{idx}. {entry.get('timestamp', 'N/A')}\n")
                f.write(f"   Файл: {entry.get('filename', 'N/A')}\n")
                f.write(f"   Книг: {entry.get('overall_books_count', entry.get('avg_books', 0))}\n")
                f.write(f"   Заполненность: {entry.get('overall_fill_ratio', entry.get('avg_fill_ratio', 0)):.2%}\n")
                f.write(f"   Класс: {entry.get('overall_fill_class', entry.get('fill_class', 'N/A'))}\n")

        return True
    except Exception as e:
        print(f"[PDF] Error generating PDF: {e}")
        raise
