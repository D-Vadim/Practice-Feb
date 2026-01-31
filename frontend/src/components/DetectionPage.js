import React, { useState, useRef, useEffect } from 'react';
import FileUploader from './FileUploader';
import { detectOnFile, detectOnWebcamFrame } from '../api/api';
import './DetectionPage.css';

function DetectionPage({ models, selectedModel, onModelChange }) {
  const [mode, setMode] = useState('upload');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [error, setError] = useState(null);

  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamStats, setWebcamStats] = useState(null);

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const intervalRef = useRef(null);

  useEffect(() => {
    return () => stopWebcam();
  }, []);

  const handleFileUpload = async (files) => {
    if (!selectedModel || !files || files.length === 0) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const data = await detectOnFile(files[0], selectedModel, confThreshold);
      setResult(data);
    } catch (err) {
      setError(err?.message || 'Ошибка при обработке файла');
    } finally {
      setLoading(false);
    }
  };

  const startWebcam = async () => {
    try {
      if (!selectedModel) return;

      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
      });

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        streamRef.current = stream;
        setWebcamActive(true);

        intervalRef.current = setInterval(processWebcamFrame, 600);
      }
    } catch (err) {
      setError('Не удалось получить доступ к веб-камере: ' + err.message);
    }
  };

  const stopWebcam = () => {
    if (intervalRef.current) clearInterval(intervalRef.current);

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
    }

    if (videoRef.current) videoRef.current.srcObject = null;

    setWebcamActive(false);
    setWebcamStats(null);
  };

  const processWebcamFrame = async () => {
    if (!videoRef.current || !canvasRef.current || !selectedModel) return;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');

    if (!video.videoWidth || !video.videoHeight) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);

    const frameData = canvas.toDataURL('image/jpeg');

    try {
      const data = await detectOnWebcamFrame(frameData, selectedModel, confThreshold);
      setWebcamStats(data);

      if (data.image) {
        const img = new Image();
        img.onload = () => ctx.drawImage(img, 0, 0);
        img.src = data.image;
      }
    } catch (err) {
      console.error('Webcam frame error:', err);
    }
  };

  const selectedModelName = (() => {
    const m = models.find((x) => x.path === selectedModel);
    return m ? m.name : (selectedModel || '');
  })();

  return (
    <div className="detection-page">
      <div className="page-header">
        <h2>Детекция и заполненность полок</h2>
        <p>Заполненность считается по горизонтали на основе обнаруженных книг.</p>
      </div>

      <div className="card model-selector">
        <label htmlFor="model-select">Модель:</label>
        <select
          id="model-select"
          className="form-control"
          value={selectedModel || ''}
          onChange={(e) => onModelChange(e.target.value)}
        >
          {models.map((m) => (
            <option key={m.path} value={m.path}>
              {m.name} ({(m.size / 1024 / 1024).toFixed(2)} MB)
            </option>
          ))}
        </select>

        <div className="model-hint">
          Выбрана: <b>{selectedModelName}</b>
        </div>

        <label htmlFor="conf-slider" style={{ marginTop: '1rem' }}>
          Порог уверенности: {confThreshold.toFixed(2)}
        </label>
        <input
          id="conf-slider"
          type="range"
          min="0.05"
          max="0.90"
          step="0.05"
          value={confThreshold}
          onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
          className="slider"
        />
      </div>

      <div className="mode-switcher">
        <button
          className={`btn ${mode === 'upload' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => {
            setMode('upload');
            stopWebcam();
          }}
        >
          Загрузка файла
        </button>
        <button
          className={`btn ${mode === 'webcam' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setMode('webcam')}
        >
          Веб-камера
        </button>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {mode === 'upload' && (
        <div className="upload-section">
          <FileUploader onFilesSelected={handleFileUpload} disabled={loading || !selectedModel} />

          {loading && (
            <div className="loading-state">
              <div className="spinner"></div>
              <p>Обработка...</p>
            </div>
          )}

          {result && (
            <div className="results-container">
              <div className="card">
                <h3>Результаты</h3>

                <div className="stats-grid">
                  <div className="stat-card">
                    <span className="stat-label">Книг (всего):</span>
                    <span className="stat-value">{result.overall_books_count ?? 0}</span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-label">Заполненность:</span>
                    <span className="stat-value">{((result.overall_fill_ratio ?? 0) * 100).toFixed(1)}%</span>
                  </div>
                  <div className="stat-card">
                    <span className="stat-label">Класс:</span>
                    <span className="stat-value">{result.overall_fill_class || '—'}</span>
                  </div>
                </div>

                {Array.isArray(result.shelves) && result.shelves.length > 0 && (
                  <details className="detections-details" style={{ marginTop: '1rem' }}>
                    <summary>Детали по рядам ({result.shelves.length})</summary>
                    <div className="shelves-list">
                      {result.shelves.map((s) => (
                        <div key={s.index} className="shelf-item">
                          <div>Ряд #{s.index}</div>
                          <div>Книг: {s.books_count}</div>
                          <div>Заполненность: {(s.fill_ratio * 100).toFixed(1)}%</div>
                          <div>{s.fill_class}</div>
                        </div>
                      ))}
                    </div>
                  </details>
                )}

                {result.type === 'image' && result.image && (
                  <div className="result-image">
                    <img src={result.image} alt="Результат" />
                  </div>
                )}

                {result.type === 'video' && (
                  <div className="video-results">
                    <p>Видео обработано: {result.frames_processed} кадров из {result.total_frames}</p>
                    <p>Результат сохранён: {result.result_video_path}</p>
                    <p>Средняя заполненность: {(result.avg_fill_ratio * 100).toFixed(1)}%</p>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {mode === 'webcam' && (
        <div className="webcam-section">
          <div className="webcam-controls">
            {!webcamActive ? (
              <button className="btn btn-primary" onClick={startWebcam} disabled={!selectedModel}>
                Запустить веб-камеру
              </button>
            ) : (
              <button className="btn btn-secondary" onClick={stopWebcam}>
                Остановить
              </button>
            )}
          </div>

          <div className="webcam-container">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              className="webcam-video"
              style={{ display: webcamActive ? 'none' : 'block' }}
            />
            <canvas
              ref={canvasRef}
              className="webcam-canvas"
              style={{ display: webcamActive ? 'block' : 'none' }}
            />
          </div>

          {webcamStats && (
            <div className="card webcam-stats">
              <h3>Статистика в реальном времени</h3>
              <div className="stats-grid">
                <div className="stat-card">
                  <span className="stat-label">Книг:</span>
                  <span className="stat-value">{webcamStats.overall_books_count ?? 0}</span>
                </div>
                <div className="stat-card">
                  <span className="stat-label">Заполненность:</span>
                  <span className="stat-value">
                    {((webcamStats.overall_fill_ratio ?? 0) * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="stat-card">
                  <span className="stat-label">Класс:</span>
                  <span className="stat-value">{webcamStats.overall_fill_class || '—'}</span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default DetectionPage;
