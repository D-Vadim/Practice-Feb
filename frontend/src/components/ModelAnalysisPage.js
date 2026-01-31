import React, { useState, useEffect } from 'react';
import { getModelInfo, getHistory, clearHistory, uploadModel, exportToJSON, exportToPDF } from '../api/api';
import './ModelAnalysisPage.css';

function ModelAnalysisPage({ models, selectedModel, onModelChange, onModelsReload }) {
  const [modelInfo, setModelInfo] = useState(null);
  const [history, setHistory] = useState([]);
  const [loadingModel, setLoadingModel] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [uploadingModel, setUploadingModel] = useState(false);
  const [error, setError] = useState(null);

  const loadModelInfo = async () => {
    if (!selectedModel) return;
    try {
      setLoadingModel(true);
      setError(null);
      const data = await getModelInfo(selectedModel);
      setModelInfo(data);
    } catch (err) {
      setError('Ошибка загрузки информации о модели: ' + (err?.message || err));
    } finally {
      setLoadingModel(false);
    }
  };

  const loadHistory = async () => {
    try {
      setLoadingHistory(true);
      const data = await getHistory();
      setHistory(data.history || []);
    } catch (err) {
      setError('Ошибка загрузки истории: ' + (err?.message || err));
    } finally {
      setLoadingHistory(false);
    }
  };

  useEffect(() => {
    loadHistory();
  }, []);

  useEffect(() => {
    loadModelInfo();
  }, [selectedModel]);

  const handleClearHistory = async () => {
    const ok = window.confirm('Очистить историю запросов?');
    if (!ok) return;

    try {
      await clearHistory();
      await loadHistory();
    } catch (err) {
      setError('Ошибка очистки истории: ' + (err?.message || err));
    }
  };

  const handleUploadModel = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.name.endsWith('.pt')) {
      setError('Только файлы .pt разрешены');
      return;
    }

    try {
      setUploadingModel(true);
      setError(null);
      await uploadModel(file);
      alert('Модель успешно загружена!');

      if (onModelsReload) {
        await onModelsReload();
      }
    } catch (err) {
      setError('Ошибка загрузки модели: ' + (err?.message || err));
    } finally {
      setUploadingModel(false);
      e.target.value = '';
    }
  };

  const selectedModelName = (() => {
    const m = models.find((x) => x.path === selectedModel);
    return m ? m.name : (selectedModel || '');
  })();

  const metrics = modelInfo?.training_metrics || null;
  const charts = modelInfo?.charts || {};

  // Метрики для прогресс-баров (precision, recall, mAP)
  const keyMetrics = metrics ? {
    'Precision': metrics['metrics/precision(B)'] || metrics['precision'] || null,
    'Recall': metrics['metrics/recall(B)'] || metrics['recall'] || null,
    'mAP50': metrics['metrics/mAP50(B)'] || metrics['mAP50'] || null,
    'mAP50-95': metrics['metrics/mAP50-95(B)'] || metrics['mAP50-95'] || null,
  } : {};

  return (
    <div className="model-analysis-page">
      <div className="page-header">
        <h2>Модель и история</h2>
        <p>Характеристики модели и история запросов</p>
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

        <div className="upload-model-section">
          <label htmlFor="upload-model-input" className="btn btn-secondary" style={{ marginTop: '1rem', cursor: 'pointer' }}>
            {uploadingModel ? 'Загрузка...' : 'Загрузить свою модель (.pt)'}
          </label>
          <input
            id="upload-model-input"
            type="file"
            accept=".pt"
            onChange={handleUploadModel}
            disabled={uploadingModel}
            style={{ display: 'none' }}
          />
          <p className="upload-hint">Модель будет сохранена в папку models/ с именем файла</p>
        </div>
      </div>

      {error && <div className="alert alert-error">{error}</div>}

      {loadingModel && (
        <div className="loading-state">
          <div className="spinner"></div>
          <p>Загрузка информации о модели...</p>
        </div>
      )}

      {modelInfo && (
        <div className="card model-info-card">
          <h3>📊 Характеристики модели</h3>

          <div className="info-grid">
            <div className="info-item">
              <span className="info-label">Имя:</span>
              <span className="info-value">{selectedModelName}</span>
            </div>
            {!!modelInfo.total_parameters && (
              <div className="info-item">
                <span className="info-label">Параметров:</span>
                <span className="info-value">{modelInfo.total_parameters.toLocaleString('ru-RU')}</span>
              </div>
            )}
            {!!modelInfo.num_layers && (
              <div className="info-item">
                <span className="info-label">Слоёв:</span>
                <span className="info-value">{modelInfo.num_layers}</span>
              </div>
            )}
          </div>

          {Object.keys(keyMetrics).length > 0 && (
            <div className="metrics-section">
              <h4>Ключевые метрики</h4>
              <div className="metrics-bars">
                {Object.entries(keyMetrics).map(([name, value]) => {
                  if (value === null || value === undefined) return null;
                  const percentage = Math.min(100, Math.max(0, value * 100));
                  return (
                    <div key={name} className="metric-bar-item">
                      <div className="metric-bar-label">
                        <span>{name}</span>
                        <span className="metric-bar-value">{value.toFixed(3)}</span>
                      </div>
                      <div className="metric-bar-background">
                        <div
                          className="metric-bar-fill"
                          style={{ width: `${percentage}%` }}
                        ></div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {charts.confusion_matrix && (
            <div className="charts-section">
              <h4>Матрица ошибок</h4>
              <div className="chart-card">
                <img className="chart-img" src={charts.confusion_matrix} alt="Матрица ошибок" />
              </div>
            </div>
          )}
        </div>
      )}

      <div className="card history-table-container">
        <div className="history-header">
          <h3>История запросов</h3>
          <div className="history-actions">
            <button className="btn btn-secondary" onClick={exportToJSON}>
              Экспорт JSON
            </button>
            <button className="btn btn-secondary" onClick={exportToPDF}>
              Экспорт PDF
            </button>
            <button className="btn btn-danger" onClick={handleClearHistory}>
              Очистить историю
            </button>
          </div>
        </div>

        {loadingHistory ? (
          <div className="loading-state" style={{ padding: '1rem 0' }}>
            <div className="spinner"></div>
            <p>Загрузка истории...</p>
          </div>
        ) : history.length === 0 ? (
          <div className="empty-state">История пуста.</div>
        ) : (
          <div className="table-wrapper">
            <table className="history-table">
              <thead>
                <tr>
                  <th>Дата</th>
                  <th>Файл</th>
                  <th>Модель</th>
                  <th>Книг</th>
                  <th>Заполненность</th>
                  <th>Класс</th>
                </tr>
              </thead>
              <tbody>
                {history.slice().reverse().slice(0, 50).map((h, idx) => (
                  <tr key={idx}>
                    <td>{new Date(h.timestamp).toLocaleString('ru-RU')}</td>
                    <td title={h.filename}>{h.filename}</td>
                    <td title={h.model}>
                      {(() => {
                        const m = models.find((x) => x.path === h.model);
                        return m ? m.name : (h.model?.split('/').pop() || h.model);
                      })()}
                    </td>
                    <td>{h.overall_books_count ?? h.avg_books ?? 0}</td>
                    <td>{(((h.overall_fill_ratio ?? h.avg_fill_ratio ?? 0) * 100)).toFixed(1)}%</td>
                    <td>{h.overall_fill_class ?? h.fill_class ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

export default ModelAnalysisPage;
