import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

// Получить список моделей
export const getModels = async () => {
  const response = await axios.get(`${API_BASE_URL}/models`);
  return response.data;
};

// Получить информацию о модели
export const getModelInfo = async (modelPath) => {
  const response = await axios.get(`${API_BASE_URL}/model-info/${encodeURIComponent(modelPath)}`);
  return response.data;
};

// Загрузить свою модель
export const uploadModel = async (file) => {
  const formData = new FormData();
  formData.append('file', file);

  const response = await axios.post(`${API_BASE_URL}/upload-model`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
};

// Детекция на файле
export const detectOnFile = async (file, modelPath, confThreshold) => {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('model_path', modelPath);
  formData.append('conf', confThreshold);

  const response = await axios.post(`${API_BASE_URL}/detect`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return response.data;
};

// Детекция на кадре с веб-камеры
export const detectOnWebcamFrame = async (frameData, modelPath, confThreshold) => {
  const response = await axios.post(`${API_BASE_URL}/webcam-frame`, {
    frame: frameData,
    model_path: modelPath,
    conf: confThreshold,
  });
  return response.data;
};

// Получить историю
export const getHistory = async () => {
  const response = await axios.get(`${API_BASE_URL}/history`);
  return response.data;
};

// Очистить историю
export const clearHistory = async () => {
  const response = await axios.delete(`${API_BASE_URL}/history/clear`);
  return response.data;
};

// Экспорт в JSON
export const exportToJSON = async () => {
  const response = await axios.post(`${API_BASE_URL}/export-json`, {}, { responseType: 'blob' });
  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', `history_${new Date().toISOString()}.json`);
  document.body.appendChild(link);
  link.click();
  link.remove();
};

// Экспорт в PDF
export const exportToPDF = async () => {
  const response = await axios.post(`${API_BASE_URL}/export-pdf`, {}, { responseType: 'blob' });
  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', `report_${new Date().toISOString()}.pdf`);
  document.body.appendChild(link);
  link.click();
  link.remove();
};
