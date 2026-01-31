import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import Navigation from './components/Navigation';
import DetectionPage from './components/DetectionPage';
import ModelAnalysisPage from './components/ModelAnalysisPage';
import { getModels } from './api/api';
import './App.css';

function App() {
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState(null);
  const [loading, setLoading] = useState(true);

  const loadModels = async () => {
    try {
      setLoading(true);
      const data = await getModels();
      setModels(data.models);

      if (data.models.length > 0) {
        // Выбираем первую модель по умолчанию
        setSelectedModel(data.models[0].path);
      }
    } catch (error) {
      console.error('Ошибка загрузки моделей:', error);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadModels();
  }, []);

  if (loading) {
    return (
      <div className="app-loading">
        <div className="spinner"></div>
        <p>Загрузка моделей...</p>
      </div>
    );
  }

  return (
    <Router>
      <div className="app">
        <Navigation />
        <main className="app-main">
          <Routes>
            <Route
              path="/detection"
              element={
                <DetectionPage
                  models={models}
                  selectedModel={selectedModel}
                  onModelChange={setSelectedModel}
                />
              }
            />
            <Route
              path="/analysis"
              element={
                <ModelAnalysisPage
                  models={models}
                  selectedModel={selectedModel}
                  onModelChange={setSelectedModel}
                  onModelsReload={loadModels}
                />
              }
            />
            <Route path="/" element={<Navigate to="/detection" replace />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;
