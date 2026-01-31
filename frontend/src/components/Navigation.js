import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import './Navigation.css';

function Navigation() {
  const location = useLocation();

  return (
    <nav className="navigation">
      <div className="nav-container">
        <div className="nav-brand">
          <h1>📚 Анализ книжных полок</h1>
        </div>
        <div className="nav-links">
          <Link
            to="/detection"
            className={`nav-link ${location.pathname === '/detection' ? 'active' : ''}`}
          >
            Детекция
          </Link>
          <Link
            to="/analysis"
            className={`nav-link ${location.pathname === '/analysis' ? 'active' : ''}`}
          >
            Анализ модели
          </Link>
        </div>
      </div>
    </nav>
  );
}

export default Navigation;
