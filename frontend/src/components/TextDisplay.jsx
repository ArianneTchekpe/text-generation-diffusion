import React from 'react';
import './TextDisplay.css';

function TextDisplay({ texts }) {
  return (
    <div className="text-display">
      <div className="display-header">
        <h2>Generated Texts</h2>
        <span className="result-count">{texts.length} sample{texts.length > 1 ? 's' : ''}</span>
      </div>

      <div className="text-grid">
        {texts.map((text, index) => (
          <div key={index} className="text-card fade-in" style={{ animationDelay: `${index * 0.1}s` }}>
            <div className="card-header">
              <span className="card-number">#{index + 1}</span>
              <button
                className="copy-button"
                onClick={() => {
                  navigator.clipboard.writeText(text);
                }}
                title="Copy to clipboard"
              >
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                  <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
                </svg>
              </button>
            </div>
            <div className="card-content">
              <pre className="generated-text">{text}</pre>
            </div>
            <div className="card-footer">
              <span className="char-count">{text.length} characters</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default TextDisplay;
