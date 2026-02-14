import React from 'react';
import './ModelInfo.css';

function ModelInfo({ info }) {
  return (
    <div className="model-info">
      <div className="info-grid">
        <div className="info-item">
          <span className="info-label">Parameters</span>
          <span className="info-value">{info.model_params?.toLocaleString() || 'N/A'}</span>
        </div>
        <div className="info-item">
          <span className="info-label">Vocab Size</span>
          <span className="info-value">{info.vocab_size || 'N/A'}</span>
        </div>
        <div className="info-item">
          <span className="info-label">Max Length</span>
          <span className="info-value">{info.max_seq_length || 'N/A'}</span>
        </div>
        <div className="info-item">
          <span className="info-label">Timesteps</span>
          <span className="info-value">{info.num_timesteps || 'N/A'}</span>
        </div>
      </div>
    </div>
  );
}

export default ModelInfo;
