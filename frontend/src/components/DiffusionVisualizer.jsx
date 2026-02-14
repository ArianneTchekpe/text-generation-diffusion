import React, { useState } from 'react';
import './DiffusionVisualizer.css';

function DiffusionVisualizer({ steps }) {
  const [selectedStep, setSelectedStep] = useState(0);

  if (!steps || steps.length === 0) return null;

  return (
    <div className="diffusion-visualizer">
      <div className="visualizer-header">
        <h2>Diffusion Process</h2>
        <p>Watch how the model denoises from random noise to coherent text</p>
      </div>

      <div className="timeline">
        <div className="timeline-track">
          {steps.map((step, index) => (
            <button
              key={index}
              className={`timeline-step ${index === selectedStep ? 'active' : ''}`}
              onClick={() => setSelectedStep(index)}
              style={{
                left: `${(index / (steps.length - 1)) * 100}%`
              }}
            >
              <div className="step-marker"></div>
              <div className="step-label">t={step.timestep}</div>
            </button>
          ))}
          <div 
            className="timeline-progress"
            style={{
              width: `${(selectedStep / (steps.length - 1)) * 100}%`
            }}
          ></div>
        </div>
      </div>

      <div className="step-content">
        <div className="step-info">
          <span className="step-number">Step {selectedStep + 1} / {steps.length}</span>
          <span className="timestep-value">Timestep: {steps[selectedStep].timestep}</span>
        </div>

        <div className="step-texts">
          {steps[selectedStep].texts.map((text, index) => (
            <div key={index} className="step-text-card">
              <div className="step-card-header">
                <span>Sample #{index + 1}</span>
              </div>
              <pre className="step-text">{text}</pre>
            </div>
          ))}
        </div>

        <div className="step-navigation">
          <button
            className="nav-button"
            onClick={() => setSelectedStep(Math.max(0, selectedStep - 1))}
            disabled={selectedStep === 0}
          >
            ← Previous
          </button>
          <button
            className="nav-button"
            onClick={() => setSelectedStep(Math.min(steps.length - 1, selectedStep + 1))}
            disabled={selectedStep === steps.length - 1}
          >
            Next →
          </button>
        </div>
      </div>
    </div>
  );
}

export default DiffusionVisualizer;
