import React, { useState } from 'react';
import './GenerationControls.css';

function GenerationControls({ onGenerate, isGenerating, showSteps, onToggleSteps }) {
  const [numSamples, setNumSamples] = useState(1);
  const [length, setLength] = useState(50);
  const [temperature, setTemperature] = useState(1.0);
  const [prompt, setPrompt] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    onGenerate({
      num_samples: numSamples,
      length: length,
      temperature: temperature,
      return_steps: showSteps,
      prompt: prompt.trim() || null
    });
  };

  return (
    <div className="generation-controls">
      <div className="controls-header">
        <h2>Generation Parameters</h2>
      </div>

      <form onSubmit={handleSubmit} className="controls-form">
        

        <div className="control-group">
          <label htmlFor="num-samples">
            <span className="label-text">Number of Samples</span>
            <span className="label-value">{numSamples}</span>
          </label>
          <input
            id="num-samples"
            type="range"
            min="1"
            max="5"
            step="1"
            value={numSamples}
            onChange={(e) => setNumSamples(parseInt(e.target.value))}
            className="range-input"
            disabled={isGenerating}
          />
          <div className="range-labels">
            <span>1</span>
            <span>5</span>
          </div>
        </div>

        <div className="control-group">
          <label htmlFor="length">
            <span className="label-text">Sequence Length</span>
            <span className="label-value">{length}</span>
          </label>
          <input
            id="length"
            type="range"
            min="20"
            max="64"
            step="1"
            value={length}
            onChange={(e) => setLength(parseInt(e.target.value))}
            className="range-input"
            disabled={isGenerating}
          />
          <div className="range-labels">
            <span>20</span>
            <span>64</span>
          </div>
        </div>

        <div className="control-group">
          <label htmlFor="temperature">
            <span className="label-text">Temperature</span>
            <span className="label-value">{temperature.toFixed(2)}</span>
          </label>
          <input
            id="temperature"
            type="range"
            min="0.1"
            max="2.0"
            step="0.1"
            value={temperature}
            onChange={(e) => setTemperature(parseFloat(e.target.value))}
            className="range-input"
            disabled={isGenerating}
          />
          <div className="range-labels">
            <span>0.1</span>
            <span>2.0</span>
          </div>
          
        </div>

        <div className="control-group checkbox-group">
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={showSteps}
              onChange={(e) => onToggleSteps(e.target.checked)}
              disabled={isGenerating}
            />
            <span className="checkbox-text">Show Diffusion Steps</span>
          </label>
          <p className="control-hint">
            Visualize the denoising process
          </p>
        </div>
          <div className="control-group">
          <label htmlFor="prompt">
            <span className="label-text">Prompt (Optional)</span>
          </label>
          <textarea
            id="prompt"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Enter a text prompt to guide generation (e.g., 'Machine learning', 'The future of AI')"
            className="prompt-input"
            rows="3"
            disabled={isGenerating}
          />
    
        </div>
        <button
          type="submit"
          className="generate-button"
          disabled={isGenerating}
        >
          {isGenerating ? (
            <>
              <span className="button-spinner"></span>
              Generating...
            </>
          ) : (
            <>
              <span className="button-icon"></span>
              Generate Text
            </>
          )}
        </button>
      </form>

      <div className="controls-info">
        <h3>About Diffusion</h3>
        <p>
          This model generates text by gradually denoising random embeddings 
          over {1000} timesteps. 
        </p>
      </div>
    </div>
  );
}

export default GenerationControls;
