import React, { useState, useEffect } from 'react';
import './App.css';
import GenerationControls from './components/GenerationControls';
import TextDisplay from './components/TextDisplay';
import DiffusionVisualizer from './components/DiffusionVisualizer';
import ModelInfo from './components/ModelInfo';
import { generateText, getModelInfo } from './services/api';

function App() {
  const [generatedTexts, setGeneratedTexts] = useState([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [showSteps, setShowSteps] = useState(false);
  const [intermediateSteps, setIntermediateSteps] = useState([]);
  const [modelInfo, setModelInfo] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Load model info on mount
    getModelInfo()
      .then(info => setModelInfo(info))
      .catch(err => console.error('Failed to load model info:', err));
  }, []);

  const handleGenerate = async (params) => {
    setIsGenerating(true);
    setError(null);
    setGeneratedTexts([]);
    setIntermediateSteps([]);

    try {
      const result = await generateText(params);
      
      setGeneratedTexts(result.texts);
      
      if (result.intermediate_steps) {
        setIntermediateSteps(result.intermediate_steps);
      }
    } catch (err) {
      setError(err.message || 'Generation failed');
      console.error('Generation error:', err);
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <div className="app">
      <div className="aurora-bg"></div>
      
      <header className="app-header">
        <div className="header-content">
          <h1 className="title">
            <span className="title-main">Text Diffusion</span>
            <span className="title-sub">Text Generation via Diffusion Models</span>
          </h1>
          {modelInfo && <ModelInfo info={modelInfo} />}
        </div>
      </header>

      <main className="app-main">
        <div className="content-grid">
          <div className="controls-section">
            <GenerationControls
              onGenerate={handleGenerate}
              isGenerating={isGenerating}
              showSteps={showSteps}
              onToggleSteps={setShowSteps}
            />
          </div>

          <div className="output-section">
            {error && (
              <div className="error-message">
                <span className="error-icon">⚠</span>
                <span>{error}</span>
              </div>
            )}

            {isGenerating && (
              <div className="loading-container">
                <div className="loading-spinner"></div>
                <p className="loading-text">Diffusing through latent space...</p>
              </div>
            )}

            {!isGenerating && generatedTexts.length > 0 && (
              <>
                <TextDisplay texts={generatedTexts} />
                
                {showSteps && intermediateSteps.length > 0 && (
                  <DiffusionVisualizer steps={intermediateSteps} />
                )}
              </>
            )}

            {!isGenerating && generatedTexts.length === 0 && !error && (
              <div className="empty-state">
                <div className="empty-icon"></div>
                <h3>Ready to Generate</h3>
                <p>Configure your parameters and click generate to create text using diffusion models</p>
              </div>
            )}
          </div>
        </div>
      </main>

      <footer className="app-footer">
        <p>Projet Master 1 IA - Text Generation by Diffusion Models</p>
      </footer>
    </div>
  );
}

export default App;
