"""
Flask API for Text Diffusion Model
Provides endpoints for text generation and model information
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import json
import os
from typing import Dict, Any

from text_diffusion_model import TextDiffusionModel, SimpleTokenizer

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Global variables for model and tokenizer
model = None
tokenizer = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model_and_tokenizer():
    """Load the trained model and tokenizer"""
    global model, tokenizer
    
    # Load tokenizer
    tokenizer_path = 'models/tokenizer.json'
    if not os.path.exists(tokenizer_path):
        print("Tokenizer not found, creating default...")
        tokenizer = SimpleTokenizer()
    else:
        with open(tokenizer_path, 'r') as f:
            tokenizer_data = json.load(f)
            tokenizer = SimpleTokenizer()
            tokenizer.char2idx = tokenizer_data['char2idx']
            tokenizer.idx2char = {int(k): v for k, v in tokenizer_data['idx2char'].items()}
    
    # Create model
    model = TextDiffusionModel(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_layers=4,
        dim_feedforward=512,
        max_seq_length=64,
        dropout=0.1
    )
    
    # Load weights if available
    checkpoint_path = 'models/checkpoints/best_model.pt'
    if os.path.exists(checkpoint_path):
        print(f"Loading model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded (epoch {checkpoint['epoch']}, loss {checkpoint['loss']:.4f})")
    else:
        print("No trained model found, using untrained model")
    
    model.to(device)
    model.eval()
    
    print(f"Model loaded on device: {device}")


@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'device': device,
        'model_loaded': model is not None
    })


@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get model information"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    total_params = sum(p.numel() for p in model.parameters())
    
    return jsonify({
        'vocab_size': tokenizer.vocab_size,
        'model_params': total_params,
        'd_model': model.d_model,
        'num_layers': len(model.transformer_blocks),
        'max_seq_length': model.max_seq_length,
        'num_timesteps': model.num_timesteps,
        'device': device
    })


@app.route('/api/generate', methods=['POST'])
def generate_text():
    """
    Generate text using the diffusion model
    
    Request body:
    {
        "num_samples": 1,
        "length": 50,
        "temperature": 1.0,
        "return_steps": false,
        "prompt": "optional text prompt"
    }
    """
    try:
        if model is None or tokenizer is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.get_json()
        
        # Parse parameters
        num_samples = data.get('num_samples', 1)
        length = min(data.get('length', 50), model.max_seq_length)
        temperature = data.get('temperature', 1.0)
        return_steps = data.get('return_steps', False)
        prompt = data.get('prompt', None)  # NEW: Get prompt from request
        
        # Validate parameters
        if num_samples > 10:
            return jsonify({'error': 'Maximum 10 samples allowed'}), 400
        if temperature <= 0:
            return jsonify({'error': 'Temperature must be positive'}), 400
        
        # Generate text
        with torch.no_grad():
            if return_steps:
                # Generate with intermediate steps
                results = generate_with_steps(num_samples, length, temperature, prompt)
            else:
                # Standard generation with optional prompt
                generated_tokens = model.generate(
                    batch_size=num_samples,
                    seq_length=length,
                    temperature=temperature,
                    prompt=prompt,
                    tokenizer=tokenizer,
                    device=device
                )
                
                texts = [
                    tokenizer.decode(tokens.cpu().tolist())
                    for tokens in generated_tokens
                ]
                
                results = {
                    'texts': texts,
                    'parameters': {
                        'num_samples': num_samples,
                        'length': length,
                        'temperature': temperature,
                        'prompt': prompt
                    }
                }
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def generate_with_steps(num_samples: int, length: int, temperature: float, prompt: Optional[str] = None) -> Dict[str, Any]:
    """Generate text and return intermediate steps with optional prompt"""
    
    steps_to_save = [999, 750, 500, 250, 100, 50, 10, 0]  # Timesteps to save
    intermediate_texts = {step: [] for step in steps_to_save}
    
    # Encode prompt if provided
    prompt_tokens = None
    if prompt and hasattr(model, 'encode_prompt'):
        prompt_encoded = tokenizer.encode(prompt)
        prompt_tokens = torch.tensor([prompt_encoded], device=device).repeat(num_samples, 1)
    
    # Start from random noise
    x = torch.randn(num_samples, length, model.d_model).to(device)
    
    # Reverse diffusion process
    for t in reversed(range(model.num_timesteps)):
        t_batch = torch.full((num_samples,), t, device=device, dtype=torch.long)
        
        with torch.no_grad():
            # Convert embeddings to tokens
            distances = torch.cdist(
                x.view(-1, model.d_model),
                model.token_embedding.weight
            )
            current_tokens = distances.argmin(dim=-1).view(num_samples, length)
            
            # Save intermediate results
            if t in steps_to_save:
                texts = [tokenizer.decode(tokens.cpu().tolist()) for tokens in current_tokens]
                intermediate_texts[t] = texts
            
            # Predict and denoise with optional prompt
            logits = model(current_tokens, t_batch, prompt_tokens)
            probs = torch.softmax(logits / temperature, dim=-1)
            predicted_tokens = torch.multinomial(
                probs.view(-1, model.vocab_size),
                1
            ).view(num_samples, length)
            predicted_emb = model.token_embedding(predicted_tokens)
            
            # Denoising step
            alpha = model.alphas[t]
            alpha_cumprod = model.alphas_cumprod[t]
            beta = model.betas[t]
            
            noise = torch.randn_like(x) if t > 0 else torch.zeros_like(x)
            
            x = (1 / torch.sqrt(alpha)) * (
                x - (beta / torch.sqrt(1 - alpha_cumprod)) * (x - predicted_emb)
            ) + torch.sqrt(beta) * noise
    
    # Final output
    distances = torch.cdist(x.view(-1, model.d_model), model.token_embedding.weight)
    final_tokens = distances.argmin(dim=-1).view(num_samples, length)
    final_texts = [tokenizer.decode(tokens.cpu().tolist()) for tokens in final_tokens]
    
    return {
        'texts': final_texts,
        'intermediate_steps': [
            {
                'timestep': step,
                'texts': intermediate_texts[step]
            }
            for step in sorted(steps_to_save, reverse=True)
        ],
        'parameters': {
            'num_samples': num_samples,
            'length': length,
            'temperature': temperature,
            'prompt': prompt
        }
    }


@app.route('/api/vocabulary', methods=['GET'])
def get_vocabulary():
    """Get the model's vocabulary"""
    if tokenizer is None:
        return jsonify({'error': 'Tokenizer not loaded'}), 500
    
    return jsonify({
        'vocab_size': tokenizer.vocab_size,
        'characters': list(tokenizer.char2idx.keys())
    })


if __name__ == '__main__':
    print("Loading model and tokenizer...")
    load_model_and_tokenizer()
    print("Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=True)
