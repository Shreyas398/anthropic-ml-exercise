"""
Quick demo script to test the sentiment analysis model on custom text.

This script allows you to quickly test the trained model on your own text
and visualize the attention weights.
"""

import torch
import yaml
import argparse
import os
from typing import List

from model import create_model
from data_utils import Tokenizer
from evaluate import visualize_attention, plot_attention_heatmap


def predict_sentiment(
    text: str,
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    device: torch.device
) -> dict:
    """
    Predict sentiment for a given text.
    
    Args:
        text: Input text
        model: Trained model
        tokenizer: Tokenizer instance
        device: Device to run on
    Returns:
        Dictionary with prediction results
    """
    model.eval()
    
    # Tokenize
    token_ids = tokenizer.encode(text)
    if len(token_ids) < tokenizer.max_length:
        token_ids = token_ids + [0] * (tokenizer.max_length - len(token_ids))
    
    input_ids = torch.tensor([token_ids], dtype=torch.long).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_ids, return_attention=True)
        logits = outputs['logits']
        probs = torch.softmax(logits, dim=-1)
        prediction = torch.argmax(probs, dim=-1).item()
    
    return {
        'text': text,
        'prediction': 'Positive' if prediction == 1 else 'Negative',
        'confidence': probs[0][prediction].item(),
        'probabilities': {
            'negative': probs[0][0].item(),
            'positive': probs[0][1].item()
        },
        'input_ids': input_ids,
        'attention_weights': outputs['attention_weights']
    }


def interactive_mode(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    device: torch.device,
    visualize: bool = False
):
    """
    Run interactive demo mode.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer instance
        device: Device to run on
        visualize: Whether to generate attention visualizations
    """
    print("\n" + "="*80)
    print("SENTIMENT ANALYSIS DEMO - Interactive Mode")
    print("="*80)
    print("Enter text to analyze sentiment. Type 'quit' to exit.")
    print()
    
    while True:
        # Get input
        text = input("Enter text: ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break
        
        if not text:
            continue
        
        # Predict
        result = predict_sentiment(text, model, tokenizer, device)
        
        # Display results
        print("\n" + "-"*80)
        print(f"Text: {result['text']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Probabilities: Negative={result['probabilities']['negative']:.2%}, "
              f"Positive={result['probabilities']['positive']:.2%}")
        print("-"*80 + "\n")
        
        # Generate visualization if requested
        if visualize:
            vis_path = 'demo_attention.png'
            visualize_attention(
                model, result['input_ids'], result['text'],
                tokenizer, vis_path
            )
            print(f"Attention visualization saved to {vis_path}\n")


def batch_mode(
    texts: List[str],
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    device: torch.device
):
    """
    Run batch prediction mode.
    
    Args:
        texts: List of texts to analyze
        model: Trained model
        tokenizer: Tokenizer instance
        device: Device to run on
    """
    print("\n" + "="*80)
    print("SENTIMENT ANALYSIS DEMO - Batch Mode")
    print("="*80)
    print(f"Analyzing {len(texts)} texts...\n")
    
    results = []
    for i, text in enumerate(texts, 1):
        result = predict_sentiment(text, model, tokenizer, device)
        results.append(result)
        
        print(f"{i}. {text[:80]}...")
        print(f"   → {result['prediction']} ({result['confidence']:.2%})")
        print()
    
    # Summary
    positive_count = sum(1 for r in results if r['prediction'] == 'Positive')
    negative_count = len(results) - positive_count
    
    print("-"*80)
    print(f"Summary: {positive_count} Positive, {negative_count} Negative")
    print("="*80)


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description='Sentiment Analysis Demo')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--tokenizer', type=str, default=None,
                        help='Path to tokenizer (default: checkpoint_dir/tokenizer.pkl)')
    parser.add_argument('--mode', type=str, default='interactive',
                        choices=['interactive', 'batch'],
                        help='Demo mode')
    parser.add_argument('--texts', type=str, nargs='+',
                        help='Texts for batch mode')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate attention visualizations')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load tokenizer
    if args.tokenizer:
        tokenizer_path = args.tokenizer
    else:
        tokenizer_path = os.path.join(
            config['logging']['checkpoint_dir'], 'tokenizer.pkl'
        )
    
    print(f"Loading tokenizer from {tokenizer_path}")
    tokenizer = Tokenizer()
    tokenizer.load(tokenizer_path)
    
    # Load model
    print(f"Loading model from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("Model loaded successfully!")
    
    # Run demo
    if args.mode == 'interactive':
        interactive_mode(model, tokenizer, device, args.visualize)
    else:  # batch mode
        if not args.texts:
            # Default examples
            args.texts = [
                "This movie is absolutely fantastic! Best film I've seen in years.",
                "Terrible waste of time. I want my money back.",
                "Not bad, but could have been better.",
                "The acting was superb but the plot was confusing.",
                "I loved every minute of it!"
            ]
        batch_mode(args.texts, model, tokenizer, device)


if __name__ == "__main__":
    main()

