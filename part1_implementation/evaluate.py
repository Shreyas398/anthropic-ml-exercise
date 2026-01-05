"""
Evaluation script with multiple metrics, attention visualization, and error analysis.

This module provides comprehensive evaluation tools including accuracy, precision,
recall, F1-score, confusion matrix, attention visualization, and error analysis.
"""

import torch
import torch.nn as nn
import yaml
import os
import argparse
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import json

from model import SentimentTransformer
from data_utils import load_imdb_dataset, create_dataloaders, Tokenizer


def compute_metrics(predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        predictions: Predicted labels
        labels: True labels
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(labels, predictions),
        'precision': precision_score(labels, predictions, average='weighted', zero_division=0),
        'recall': recall_score(labels, predictions, average='weighted', zero_division=0),
        'f1': f1_score(labels, predictions, average='weighted', zero_division=0)
    }
    
    return metrics


def plot_confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    save_path: str,
    class_names: List[str] = None
):
    """
    Plot and save confusion matrix.
    
    Args:
        predictions: Predicted labels
        labels: True labels
        save_path: Path to save plot
        class_names: Names of classes
    """
    cm = confusion_matrix(labels, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names or ['Negative', 'Positive'],
                yticklabels=class_names or ['Negative', 'Positive'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def visualize_attention(
    model: nn.Module,
    input_ids: torch.Tensor,
    text: str,
    tokenizer: Tokenizer,
    save_path: str,
    layer_idx: int = -1
):
    """
    Visualize attention weights for a single example.
    
    Args:
        model: Trained model
        input_ids: Input token IDs (1, seq_len)
        text: Original text
        tokenizer: Tokenizer instance
        save_path: Path to save visualization
        layer_idx: Which layer to visualize (-1 for last layer)
    """
    model.eval()
    
    with torch.no_grad():
        outputs = model(input_ids, return_attention=True)
        attention_weights = outputs['attention_weights'][layer_idx]
    
    # Get attention for first sample, average over heads
    attn = attention_weights[0].mean(dim=0).cpu().numpy()  # (seq_len, seq_len)
    
    # Decode tokens
    token_ids = input_ids[0].cpu().tolist()
    tokens = []
    for tid in token_ids:
        if tid == 0:  # padding
            break
        tokens.append(tokenizer.idx2word.get(tid, '<UNK>'))
    
    # Truncate attention matrix to actual length
    seq_len = len(tokens)
    attn = attn[:seq_len, :seq_len]
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(attn, cmap='viridis', aspect='auto')
    
    # Set ticks
    ax.set_xticks(range(seq_len))
    ax.set_yticks(range(seq_len))
    ax.set_xticklabels(tokens, rotation=90, ha='right')
    ax.set_yticklabels(tokens)
    
    # Add colorbar
    plt.colorbar(im, ax=ax)
    
    # Labels and title
    ax.set_xlabel('Key Tokens')
    ax.set_ylabel('Query Tokens')
    ax.set_title(f'Attention Weights - Layer {layer_idx}\n{text[:100]}...')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Attention visualization saved to {save_path}")


def plot_attention_heatmap(
    model: nn.Module,
    input_ids: torch.Tensor,
    text: str,
    tokenizer: Tokenizer,
    save_path: str
):
    """
    Plot attention heatmap showing which words the model focuses on.
    
    Args:
        model: Trained model
        input_ids: Input token IDs
        text: Original text
        tokenizer: Tokenizer instance
        save_path: Path to save plot
    """
    model.eval()
    
    with torch.no_grad():
        outputs = model(input_ids, return_attention=True)
        attention_weights = outputs['attention_weights']
    
    # Decode tokens
    token_ids = input_ids[0].cpu().tolist()
    tokens = []
    for tid in token_ids:
        if tid == 0:  # padding
            break
        tokens.append(tokenizer.idx2word.get(tid, '<UNK>'))
    
    seq_len = len(tokens)
    
    # Average attention across layers and heads, focusing on CLS token attention
    avg_attention = []
    for layer_attn in attention_weights:
        # Average over heads and get attention from first token (CLS-like)
        attn = layer_attn[0].mean(dim=0)[0, :seq_len].cpu().numpy()
        avg_attention.append(attn)
    
    avg_attention = np.array(avg_attention)
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(15, 6))
    im = ax.imshow(avg_attention, cmap='Reds', aspect='auto')
    
    # Set ticks
    ax.set_xticks(range(seq_len))
    ax.set_yticks(range(len(attention_weights)))
    ax.set_xticklabels(tokens, rotation=90, ha='right')
    ax.set_yticklabels([f'Layer {i+1}' for i in range(len(attention_weights))])
    
    # Add colorbar
    plt.colorbar(im, ax=ax, label='Attention Weight')
    
    # Labels and title
    ax.set_xlabel('Tokens')
    ax.set_ylabel('Layers')
    ax.set_title(f'Attention Heatmap Across Layers\n{text[:100]}...')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Attention heatmap saved to {save_path}")


def analyze_errors(
    model: nn.Module,
    data_loader,
    tokenizer: Tokenizer,
    device: torch.device,
    num_examples: int = 10,
    save_path: str = None
) -> List[Dict]:
    """
    Analyze misclassified examples.
    
    Args:
        model: Trained model
        data_loader: Data loader
        tokenizer: Tokenizer instance
        device: Device
        num_examples: Number of error examples to collect
        save_path: Path to save error analysis
    Returns:
        List of error examples
    """
    model.eval()
    error_examples = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Analyzing errors"):
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            texts = batch['text']
            
            outputs = model(input_ids)
            logits = outputs['logits']
            predictions = torch.argmax(logits, dim=-1)
            
            # Find misclassified examples
            incorrect_mask = (predictions != labels)
            incorrect_indices = torch.where(incorrect_mask)[0]
            
            for idx in incorrect_indices:
                if len(error_examples) >= num_examples:
                    break
                
                error_examples.append({
                    'text': texts[idx][:200],  # Truncate for readability
                    'true_label': labels[idx].item(),
                    'predicted_label': predictions[idx].item(),
                    'confidence': torch.softmax(logits[idx], dim=0).max().item()
                })
            
            if len(error_examples) >= num_examples:
                break
    
    # Print error examples
    print("\n" + "="*80)
    print("ERROR ANALYSIS - Misclassified Examples")
    print("="*80)
    
    for i, example in enumerate(error_examples, 1):
        print(f"\nExample {i}:")
        print(f"Text: {example['text']}")
        print(f"True Label: {'Positive' if example['true_label'] == 1 else 'Negative'}")
        print(f"Predicted: {'Positive' if example['predicted_label'] == 1 else 'Negative'}")
        print(f"Confidence: {example['confidence']:.4f}")
        print("-" * 80)
    
    # Save to file
    if save_path:
        with open(save_path, 'w') as f:
            json.dump(error_examples, f, indent=2)
        print(f"\nError analysis saved to {save_path}")
    
    return error_examples


def analyze_edge_cases(
    model: nn.Module,
    tokenizer: Tokenizer,
    device: torch.device,
    save_dir: str
):
    """
    Analyze model behavior on edge cases.
    
    Args:
        model: Trained model
        tokenizer: Tokenizer instance
        device: Device
        save_dir: Directory to save visualizations
    """
    model.eval()
    
    # Define edge cases
    edge_cases = [
        ("This movie is great!", 1, "simple_positive"),
        ("This movie is terrible!", 0, "simple_negative"),
        ("The film was not bad at all, quite enjoyable actually.", 1, "negation"),
        ("I don't hate it but I don't love it either.", 0, "mixed_sentiment"),
        ("The acting was superb but the plot was terrible.", 0, "contrasting"),
        ("Best worst movie I've ever seen.", 0, "contradictory")
    ]
    
    print("\n" + "="*80)
    print("EDGE CASE ANALYSIS")
    print("="*80)
    
    results = []
    
    for text, true_label, case_type in edge_cases:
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
        
        # Print results
        print(f"\nCase Type: {case_type}")
        print(f"Text: {text}")
        print(f"True Label: {'Positive' if true_label == 1 else 'Negative'}")
        print(f"Predicted: {'Positive' if prediction == 1 else 'Negative'}")
        print(f"Confidence: Neg={probs[0][0]:.4f}, Pos={probs[0][1]:.4f}")
        print(f"Correct: {prediction == true_label}")
        
        results.append({
            'case_type': case_type,
            'text': text,
            'true_label': true_label,
            'prediction': prediction,
            'correct': prediction == true_label,
            'confidence': probs[0].cpu().tolist()
        })
        
        # Visualize attention for this example
        vis_path = os.path.join(save_dir, f'attention_{case_type}.png')
        visualize_attention(model, input_ids, text, tokenizer, vis_path)
    
    # Save results
    results_path = os.path.join(save_dir, 'edge_case_analysis.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEdge case analysis saved to {results_path}")


def evaluate_model(
    model: nn.Module,
    data_loader,
    device: torch.device,
    criterion: nn.Module = None
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        data_loader: Data loader
        device: Device
        criterion: Loss function (optional)
    Returns:
        Tuple of (loss, metrics, predictions, labels)
    """
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(input_ids)
            logits = outputs['logits']
            
            # Compute loss if criterion provided
            if criterion:
                loss = criterion(logits, labels)
                total_loss += loss.item()
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Compute metrics
    metrics = compute_metrics(all_predictions, all_labels)
    
    avg_loss = total_loss / len(data_loader) if criterion else None
    
    return avg_loss, metrics, all_predictions, all_labels


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description='Evaluate sentiment analysis model')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./evaluation_results',
                        help='Directory to save evaluation results')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading dataset...")
    train_dataset, val_dataset, test_dataset, tokenizer = load_imdb_dataset(config)
    
    # Create data loaders
    _, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=config['training']['batch_size']
    )
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    from model import create_model
    model = create_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"Model loaded from {args.checkpoint}")
    print(f"Trained for {checkpoint['epoch']} epochs")
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("EVALUATING ON TEST SET")
    print("="*80)
    
    criterion = nn.CrossEntropyLoss()
    test_loss, test_metrics, test_predictions, test_labels = evaluate_model(
        model, test_loader, device, criterion
    )
    
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    
    # Save metrics
    metrics_path = os.path.join(args.output_dir, 'test_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump({
            'test_loss': test_loss,
            **test_metrics
        }, f, indent=2)
    
    # Plot confusion matrix
    cm_path = os.path.join(args.output_dir, 'confusion_matrix.png')
    plot_confusion_matrix(test_predictions, test_labels, cm_path)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(
        test_labels, test_predictions,
        target_names=['Negative', 'Positive']
    ))
    
    # Error analysis
    error_path = os.path.join(args.output_dir, 'error_analysis.json')
    analyze_errors(model, test_loader, tokenizer, device, num_examples=20, save_path=error_path)
    
    # Edge case analysis
    print("\nAnalyzing edge cases...")
    analyze_edge_cases(model, tokenizer, device, args.output_dir)
    
    # Visualize attention for some examples
    print("\nGenerating attention visualizations...")
    vis_count = 0
    for batch in test_loader:
        if vis_count >= 5:
            break
        
        for i in range(min(2, batch['input_ids'].size(0))):
            input_ids = batch['input_ids'][i:i+1].to(device)
            text = batch['text'][i]
            
            vis_path = os.path.join(args.output_dir, f'attention_example_{vis_count}.png')
            visualize_attention(model, input_ids, text, tokenizer, vis_path)
            
            heatmap_path = os.path.join(args.output_dir, f'attention_heatmap_{vis_count}.png')
            plot_attention_heatmap(model, input_ids, text, tokenizer, heatmap_path)
            
            vis_count += 1
            if vis_count >= 5:
                break
    
    print(f"\nEvaluation complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

