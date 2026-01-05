"""
Ablation study to test architectural and training choices.

This script runs experiments with different model configurations to understand
the impact of various design decisions.
"""

import torch
import torch.nn as nn
import yaml
import os
import argparse
import json
import copy
from typing import Dict, List
import matplotlib.pyplot as plt
import pandas as pd

from model import create_model
from data_utils import load_imdb_dataset, create_dataloaders
from train import Trainer
from evaluate import evaluate_model


def run_ablation_experiment(
    config: dict,
    variant_name: str,
    variant_config: dict,
    train_loader,
    val_loader,
    test_loader,
    device: torch.device,
    output_dir: str
) -> Dict:
    """
    Run a single ablation experiment.
    
    Args:
        config: Base configuration
        variant_name: Name of the variant
        variant_config: Configuration changes for this variant
        train_loader: Training data loader
        val_loader: Validation data loader
        test_loader: Test data loader
        device: Device to train on
        output_dir: Directory to save results
    Returns:
        Dictionary of results
    """
    print(f"\n{'='*80}")
    print(f"Running ablation experiment: {variant_name}")
    print(f"{'='*80}")
    
    # Create modified config
    experiment_config = copy.deepcopy(config)
    
    # Apply variant modifications
    for key, value in variant_config.items():
        if key in experiment_config['model']:
            experiment_config['model'][key] = value
        elif key in experiment_config['training']:
            experiment_config['training'][key] = value
    
    # Update logging directory
    experiment_config['logging']['log_dir'] = os.path.join(
        output_dir, 'logs', variant_name
    )
    experiment_config['logging']['checkpoint_dir'] = os.path.join(
        output_dir, 'checkpoints', variant_name
    )
    
    # Create model
    model = create_model(experiment_config)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train model
    trainer = Trainer(model, train_loader, val_loader, experiment_config, device)
    trainer.train()
    
    # Evaluate on test set
    criterion = nn.CrossEntropyLoss()
    test_loss, test_metrics, test_predictions, test_labels = evaluate_model(
        model, test_loader, device, criterion
    )
    
    # Compile results
    results = {
        'variant_name': variant_name,
        'config': variant_config,
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'best_val_loss': trainer.best_val_loss,
        'test_loss': test_loss,
        'test_metrics': test_metrics,
        'training_history': trainer.training_history
    }
    
    print(f"\n{variant_name} Results:")
    print(f"Best Val Loss: {trainer.best_val_loss:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    
    return results


def plot_ablation_results(all_results: List[Dict], output_dir: str):
    """
    Plot ablation study results.
    
    Args:
        all_results: List of result dictionaries
        output_dir: Directory to save plots
    """
    # Extract metrics
    variant_names = [r['variant_name'] for r in all_results]
    test_accuracies = [r['test_metrics']['accuracy'] for r in all_results]
    test_f1s = [r['test_metrics']['f1'] for r in all_results]
    model_params = [r['model_parameters'] / 1e6 for r in all_results]  # in millions
    
    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Accuracy comparison
    axes[0, 0].bar(range(len(variant_names)), test_accuracies, color='skyblue')
    axes[0, 0].set_xticks(range(len(variant_names)))
    axes[0, 0].set_xticklabels(variant_names, rotation=45, ha='right')
    axes[0, 0].set_ylabel('Test Accuracy')
    axes[0, 0].set_title('Test Accuracy Across Variants')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # F1 comparison
    axes[0, 1].bar(range(len(variant_names)), test_f1s, color='lightcoral')
    axes[0, 1].set_xticks(range(len(variant_names)))
    axes[0, 1].set_xticklabels(variant_names, rotation=45, ha='right')
    axes[0, 1].set_ylabel('Test F1 Score')
    axes[0, 1].set_title('Test F1 Score Across Variants')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # Model size comparison
    axes[1, 0].bar(range(len(variant_names)), model_params, color='lightgreen')
    axes[1, 0].set_xticks(range(len(variant_names)))
    axes[1, 0].set_xticklabels(variant_names, rotation=45, ha='right')
    axes[1, 0].set_ylabel('Parameters (Millions)')
    axes[1, 0].set_title('Model Size Across Variants')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Training curves for all variants
    for result in all_results:
        history = result['training_history']
        axes[1, 1].plot(history['val_acc'], label=result['variant_name'], marker='o')
    
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Validation Accuracy')
    axes[1, 1].set_title('Validation Accuracy During Training')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'ablation_comparison.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nAblation comparison plot saved to {plot_path}")
    
    # Create results table
    results_df = pd.DataFrame({
        'Variant': variant_names,
        'Parameters (M)': model_params,
        'Test Accuracy': test_accuracies,
        'Test F1': test_f1s
    })
    
    table_path = os.path.join(output_dir, 'ablation_results.csv')
    results_df.to_csv(table_path, index=False)
    print(f"Ablation results table saved to {table_path}")
    
    # Print results table
    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS SUMMARY")
    print("="*80)
    print(results_df.to_string(index=False))


def main():
    """Main function for ablation study."""
    parser = argparse.ArgumentParser(description='Run ablation study')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Path to config file')
    parser.add_argument('--output_dir', type=str, default='./ablation_results',
                        help='Directory to save ablation results')
    parser.add_argument('--quick', action='store_true',
                        help='Run quick version with fewer epochs')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Quick mode: reduce epochs
    if args.quick:
        config['training']['num_epochs'] = 5
        config['training']['early_stopping_patience'] = 2
        print("Running in quick mode with reduced epochs")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data once
    print("Loading dataset...")
    train_dataset, val_dataset, test_dataset, tokenizer = load_imdb_dataset(config)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        train_dataset, val_dataset, test_dataset,
        batch_size=config['training']['batch_size']
    )
    
    # Define ablation variants
    variants = [
        {
            'name': 'baseline',
            'description': 'Full model with all features',
            'config': {}
        },
        {
            'name': 'no_dropout',
            'description': 'Model without dropout',
            'config': {'dropout': 0.0}
        },
        {
            'name': 'fewer_layers',
            'description': 'Model with 2 layers instead of 4',
            'config': {'num_layers': 2}
        },
        {
            'name': 'smaller_hidden',
            'description': 'Model with smaller hidden dimension',
            'config': {'hidden_dim': 128, 'feedforward_dim': 512}
        }
    ]
    
    # Run experiments
    all_results = []
    
    for variant in variants:
        try:
            results = run_ablation_experiment(
                config=config,
                variant_name=variant['name'],
                variant_config=variant['config'],
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                device=device,
                output_dir=args.output_dir
            )
            results['description'] = variant['description']
            all_results.append(results)
            
        except Exception as e:
            print(f"Error running variant {variant['name']}: {str(e)}")
            continue
    
    # Save all results
    results_path = os.path.join(args.output_dir, 'all_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Plot comparisons
    plot_ablation_results(all_results, args.output_dir)
    
    print(f"\n{'='*80}")
    print("ABLATION STUDY COMPLETE")
    print(f"{'='*80}")
    print(f"Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()

