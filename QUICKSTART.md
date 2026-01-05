# Quick Start Guide

Get up and running with sentiment analysis in 5 minutes!

## Prerequisites

- Python 3.8+
- 8GB RAM (16GB recommended)
- Optional: NVIDIA GPU with CUDA support

## Installation

### Option 1: Automatic Setup (Recommended)

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup
./setup.sh
```

### Option 2: Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Create directories
mkdir -p logs checkpoints evaluation_results ablation_results
```

## Training Your First Model

### Step 1: Navigate to Implementation Directory

```bash
cd part1_implementation
```

### Step 2: (Optional) Quick Configuration Test

For a quick test with reduced epochs:

```bash
# Edit config.yaml and change:
# training:
#   num_epochs: 3  # instead of 20
```

### Step 3: Start Training

```bash
python train.py --config config.yaml
```

**What to expect:**
- Dataset download (~80MB IMDB dataset)
- Vocabulary building (~2 minutes)
- Training progress bar with loss/accuracy
- Checkpoints saved every epoch
- Training completes in 2-3 hours (GPU) or 10-12 hours (CPU)

### Step 4: Monitor Training (Optional)

In a new terminal:

```bash
tensorboard --logdir logs
```

Open http://localhost:6006 in your browser to see:
- Training/validation curves
- Loss over time
- Learning rate schedule

## Evaluating the Model

After training completes:

```bash
python evaluate.py \
  --config config.yaml \
  --checkpoint checkpoints/best_model.pt \
  --output_dir evaluation_results
```

**Outputs generated:**
- `test_metrics.json` - Performance metrics
- `confusion_matrix.png` - Visual confusion matrix
- `attention_*.png` - Attention visualizations
- `error_analysis.json` - Misclassified examples
- `edge_case_analysis.json` - Edge case results

## Quick Demo

Test the model on your own text:

```bash
python demo.py \
  --checkpoint checkpoints/best_model.pt \
  --mode interactive \
  --visualize
```

Then enter text when prompted:

```
Enter text: This movie is absolutely fantastic!
Prediction: Positive
Confidence: 95.23%
```

### Batch Prediction

```bash
python demo.py \
  --checkpoint checkpoints/best_model.pt \
  --mode batch \
  --texts "Great movie!" "Terrible film." "Not bad actually."
```

## Running Ablation Study

Compare different model configurations:

```bash
# Quick version (reduced epochs)
python ablation_study.py \
  --config config.yaml \
  --output_dir ablation_results \
  --quick

# Full version
python ablation_study.py \
  --config config.yaml \
  --output_dir ablation_results
```

**Outputs:**
- `ablation_comparison.png` - Visual comparison
- `ablation_results.csv` - Results table
- `all_results.json` - Detailed results

## Troubleshooting

### Out of Memory

**GPU:**
```yaml
# In config.yaml, reduce:
training:
  batch_size: 16  # or 8
```

**CPU:**
```yaml
# Reduce model size:
model:
  hidden_dim: 128
  num_layers: 2
```

### Slow Download

If dataset download is slow:

```bash
# Download manually
cd ~/.cache/huggingface/datasets
# Dataset will be cached here
```

### CUDA Not Available

```bash
# Check CUDA installation
python -c "import torch; print(torch.cuda.is_available())"

# If False, training will use CPU (slower but works)
```

### Import Errors

```bash
# Ensure you're in virtual environment
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

## Project Structure

```
.
├── part1_implementation/
│   ├── model.py           # Transformer model
│   ├── train.py           # Training script
│   ├── evaluate.py        # Evaluation script
│   ├── data_utils.py      # Data loading
│   ├── demo.py            # Interactive demo
│   ├── ablation_study.py  # Ablation experiments
│   └── config.yaml        # Configuration
├── logs/                  # TensorBoard logs
├── checkpoints/           # Saved models
└── evaluation_results/    # Evaluation outputs
```

## Key Files

- **config.yaml**: All hyperparameters and settings
- **checkpoints/best_model.pt**: Best performing model
- **checkpoints/tokenizer.pkl**: Vocabulary and tokenizer
- **logs/**: TensorBoard training logs
- **evaluation_results/**: Metrics and visualizations

## Common Commands

```bash
# Resume training from checkpoint
python train.py --resume checkpoints/checkpoint_epoch_5.pt

# Evaluate specific checkpoint
python evaluate.py --checkpoint checkpoints/final_model.pt

# Quick demo without visualizations
python demo.py --checkpoint checkpoints/best_model.pt --mode interactive

# View training logs
tensorboard --logdir logs

# Check model size
python -c "from model import create_model; import yaml; config = yaml.safe_load(open('config.yaml')); m = create_model(config); print(f'{sum(p.numel() for p in m.parameters()):,} parameters')"
```

## Expected Results

| Metric | Expected Value |
|--------|---------------|
| Training Time | 2-3 hours (GPU) / 10-12 hours (CPU) |
| Test Accuracy | 87-90% |
| Model Size | ~12M parameters |
| Inference Speed | ~50ms/sample (GPU) |
| Memory Usage | ~4GB GPU / ~8GB RAM |

## Next Steps

1. **Improve Performance:**
   - Adjust hyperparameters in `config.yaml`
   - Try different model architectures
   - Add more data augmentation

2. **Experiment:**
   - Run ablation studies
   - Test on different datasets
   - Visualize attention patterns

3. **Deploy:**
   - Export model to ONNX
   - Create REST API
   - Build web interface

## Getting Help

- Check `README.md` for detailed documentation
- Read `part1_implementation/report.md` for technical details
- Review code comments and docstrings
- Open an issue on GitHub

## Example Workflow

```bash
# 1. Setup
./setup.sh
source venv/bin/activate
cd part1_implementation

# 2. Train (quick test)
# Edit config.yaml: num_epochs: 3
python train.py

# 3. Evaluate
python evaluate.py --checkpoint checkpoints/best_model.pt

# 4. Demo
python demo.py --checkpoint checkpoints/best_model.pt --mode interactive

# 5. Visualize
tensorboard --logdir ../logs
```

That's it! You're ready to analyze sentiment with transformers! 🚀

