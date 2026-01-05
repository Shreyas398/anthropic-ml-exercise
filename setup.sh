#!/bin/bash

# Setup script for Sentiment Analysis with Attention Visualization project

echo "=========================================="
echo "Setting up Sentiment Analysis Project"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"
echo ""

# Create virtual environment
echo "Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv venv
    echo "Virtual environment created."
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "Virtual environment activated."
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt
echo "Dependencies installed."
echo ""

# Create necessary directories
echo "Creating project directories..."
mkdir -p logs
mkdir -p checkpoints
mkdir -p evaluation_results
mkdir -p ablation_results
echo "Directories created."
echo ""

# Check GPU availability
echo "Checking GPU availability..."
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo ""

# Setup complete
echo "=========================================="
echo "Setup complete!"
echo "=========================================="
echo ""
echo "To get started:"
echo "  1. Activate the virtual environment: source venv/bin/activate"
echo "  2. Navigate to part1_implementation: cd part1_implementation"
echo "  3. Start training: python train.py --config config.yaml"
echo ""
echo "For more information, see README.md"
echo ""

