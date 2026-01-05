"""
Test script to verify installation and basic functionality.

Run this script after installation to ensure all dependencies are working.
"""

import sys
import importlib


def test_import(module_name, package_name=None):
    """Test if a module can be imported."""
    try:
        importlib.import_module(module_name)
        print(f"✓ {package_name or module_name}")
        return True
    except ImportError as e:
        print(f"✗ {package_name or module_name}: {str(e)}")
        return False


def test_pytorch():
    """Test PyTorch installation and CUDA availability."""
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            print(f"  ⚠ CUDA not available (CPU only)")
        
        return True
    except Exception as e:
        print(f"✗ PyTorch: {str(e)}")
        return False


def test_model_creation():
    """Test model creation from config."""
    try:
        import yaml
        import torch
        import sys
        import os
        
        # Add part1_implementation to path
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'part1_implementation'))
        
        from model import create_model
        
        # Minimal config
        config = {
            'model': {
                'vocab_size': 1000,
                'hidden_dim': 128,
                'num_layers': 2,
                'num_heads': 4,
                'feedforward_dim': 512,
                'num_classes': 2,
                'max_seq_length': 128,
                'dropout': 0.1
            }
        }
        
        model = create_model(config)
        num_params = sum(p.numel() for p in model.parameters())
        print(f"✓ Model creation successful ({num_params:,} parameters)")
        
        # Test forward pass
        batch_size = 2
        seq_len = 32
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        
        output = model(input_ids, return_attention=True)
        assert 'logits' in output
        assert 'attention_weights' in output
        assert output['logits'].shape == (batch_size, 2)
        
        print(f"✓ Forward pass successful")
        print(f"  Logits shape: {output['logits'].shape}")
        print(f"  Attention layers: {len(output['attention_weights'])}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("Testing Installation")
    print("="*60)
    print()
    
    print("Core Dependencies:")
    print("-"*60)
    
    results = []
    
    # Test core dependencies
    results.append(test_pytorch())
    results.append(test_import('transformers', 'transformers'))
    results.append(test_import('datasets', 'datasets'))
    results.append(test_import('numpy', 'numpy'))
    results.append(test_import('pandas', 'pandas'))
    results.append(test_import('matplotlib', 'matplotlib'))
    results.append(test_import('seaborn', 'seaborn'))
    results.append(test_import('sklearn', 'scikit-learn'))
    results.append(test_import('tensorboard', 'tensorboard'))
    results.append(test_import('yaml', 'pyyaml'))
    results.append(test_import('tqdm', 'tqdm'))
    results.append(test_import('nltk', 'nltk'))
    
    print()
    print("Model Tests:")
    print("-"*60)
    
    # Test model creation
    results.append(test_model_creation())
    
    print()
    print("="*60)
    
    # Summary
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"✓ All tests passed ({passed}/{total})")
        print()
        print("Installation successful! You can now:")
        print("  1. cd part1_implementation")
        print("  2. python train.py --config config.yaml")
        return 0
    else:
        print(f"✗ Some tests failed ({passed}/{total} passed)")
        print()
        print("Please install missing dependencies:")
        print("  pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())

