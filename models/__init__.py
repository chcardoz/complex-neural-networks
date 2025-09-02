"""
Models package for complex neural networks.

This package contains implementations of complex-valued and real-valued
neural network architectures for MNIST digit classification.
"""

try:
    from .complex_mlp import ComplexMLP
    from .real_mlp import RealMLP
    from .activations import ComplexReLU, ModReLU, ZReLU, ComplexLinear
    
    __all__ = [
        'ComplexMLP',
        'RealMLP', 
        'ComplexReLU',
        'ModReLU',
        'ZReLU',
        'ComplexLinear'
    ]
except ImportError as e:
    # Fallback for import issues
    print(f"Warning: Some models could not be imported: {e}")
    __all__ = []
