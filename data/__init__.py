"""
Data package for complex neural networks.

This package handles data loading, preprocessing, and batching
for the MNIST dataset.
"""

from .mnist_loader import MNISTDataLoader

__all__ = ['MNISTDataLoader']
