"""
MNIST data loader for complex neural network training.

This module handles downloading, preprocessing, and batching of the MNIST
dataset, with support for both real and complex-valued inputs.
"""

import numpy as np
import torch
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


class MNISTDataLoader:
    """
    MNIST dataset loader with preprocessing and batching capabilities.
    
    This class handles the complete pipeline from downloading MNIST data
    to creating batched data loaders suitable for training neural networks.
    The data can be converted to complex-valued format by adding small
    imaginary components to simulate complex inputs.
    
    Attributes:
        X_train (torch.Tensor): Training data
        X_test (torch.Tensor): Test data  
        y_train (torch.Tensor): Training labels
        y_test (torch.Tensor): Test labels
        train_loader (list): List of training batches
        test_loader (list): List of test batches
    """
    
    def __init__(self, test_size=0.1, batch_size=128, random_state=42, 
                 complex_input=False, complex_noise_std=0.01):
        """
        Initialize the MNIST data loader.
        
        Args:
            test_size (float): Proportion of data to use for testing
            batch_size (int): Size of each training batch
            random_state (int): Random seed for reproducibility
            complex_input (bool): Whether to convert inputs to complex
            complex_noise_std (float): Standard deviation of imaginary noise
        """
        self.test_size = test_size
        self.batch_size = batch_size
        self.random_state = random_state
        self.complex_input = complex_input
        self.complex_noise_std = complex_noise_std
        
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.train_loader = None
        self.test_loader = None
        
        # Load and preprocess the data
        self._load_data()
        self._create_loaders()
    
    def _load_data(self):
        """Load and preprocess MNIST data from OpenML."""
        print("Loading MNIST dataset...")
        
        # Fetch MNIST data
        X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
        
        # Convert to float32 and normalize to [0, 1]
        X = X.astype(np.float32) / 255.0
        y = y.astype(np.int64)
        
        # Split into train/test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        # Convert to PyTorch tensors
        self.X_train = torch.tensor(X_train, dtype=torch.complex64 if self.complex_input else torch.float32)
        self.X_test = torch.tensor(X_test, dtype=torch.complex64 if self.complex_input else torch.float32)
        self.y_train = torch.tensor(y_train)
        self.y_test = torch.tensor(y_test)
        
        print(f"Data loaded: {len(self.X_train)} training samples, {len(self.X_test)} test samples")
    
    def _create_loaders(self):
        """Create batched data loaders for training and testing."""
        # Create training batches
        self.train_loader = []
        for i in range(0, len(self.X_train), self.batch_size):
            batch_x = self.X_train[i:i + self.batch_size]
            batch_y = self.y_train[i:i + self.batch_size]
            self.train_loader.append((batch_x, batch_y))
        
        # Create test batches
        self.test_loader = []
        for i in range(0, len(self.X_test), self.batch_size):
            batch_x = self.X_test[i:i + self.batch_size]
            batch_y = self.y_test[i:i + self.batch_size]
            self.test_loader.append((batch_x, batch_y))
        
        print(f"Created {len(self.train_loader)} training batches and {len(self.test_loader)} test batches")
    
    def get_complex_input(self, x):
        """
        Convert real input to complex by adding small imaginary component.
        
        Args:
            x (torch.Tensor): Real input tensor
            
        Returns:
            torch.Tensor: Complex input tensor
        """
        if not self.complex_input:
            return x + 1j * self.complex_noise_std * torch.randn_like(x)
        return x
    
    def get_data_info(self):
        """
        Get information about the loaded dataset.
        
        Returns:
            dict: Dictionary containing dataset information
        """
        return {
            'train_samples': len(self.X_train),
            'test_samples': len(self.X_test),
            'input_features': self.X_train.shape[1],
            'num_classes': len(torch.unique(self.y_train)),
            'batch_size': self.batch_size,
            'train_batches': len(self.train_loader),
            'test_batches': len(self.test_loader),
            'complex_input': self.complex_input
        }
    
    def get_sample_batch(self, split='train'):
        """
        Get a single batch for inspection or testing.
        
        Args:
            split (str): Either 'train' or 'test'
            
        Returns:
            tuple: (batch_x, batch_y) tensors
        """
        if split == 'train':
            return self.train_loader[0] if self.train_loader else None
        elif split == 'test':
            return self.test_loader[0] if self.test_loader else None
        else:
            raise ValueError("split must be 'train' or 'test'")
