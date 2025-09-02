"""
Real-valued Multi-Layer Perceptron for baseline comparison.

This module implements a standard real-valued neural network to compare
against the complex-valued architectures.
"""

import torch
import torch.nn as nn


class RealMLP(nn.Module):
    """
    Real-valued Multi-Layer Perceptron for MNIST classification.
    
    This is a simple 2-layer neural network that serves as a baseline
    for comparing with complex-valued networks. It takes the real part
    of complex inputs and processes them through standard real-valued layers.
    
    Architecture:
        - Input: 784 features (28x28 flattened MNIST images)
        - Hidden: 256 neurons with ReLU activation
        - Output: 10 neurons (one per digit class)
    """
    
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Forward pass through the real-valued MLP.
        
        Args:
            x (torch.Tensor): Input tensor, can be complex but only real part is used
            
        Returns:
            torch.Tensor: Real-valued logits for classification
        """
        # Take real part of input if it's complex, otherwise use as-is
        if torch.is_complex(x):
            x = x.real
        
        x = self.relu(self.fc1(x))
        return self.fc2(x)
    
    def get_parameter_count(self):
        """
        Get the total number of trainable parameters.
        
        Returns:
            int: Total parameter count
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
