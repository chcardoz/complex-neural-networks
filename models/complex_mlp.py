"""
Complex-valued Multi-Layer Perceptron for MNIST classification.

This module implements a complex-valued neural network that operates
entirely in the complex domain, preserving phase information throughout
the forward pass.
"""

import torch
import torch.nn as nn
from .activations import ComplexReLU, ModReLU, ZReLU, ComplexLinear


class ComplexMLP(nn.Module):
    """
    Complex-valued Multi-Layer Perceptron for MNIST classification.
    
    This network maintains complex numbers throughout the forward pass,
    using complex-valued weights, biases, and activations. The final
    output is complex-valued, and classification is typically done
    using the magnitude of the complex outputs.
    
    Architecture:
        - Input: 784 features (28x28 flattened MNIST images)
        - Hidden: 256 neurons with complex activation
        - Output: 10 neurons (one per digit class)
    
    Args:
        activation (str): Activation function to use ('complex_relu', 'mod_relu', 'z_relu')
    """
    
    def __init__(self, activation='complex_relu'):
        super().__init__()
        # Initialize with complex dtype for weights and biases
        self.fc1 = ComplexLinear(784, 256)
        self.fc2 = ComplexLinear(256, 10)
        
        # Select activation function
        if activation == 'complex_relu':
            self.activation = ComplexReLU()
        elif activation == 'mod_relu':
            self.activation = ModReLU(bias=0.1)
        elif activation == 'z_relu':
            self.activation = ZReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        self.activation_name = activation

    def forward(self, x):
        """
        Forward pass through the complex-valued MLP.
        
        Args:
            x (torch.Tensor): Complex input tensor of shape (batch_size, 784)
            
        Returns:
            torch.Tensor: Complex output tensor of shape (batch_size, 10)
        """
        # Ensure input is complex
        if not torch.is_complex(x):
            x = x.to(torch.complex64)
        
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        return x
    
    def get_parameter_count(self):
        """
        Get the total number of trainable parameters.
        
        Note: Complex parameters count as 2 real parameters each
        (real and imaginary parts).
        
        Returns:
            int: Total parameter count (counting complex as 2x)
        """
        total_params = 0
        for p in self.parameters():
            if p.requires_grad:
                if torch.is_complex(p):
                    total_params += p.numel() * 2  # Complex params count as 2x
                else:
                    total_params += p.numel()
        return total_params
    
    def get_activation_name(self):
        """
        Get the name of the activation function being used.
        
        Returns:
            str: Name of the activation function
        """
        return self.activation_name
