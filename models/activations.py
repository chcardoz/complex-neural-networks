"""
Complex activation functions for complex-valued neural networks.

This module implements various activation functions that preserve complex
number properties while providing non-linearity to the network.
"""

import torch
import torch.nn as nn


class ComplexReLU(nn.Module):
    """
    Complex ReLU activation function.
    
    Applies ReLU to both real and imaginary parts separately,
    preserving the complex structure while adding non-linearity.
    
    Formula: f(z) = ReLU(Re(z)) + j * ReLU(Im(z))
    """
    
    def forward(self, x):
        """
        Forward pass of Complex ReLU.
        
        Args:
            x (torch.Tensor): Complex input tensor
            
        Returns:
            torch.Tensor: Complex output with ReLU applied to real/imaginary parts
        """
        return torch.relu(x.real) + 1j * torch.relu(x.imag)


class ModReLU(nn.Module):
    """
    Modulus ReLU activation function.
    
    Preserves the phase of complex numbers while applying ReLU to the magnitude.
    This activation maintains phase information which can be important for
    complex-valued computations.
    
    Formula: f(z) = ReLU(|z| + bias) * exp(j * arg(z))
    
    Args:
        bias (float): Bias term added to magnitude before ReLU
    """
    
    def __init__(self, bias=0.0):
        super().__init__()
        self.bias = bias
    
    def forward(self, x):
        """
        Forward pass of Modulus ReLU.
        
        Args:
            x (torch.Tensor): Complex input tensor
            
        Returns:
            torch.Tensor: Complex output with preserved phase and ReLU magnitude
        """
        magnitude = torch.abs(x)
        phase = torch.angle(x)
        new_magnitude = torch.relu(magnitude + self.bias)
        return new_magnitude * torch.exp(1j * phase)


class ZReLU(nn.Module):
    """
    zReLU activation function.
    
    Applies ReLU only when both real and imaginary parts are positive,
    otherwise returns zero. This creates a selective activation pattern
    in the complex plane.
    
    Formula: f(z) = z if Re(z) > 0 and Im(z) > 0, else 0
    """
    
    def forward(self, x):
        """
        Forward pass of zReLU.
        
        Args:
            x (torch.Tensor): Complex input tensor
            
        Returns:
            torch.Tensor: Complex output with selective activation
        """
        # Apply ReLU if both real and imaginary parts are positive
        mask = (x.real > 0) & (x.imag > 0)
        return torch.where(mask, x, torch.zeros_like(x))


class ComplexLinear(nn.Module):
    """
    Complex-valued linear layer with proper gradient computation.
    
    Implements a fully connected layer that operates on complex numbers.
    The weights and biases are complex-valued, and the forward pass
    performs complex matrix multiplication.
    
    Args:
        in_features (int): Number of input features
        out_features (int): Number of output features
    """
    
    def __init__(self, in_features, out_features):
        super().__init__()
        # Initialize complex weights and biases with small random values
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, dtype=torch.complex64) * 0.1
        )
        self.bias = nn.Parameter(
            torch.randn(out_features, dtype=torch.complex64) * 0.1
        )
        
    def forward(self, x):
        """
        Forward pass of complex linear layer.
        
        Args:
            x (torch.Tensor): Complex input tensor of shape (batch_size, in_features)
            
        Returns:
            torch.Tensor: Complex output tensor of shape (batch_size, out_features)
        """
        # Standard complex matrix multiplication: x @ weight.T + bias
        return torch.mm(x, self.weight.T) + self.bias
