"""
Loss functions for complex-valued neural networks.

This module implements various loss functions that can handle complex-valued
outputs from neural networks. The key insight is that complex outputs need
to be converted to real-valued probabilities for classification tasks.
"""

import torch
import torch.nn as nn


def complex_cross_entropy_loss(complex_logits, target):
    """
    Cross-entropy loss for complex-valued logits using magnitude.
    
    This loss function converts complex logits to real probabilities by
    taking the magnitude (absolute value) of the complex numbers. This
    simulates the "measurement" step in quantum mechanics where the
    quantum wavefunction collapses to a classical probability.
    
    Args:
        complex_logits (torch.Tensor): Complex-valued logits from the network
        target (torch.Tensor): Integer target labels
        
    Returns:
        torch.Tensor: Cross-entropy loss value
    """
    # Take magnitude as the logits (this is our "measurement")
    real_logits = torch.abs(complex_logits)
    return nn.CrossEntropyLoss()(real_logits, target)


def complex_mse_loss(complex_logits, target):
    """
    Mean squared error loss for complex-valued logits using magnitude.
    
    Alternative to cross-entropy that uses MSE on the magnitude of
    complex outputs. This can be useful when you want to minimize
    the squared difference between predicted and target magnitudes.
    
    Args:
        complex_logits (torch.Tensor): Complex-valued logits from the network
        target (torch.Tensor): Integer target labels
        
    Returns:
        torch.Tensor: MSE loss value
    """
    magnitude = torch.abs(complex_logits)
    target_one_hot = torch.zeros_like(magnitude)
    target_one_hot.scatter_(1, target.unsqueeze(1), 1)
    return nn.MSELoss()(magnitude, target_one_hot)


def phase_aware_loss(complex_logits, target, phase_weight=0.01):
    """
    Loss function that considers both magnitude and phase information.
    
    This loss combines standard cross-entropy on magnitude with a
    phase regularization term that encourages phase diversity. The
    phase diversity can help prevent the network from getting stuck
    in local minima where all outputs have similar phases.
    
    Args:
        complex_logits (torch.Tensor): Complex-valued logits from the network
        target (torch.Tensor): Integer target labels
        phase_weight (float): Weight for the phase regularization term
        
    Returns:
        torch.Tensor: Combined loss value
    """
    magnitude = torch.abs(complex_logits)
    phase = torch.angle(complex_logits)
    
    # Standard cross-entropy on magnitude
    ce_loss = nn.CrossEntropyLoss()(magnitude, target)
    
    # Phase regularization (encourage diverse phases)
    # Higher variance means more diverse phases
    phase_var = torch.var(phase, dim=1).mean()
    
    # Combine losses: classification + phase diversity
    return ce_loss - phase_weight * phase_var


def complex_kl_divergence_loss(complex_logits, target_distribution):
    """
    KL divergence loss for complex-valued outputs.
    
    This loss measures the difference between the predicted complex
    distribution and a target distribution. Useful for tasks where
    you want to match a specific complex-valued distribution.
    
    Args:
        complex_logits (torch.Tensor): Complex-valued logits from the network
        target_distribution (torch.Tensor): Target complex distribution
        
    Returns:
        torch.Tensor: KL divergence loss value
    """
    # Convert complex to real by taking magnitude
    pred_magnitude = torch.abs(complex_logits)
    target_magnitude = torch.abs(target_distribution)
    
    # Normalize to probability distributions
    pred_probs = torch.softmax(pred_magnitude, dim=1)
    target_probs = torch.softmax(target_magnitude, dim=1)
    
    return nn.KLDivLoss(reduction='batchmean')(torch.log(pred_probs), target_probs)
