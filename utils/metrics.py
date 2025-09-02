"""
Evaluation metrics for neural networks.

This module provides functions to evaluate model performance,
including accuracy calculation for both real and complex outputs.
"""

import torch
from typing import Union


def accuracy(outputs: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calculate classification accuracy.
    
    For complex-valued outputs, this function uses the magnitude
    (absolute value) to determine the predicted class. This simulates
    the "measurement" process in quantum mechanics.
    
    Args:
        outputs: Model outputs (can be real or complex)
        target: True labels
        
    Returns:
        float: Accuracy as a proportion (0.0 to 1.0)
    """
    if torch.is_complex(outputs):
        # For complex outputs, use magnitude for prediction
        logits = torch.abs(outputs)
    else:
        # For real outputs, use directly
        logits = outputs
    
    # Get predicted class (argmax)
    preds = logits.argmax(dim=1)
    
    # Calculate accuracy
    return (preds == target).float().mean().item()


def complex_magnitude_accuracy(outputs: torch.Tensor, target: torch.Tensor) -> float:
    """
    Calculate accuracy using only the magnitude of complex outputs.
    
    This is equivalent to the standard accuracy function but explicitly
    emphasizes that we're using magnitude for complex outputs.
    
    Args:
        outputs: Complex model outputs
        target: True labels
        
    Returns:
        float: Accuracy using magnitude-based predictions
    """
    if not torch.is_complex(outputs):
        raise ValueError("This function is designed for complex outputs")
    
    magnitude = torch.abs(outputs)
    preds = magnitude.argmax(dim=1)
    return (preds == target).float().mean().item()


def phase_diversity(outputs: torch.Tensor) -> float:
    """
    Calculate the diversity of phases in complex outputs.
    
    Higher phase diversity indicates that the network is using
    the full range of complex phases, which can be beneficial
    for learning complex patterns.
    
    Args:
        outputs: Complex model outputs
        
    Returns:
        float: Average phase variance across samples
    """
    if not torch.is_complex(outputs):
        raise ValueError("This function is designed for complex outputs")
    
    # Calculate phase of each output
    phases = torch.angle(outputs)
    
    # Calculate variance of phases across the output dimension
    phase_var = torch.var(phases, dim=1).mean()
    
    return phase_var.item()


def magnitude_statistics(outputs: torch.Tensor) -> dict:
    """
    Calculate statistics of output magnitudes.
    
    Useful for understanding how the network distributes
    its output magnitudes across different classes.
    
    Args:
        outputs: Model outputs (real or complex)
        
    Returns:
        dict: Dictionary containing magnitude statistics
    """
    if torch.is_complex(outputs):
        magnitudes = torch.abs(outputs)
    else:
        magnitudes = outputs
    
    return {
        'mean_magnitude': magnitudes.mean().item(),
        'std_magnitude': magnitudes.std().item(),
        'min_magnitude': magnitudes.min().item(),
        'max_magnitude': magnitudes.max().item(),
        'magnitude_range': (magnitudes.max() - magnitudes.min()).item()
    }


def class_confidence(outputs: torch.Tensor, target: torch.Tensor) -> dict:
    """
    Calculate confidence metrics for each class.
    
    Measures how confident the model is in its predictions
    for each digit class.
    
    Args:
        outputs: Model outputs (real or complex)
        target: True labels
        
    Returns:
        dict: Dictionary with confidence metrics per class
    """
    if torch.is_complex(outputs):
        logits = torch.abs(outputs)
    else:
        logits = outputs
    
    # Convert to probabilities
    probs = torch.softmax(logits, dim=1)
    
    # Get predicted class and confidence
    preds = logits.argmax(dim=1)
    confidence = probs.max(dim=1)[0]
    
    # Calculate per-class statistics
    class_stats = {}
    for class_idx in range(10):  # MNIST has 10 classes
        class_mask = (target == class_idx)
        if class_mask.sum() > 0:
            class_conf = confidence[class_mask]
            class_stats[f'class_{class_idx}'] = {
                'mean_confidence': class_conf.mean().item(),
                'std_confidence': class_conf.std().item(),
                'sample_count': class_mask.sum().item()
            }
    
    return class_stats
