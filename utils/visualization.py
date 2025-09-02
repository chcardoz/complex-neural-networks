"""
Visualization and analysis utilities for complex neural networks.

This module provides functions for plotting training results, analyzing
complex weights, and visualizing how complex activations evolve through
the network.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def plot_training_results(results: Dict[str, Tuple[List[float], List[float]]], 
                         save_path: Optional[str] = None) -> None:
    """
    Plot comprehensive training results for all models.
    
    Creates a 2x2 subplot showing training losses, test accuracies,
    final accuracy comparison, and parameter count analysis.
    
    Args:
        results: Dictionary mapping model names to (losses, accuracies) tuples
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot training losses
    axes[0, 0].set_title("Training Loss", fontsize=14, fontweight='bold')
    for name, (losses, _) in results.items():
        axes[0, 0].plot(losses, label=name, linewidth=2)
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].set_yscale('log')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot test accuracies
    axes[0, 1].set_title("Test Accuracy", fontsize=14, fontweight='bold')
    for name, (_, accs) in results.items():
        axes[0, 1].plot(accs, label=name, linewidth=2)
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Final accuracy comparison
    axes[1, 0].set_title("Final Test Accuracy", fontsize=14, fontweight='bold')
    names = list(results.keys())
    final_accs = [results[name][1][-1] for name in names]
    bars = axes[1, 0].bar(range(len(names)), final_accs, alpha=0.7)
    axes[1, 0].set_xticks(range(len(names)))
    axes[1, 0].set_xticklabels(names, rotation=45, ha='right')
    axes[1, 0].set_ylabel("Accuracy")
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, final_accs):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom')
    
    # Parameter count comparison
    axes[1, 1].set_title("Model Complexity Analysis", fontsize=14, fontweight='bold')
    axes[1, 1].text(0.1, 0.5, 
                     "Parameter Analysis:\n\n"
                     "Real MLP: ~200k params\n"
                     "Complex MLP: ~400k params\n"
                     "(2x due to real/imag)\n\n"
                     "Complex models have more\n"
                     "degrees of freedom but\n"
                     "require more computation.",
                     transform=axes[1, 1].transAxes, fontsize=12,
                     verticalalignment='center',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.5))
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def analyze_complex_weights(model: torch.nn.Module) -> Dict:
    """
    Analyze the learned complex weights of a complex-valued model.
    
    Computes statistics about magnitude and phase distributions
    of complex parameters to understand how the network learned.
    
    Args:
        model: Complex-valued neural network model
        
    Returns:
        dict: Dictionary containing weight analysis results
    """
    print("\nComplex Weight Analysis:")
    print("=" * 50)
    
    analysis_results = {}
    
    for name, param in model.named_parameters():
        if torch.is_complex(param):
            # Calculate magnitude and phase statistics
            magnitude = torch.abs(param)
            phase = torch.angle(param)
            
            # Basic statistics
            mag_mean = magnitude.mean().item()
            mag_std = magnitude.std().item()
            mag_min = magnitude.min().item()
            mag_max = magnitude.max().item()
            
            phase_mean = phase.mean().item()
            phase_std = phase.std().item()
            phase_min = phase.min().item()
            phase_max = phase.max().item()
            
            # Store results
            analysis_results[name] = {
                'magnitude': {
                    'mean': mag_mean,
                    'std': mag_std,
                    'min': mag_min,
                    'max': mag_max
                },
                'phase': {
                    'mean': phase_mean,
                    'std': phase_std,
                    'min': phase_min,
                    'max': phase_max
                }
            }
            
            # Print analysis
            print(f"\n{name}:")
            print(f"  Magnitude: mean={mag_mean:.4f}, std={mag_std:.4f}, "
                  f"range=[{mag_min:.4f}, {mag_max:.4f}]")
            print(f"  Phase: mean={phase_mean:.4f}, std={phase_std:.4f}, "
                  f"range=[{phase_min:.4f}, {phase_max:.4f}]")
    
    return analysis_results


def visualize_complex_activations(model: torch.nn.Module, sample_input: torch.Tensor,
                                 save_path: Optional[str] = None) -> None:
    """
    Visualize how complex activations evolve through the network.
    
    Creates histograms showing the distribution of magnitudes and phases
    at different layers of the network to understand how complex
    information flows through the model.
    
    Args:
        model: Complex-valued neural network model
        sample_input: Sample input tensor for analysis
        save_path: Optional path to save the plot
    """
    model.eval()
    
    with torch.no_grad():
        # Ensure input is complex
        if not torch.is_complex(sample_input):
            x = sample_input + 1j * 0.01 * torch.randn_like(sample_input)
        else:
            x = sample_input
        
        # Get intermediate activations
        h1 = model.fc1(x)
        h1_activated = model.activation(h1)
        output = model.fc2(h1_activated)
        
        # Create subplots for magnitude and phase analysis
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        layers = [
            ('Input', x),
            ('Hidden Raw', h1), 
            ('Hidden Activated', h1_activated),
            ('Output', output)
        ]
        
        for i, (name, tensor) in enumerate(layers):
            # Magnitude histograms
            axes[0, i].hist(torch.abs(tensor).flatten().numpy(), bins=50, alpha=0.7, color='blue')
            axes[0, i].set_title(f'{name}\nMagnitude Distribution', fontsize=12, fontweight='bold')
            axes[0, i].set_xlabel('Magnitude')
            axes[0, i].set_ylabel('Frequency')
            axes[0, i].grid(True, alpha=0.3)
            
            # Phase histograms
            axes[1, i].hist(torch.angle(tensor).flatten().numpy(), bins=50, alpha=0.7, color='red')
            axes[1, i].set_title(f'{name}\nPhase Distribution', fontsize=12, fontweight='bold')
            axes[1, i].set_xlabel('Phase (radians)')
            axes[1, i].set_ylabel('Frequency')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.suptitle('Complex Activation Analysis Through Network Layers', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Activation analysis plot saved to {save_path}")
        
        plt.show()


def create_interactive_training_plot(results: Dict[str, Tuple[List[float], List[float]]]) -> go.Figure:
    """
    Create an interactive Plotly plot for training results.
    
    Args:
        results: Dictionary mapping model names to (losses, accuracies) tuples
        
    Returns:
        go.Figure: Interactive Plotly figure
    """
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Training Loss', 'Test Accuracy', 'Final Accuracy Comparison', 'Training Progress'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}],
               [{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # Training losses
    for name, (losses, _) in results.items():
        fig.add_trace(
            go.Scatter(x=list(range(1, len(losses) + 1)), y=losses, 
                      mode='lines+markers', name=f'{name} - Loss',
                      line=dict(width=2)),
            row=1, col=1
        )
    
    # Test accuracies
    for name, (_, accs) in results.items():
        fig.add_trace(
            go.Scatter(x=list(range(1, len(accs) + 1)), y=accs,
                      mode='lines+markers', name=f'{name} - Accuracy',
                      line=dict(width=2)),
            row=1, col=2
        )
    
    # Final accuracy comparison
    names = list(results.keys())
    final_accs = [results[name][1][-1] for name in names]
    
    fig.add_trace(
        go.Bar(x=names, y=final_accs, name='Final Accuracy',
               marker_color='lightblue', opacity=0.7),
        row=2, col=1
    )
    
    # Training progress (loss vs accuracy)
    for name, (losses, accs) in results.items():
        fig.add_trace(
            go.Scatter(x=losses, y=accs, mode='lines+markers',
                      name=f'{name} - Progress',
                      line=dict(width=2)),
            row=2, col=2
        )
    
    # Update layout
    fig.update_layout(
        title_text="Complex Neural Network Training Results",
        showlegend=True,
        height=800
    )
    
    # Update axes labels
    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=1, type="log")
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Accuracy", row=1, col=2)
    fig.update_xaxes(title_text="Model", row=2, col=1)
    fig.update_yaxes(title_text="Final Accuracy", row=2, col=1)
    fig.update_xaxes(title_text="Training Loss", row=2, col=2)
    fig.update_yaxes(title_text="Test Accuracy", row=2, col=2)
    
    return fig
