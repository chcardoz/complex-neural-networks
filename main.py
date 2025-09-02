#!/usr/bin/env python3
"""
Main entry point for complex neural network experiments.

This script runs comprehensive experiments comparing real-valued and
complex-valued neural networks on the MNIST dataset. It can be run
from the command line to execute all experiments and generate results.
"""

import torch
import torch.optim as optim
from data.mnist_loader import MNISTDataLoader
from models import ComplexMLP, RealMLP
from training import Trainer
from training.losses import complex_cross_entropy_loss, phase_aware_loss
from utils.visualization import plot_training_results, analyze_complex_weights, visualize_complex_activations


def run_experiments(num_epochs=10, batch_size=128):
    """
    Run comprehensive experiments comparing different model architectures.
    
    Args:
        num_epochs: Number of training epochs for each model
        batch_size: Batch size for training
        
    Returns:
        dict: Dictionary containing all training results
    """
    print("=" * 60)
    print("COMPLEX NEURAL NETWORK EXPERIMENTS")
    print("=" * 60)
    
    results = {}
    
    # Load data
    print("\nLoading MNIST dataset...")
    data_loader = MNISTDataLoader(batch_size=batch_size)
    print(f"Dataset info: {data_loader.get_data_info()}")
    
    # ========= Real-valued baseline ==========
    print("\n" + "="*50)
    print("Training Real-valued MLP...")
    
    # Create real-valued model
    real_model = RealMLP()
    real_trainer = Trainer(
        model=real_model,
        train_loader=data_loader.train_loader,
        test_loader=data_loader.test_loader,
        device='cpu'
    )
    
    real_results = real_trainer.train(num_epochs, verbose=True)
    results['Real MLP'] = (real_results['train_losses'], real_results['test_accuracies'])
    
    print(f"Real MLP - Final accuracy: {real_results['test_accuracies'][-1]:.4f}")
    print(f"Real MLP - Parameter count: {real_model.get_parameter_count():,}")
    
    # ========= Complex-valued models ==========
    print("\n" + "="*50)
    print("Training Complex-valued MLPs...")
    
    # Different activation functions
    activations = ['complex_relu', 'mod_relu', 'z_relu']
    loss_functions = [
        ('magnitude_ce', complex_cross_entropy_loss),
        ('phase_aware', phase_aware_loss)
    ]
    
    for activation in activations:
        for loss_name, loss_fn in loss_functions:
            print(f"\n--- Training Complex MLP - Activation: {activation}, Loss: {loss_name} ---")
            
            # Create complex model
            complex_model = ComplexMLP(activation=activation)
            
            # Create trainer with specific loss function
            complex_trainer = Trainer(
                model=complex_model,
                train_loader=data_loader.train_loader,
                test_loader=data_loader.test_loader,
                loss_fn=loss_fn,
                device='cpu'
            )
            
            # Train the model
            complex_results = complex_trainer.train(num_epochs, verbose=True)
            
            # Store results
            model_name = f'Complex MLP ({activation}, {loss_name})'
            results[model_name] = (complex_results['train_losses'], complex_results['test_accuracies'])
            
            print(f"{model_name} - Final accuracy: {complex_results['test_accuracies'][-1]:.4f}")
            print(f"{model_name} - Parameter count: {complex_model.get_parameter_count():,}")
    
    return results, data_loader


def analyze_results(results, data_loader):
    """
    Analyze and visualize the experimental results.
    
    Args:
        results: Dictionary containing training results
        data_loader: Data loader instance for sample data
    """
    print("\n" + "="*50)
    print("ANALYZING RESULTS")
    print("=" * 50)
    
    # Plot training results
    print("\nGenerating training plots...")
    plot_training_results(results, save_path="training_results.png")
    
    # Analyze complex models
    print("\nAnalyzing complex model weights...")
    
    # Get a sample complex model for analysis
    sample_model = ComplexMLP(activation='mod_relu')
    sample_input = data_loader.X_test[:1]  # Single sample for analysis
    
    # Train briefly for analysis
    print("Training sample model for analysis...")
    opt = optim.Adam(sample_model.parameters(), lr=0.001)
    for _ in range(5):
        for x, y in data_loader.train_loader[:10]:  # Just a few batches
            opt.zero_grad()
            x_complex = data_loader.get_complex_input(x)
            out = sample_model(x_complex)
            loss = complex_cross_entropy_loss(out, y)
            loss.backward()
            opt.step()
    
    # Analyze weights
    analyze_complex_weights(sample_model)
    
    # Visualize activations
    print("\nVisualizing complex activations...")
    visualize_complex_activations(sample_model, sample_input, save_path="activation_analysis.png")


def main():
    """Main function to run experiments."""
    try:
        # Run experiments
        results, data_loader = run_experiments(num_epochs=100, batch_size=128)
        
        # Analyze results
        analyze_results(results, data_loader)
        
        # Print summary
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("=" * 60)
        
        for model_name, (losses, accs) in results.items():
            print(f"{model_name}:")
            print(f"  Final Loss: {losses[-1]:.4f}")
            print(f"  Final Accuracy: {accs[-1]:.4f}")
            print(f"  Best Accuracy: {max(accs):.4f}")
            print()
        
        print("Experiments completed successfully!")
        print("Check the generated plots for detailed analysis.")
        
    except Exception as e:
        print(f"Error during experiments: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
