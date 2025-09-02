"""
Training utilities for complex neural networks.

This module provides training loops, evaluation functions, and training
management for both real and complex-valued neural networks.
"""

import torch
import torch.optim as optim
from typing import Dict, List, Tuple, Optional, Callable
from utils.metrics import accuracy


class Trainer:
    """
    Training manager for neural networks with comprehensive logging and evaluation.
    
    This class handles the complete training pipeline including training loops,
    validation, progress tracking, and result storage. It can work with both
    real and complex-valued models.
    
    Attributes:
        model: Neural network model to train
        optimizer: PyTorch optimizer
        train_loader: Training data loader
        test_loader: Test data loader
        device: Device to run training on (CPU/GPU)
        complex_model: Whether the model is complex-valued
        loss_fn: Loss function to use
        results: Dictionary storing training results
    """
    
    def __init__(self, model, train_loader, test_loader, 
                 optimizer=None, loss_fn=None, device='cpu'):
        """
        Initialize the trainer.
        
        Args:
            model: Neural network model
            train_loader: Training data loader
            test_loader: Test data loader
            optimizer: PyTorch optimizer (if None, Adam with lr=0.001 is used)
            loss_fn: Loss function (if None, appropriate default is selected)
            device: Device to run training on
        """
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.device = device
        self.complex_model = torch.is_complex(next(model.parameters())) if list(model.parameters()) else False
        
        # Set default optimizer if none provided
        if optimizer is None:
            self.optimizer = optim.Adam(model.parameters(), lr=0.001)
        else:
            self.optimizer = optimizer
            
        # Set default loss function if none provided
        if loss_fn is None:
            if self.complex_model:
                from training.losses import complex_cross_entropy_loss
                self.loss_fn = complex_cross_entropy_loss
            else:
                self.loss_fn = torch.nn.CrossEntropyLoss()
        else:
            self.loss_fn = loss_fn
            
        # Move model to device
        self.model.to(device)
        
        # Initialize results storage
        self.results = {
            'train_losses': [],
            'test_accuracies': [],
            'epochs': []
        }
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number
            
        Returns:
            Tuple of (average training loss, test accuracy)
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (x, y) in enumerate(self.train_loader):
            # Move data to device
            x, y = x.to(self.device), y.to(self.device)
            
            # Convert to complex if needed (let the model handle dtype conversion)
            if self.complex_model and not torch.is_complex(x):
                x = x + 1j * 0.01 * torch.randn_like(x)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(x)
            loss = self.loss_fn(outputs, y)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Print progress every 50 batches
            if batch_idx % 50 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        
        # Evaluate on test set
        test_acc = self.evaluate()
        
        return avg_loss, test_acc
    
    def evaluate(self) -> float:
        """
        Evaluate the model on the test set.
        
        Returns:
            Test accuracy
        """
        self.model.eval()
        total_acc = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for x, y in self.test_loader:
                x, y = x.to(self.device), y.to(self.device)
                
                # Convert to complex if needed (let the model handle dtype conversion)
                if self.complex_model and not torch.is_complex(x):
                    x = x + 1j * 0.01 * torch.randn_like(x)
                
                outputs = self.model(x)
                acc = accuracy(outputs, y)
                total_acc += acc
                num_batches += 1
        
        return total_acc / num_batches
    
    def train(self, num_epochs: int, verbose: bool = True) -> Dict:
        """
        Train the model for the specified number of epochs.
        
        Args:
            num_epochs: Number of training epochs
            verbose: Whether to print progress
            
        Returns:
            Dictionary containing training results
        """
        if verbose:
            print(f"Starting training for {num_epochs} epochs...")
            print(f"Model type: {'Complex' if self.complex_model else 'Real'}")
            print(f"Device: {self.device}")
            print(f"Training samples: {len(self.train_loader)} batches")
            print(f"Test samples: {len(self.test_loader)} batches")
            print("-" * 50)
        
        for epoch in range(1, num_epochs + 1):
            # Train one epoch
            train_loss, test_acc = self.train_epoch(epoch)
            
            # Store results
            self.results['epochs'].append(epoch)
            self.results['train_losses'].append(train_loss)
            self.results['test_accuracies'].append(test_acc)
            
            if verbose:
                print(f"Epoch {epoch:2d}: Loss={train_loss:.4f}, Test Acc={test_acc:.4f}")
        
        if verbose:
            print("-" * 50)
            print(f"Training completed! Final test accuracy: {self.results['test_accuracies'][-1]:.4f}")
        
        return self.results
    
    def get_final_metrics(self) -> Dict:
        """
        Get final training metrics.
        
        Returns:
            Dictionary with final loss and accuracy
        """
        if not self.results['train_losses']:
            return {}
        
        return {
            'final_train_loss': self.results['train_losses'][-1],
            'final_test_accuracy': self.results['test_accuracies'][-1],
            'best_test_accuracy': max(self.results['test_accuracies']),
            'total_epochs': len(self.results['epochs'])
        }
    
    def save_model(self, filepath: str):
        """
        Save the trained model.
        
        Args:
            filepath: Path to save the model
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'results': self.results,
            'complex_model': self.complex_model
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """
        Load a previously saved model.
        
        Args:
            filepath: Path to the saved model
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.results = checkpoint['results']
        print(f"Model loaded from {filepath}")

