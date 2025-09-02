#!/usr/bin/env python3
"""
Streamlit web application for complex neural network training and visualization.

This app provides an interactive interface for training different model
architectures, monitoring training progress, and analyzing results.
"""

import streamlit as st
import torch
import torch.optim as optim
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import numpy as np

# Import our modules
from data.mnist_loader import MNISTDataLoader
from models import ComplexMLP, RealMLP
from training import Trainer
from training.losses import complex_cross_entropy_loss, phase_aware_loss
from utils.metrics import accuracy, phase_diversity, magnitude_statistics
from utils.visualization import create_interactive_training_plot


# Page configuration
st.set_page_config(
    page_title="Complex Neural Networks",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .model-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .metric-box {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Complex Neural Networks</h1>', unsafe_allow_html=True)
    st.markdown("**Interactive training and visualization of complex-valued neural networks on MNIST**")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["Real-valued MLP", "Complex MLP (Complex ReLU)", "Complex MLP (Mod ReLU)", "Complex MLP (zReLU)"],
        help="Choose the neural network architecture to train"
    )
    
    # Training parameters
    st.sidebar.subheader("Training Parameters")
    num_epochs = st.sidebar.slider("Number of Epochs", 1, 20, 10)
    batch_size = st.sidebar.slider("Batch Size", 32, 256, 128, step=32)
    learning_rate = st.sidebar.selectbox("Learning Rate", [0.001, 0.01, 0.1], index=0)
    
    # Loss function selection (for complex models)
    if "Complex" in model_type:
        loss_function = st.sidebar.selectbox(
            "Loss Function",
            ["Magnitude Cross-Entropy", "Phase-Aware Loss"],
            help="Choose the loss function for complex models"
        )
    else:
        loss_function = "Standard Cross-Entropy"
    
    # Data loading
    st.sidebar.subheader("Data Configuration")
    test_size = st.sidebar.slider("Test Set Size (%)", 5, 20, 10)
    complex_input = st.sidebar.checkbox("Complex Input", value=False, help="Convert inputs to complex numbers")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Training Dashboard")
        
        # Training controls
        if st.button("🚀 Start Training", type="primary"):
            train_model(model_type, num_epochs, batch_size, learning_rate, 
                       loss_function, test_size/100, complex_input)
    
    with col2:
        st.header("Model Info")
        display_model_info(model_type, batch_size)
    
    # Training progress section
    if 'training_results' in st.session_state:
        st.header("Training Results")
        display_training_results()
    
    # Model analysis section
    if 'trained_model' in st.session_state:
        st.header("Model Analysis")
        analyze_trained_model()


def train_model(model_type, num_epochs, batch_size, learning_rate, loss_function, test_size, complex_input):
    """Train the selected model and store results."""
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        # Load data
        status_text.text("Loading MNIST dataset...")
        progress_bar.progress(10)
        
        data_loader = MNISTDataLoader(
            test_size=test_size,
            batch_size=batch_size,
            complex_input=complex_input
        )
        progress_bar.progress(20)
        
        # Create model
        status_text.text("Creating model...")
        if model_type == "Real-valued MLP":
            model = RealMLP()
            loss_fn = torch.nn.CrossEntropyLoss()
        else:
            activation = model_type.split("(")[1].split(")")[0]
            model = ComplexMLP(activation=activation)
            if loss_function == "Phase-Aware Loss":
                loss_fn = phase_aware_loss
            else:
                loss_fn = complex_cross_entropy_loss
        
        progress_bar.progress(30)
        
        # Create trainer
        status_text.text("Setting up trainer...")
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        trainer = Trainer(
            model=model,
            train_loader=data_loader.train_loader,
            test_loader=data_loader.test_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device='cpu'
        )
        progress_bar.progress(40)
        
        # Training loop with progress updates
        status_text.text("Training model...")
        results = {'train_losses': [], 'test_accuracies': [], 'epochs': []}
        
        for epoch in range(1, num_epochs + 1):
            # Train one epoch
            train_loss, test_acc = trainer.train_epoch(epoch)
            
            # Store results
            results['epochs'].append(epoch)
            results['train_losses'].append(train_loss)
            results['test_accuracies'].append(test_acc)
            
            # Update progress
            progress = 40 + (epoch / num_epochs) * 50
            progress_bar.progress(int(progress))
            status_text.text(f"Epoch {epoch}/{num_epochs} - Loss: {train_loss:.4f}, Acc: {test_acc:.4f}")
            
            # Small delay to show progress
            time.sleep(0.1)
        
        progress_bar.progress(100)
        status_text.text("Training completed!")
        
        # Store results in session state
        st.session_state.training_results = results
        st.session_state.trained_model = model
        st.session_state.data_loader = data_loader
        st.session_state.model_type = model_type
        
        # Success message
        st.success(f"✅ Training completed! Final accuracy: {test_acc:.4f}")
        
    except Exception as e:
        st.error(f"❌ Training failed: {str(e)}")
        st.exception(e)


def display_model_info(model_type, batch_size):
    """Display information about the selected model."""
    
    info_card = st.container()
    
    with info_card:
        st.markdown(f"""
        <div class="model-card">
            <h4>📊 Model Architecture</h4>
            <p><strong>Type:</strong> {model_type}</p>
            <p><strong>Input:</strong> 784 features (28×28 MNIST)</p>
            <p><strong>Hidden:</strong> 256 neurons</p>
            <p><strong>Output:</strong> 10 classes</p>
            <p><strong>Batch Size:</strong> {batch_size}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Parameter count estimate
        if "Complex" in model_type:
            param_count = "~400k (2× due to complex)"
            complexity = "High (complex-valued)"
        else:
            param_count = "~200k"
            complexity = "Standard (real-valued)"
        
        st.markdown(f"""
        <div class="metric-box">
            <h4>🔧 Model Complexity</h4>
            <p><strong>Parameters:</strong> {param_count}</p>
            <p><strong>Complexity:</strong> {complexity}</p>
        </div>
        """, unsafe_allow_html=True)


def display_training_results():
    """Display training results and plots."""
    
    results = st.session_state.training_results
    
    # Create tabs for different visualizations
    tab1, tab2, tab3 = st.tabs(["📈 Training Curves", "📊 Performance Metrics", "🎯 Interactive Plots"])
    
    with tab1:
        # Training curves
        col1, col2 = st.columns(2)
        
        with col1:
            # Loss plot
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=results['epochs'],
                y=results['train_losses'],
                mode='lines+markers',
                name='Training Loss',
                line=dict(color='red', width=2)
            ))
            fig_loss.update_layout(
                title="Training Loss",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                yaxis_type="log"
            )
            st.plotly_chart(fig_loss, width='stretch')
        
        with col2:
            # Accuracy plot
            fig_acc = go.Figure()
            fig_acc.add_trace(go.Scatter(
                x=results['epochs'],
                y=results['test_accuracies'],
                mode='lines+markers',
                name='Test Accuracy',
                line=dict(color='green', width=2)
            ))
            fig_acc.update_layout(
                title="Test Accuracy",
                xaxis_title="Epoch",
                yaxis_title="Accuracy"
            )
            st.plotly_chart(fig_acc, width='stretch')
    
    with tab2:
        # Performance metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Training Metrics")
            # Fix DataFrame display issues by ensuring proper data types
            metrics_data = {
                'Metric': ['Final Loss', 'Final Accuracy', 'Best Accuracy', 'Epochs Trained'],
                'Value': [
                    f"{results['train_losses'][-1]:.4f}",
                    f"{results['test_accuracies'][-1]:.4f}",
                    f"{max(results['test_accuracies']):.4f}",
                    str(len(results['epochs']))
                ]
            }
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df, width='stretch')
        
        with col2:
            st.subheader("📈 Progress Summary")
            # Loss improvement
            loss_improvement = results['train_losses'][0] - results['train_losses'][-1]
            st.metric("Loss Improvement", f"{loss_improvement:.4f}")
            
            # Accuracy improvement
            acc_improvement = results['test_accuracies'][-1] - results['test_accuracies'][0]
            st.metric("Accuracy Improvement", f"{acc_improvement:.4f}")
    
    with tab3:
        # Interactive plots
        st.subheader("🎯 Interactive Training Analysis")
        
        # Create interactive plot
        interactive_fig = create_interactive_training_plot({
            st.session_state.model_type: (results['train_losses'], results['test_accuracies'])
        })
        st.plotly_chart(interactive_fig, width='stretch')


def analyze_trained_model():
    """Analyze the trained model and display insights."""
    
    model = st.session_state.trained_model
    data_loader = st.session_state.data_loader
    
    # Create tabs for different analyses
    tab1, tab2, tab3 = st.tabs(["🔍 Weight Analysis", "📊 Activation Analysis", "🎨 Sample Predictions"])
    
    with tab1:
        st.subheader("Model Weight Analysis")
        
        if hasattr(model, 'get_parameter_count'):
            param_count = model.get_parameter_count()
            st.metric("Total Parameters", f"{param_count:,}")
        
        # Weight statistics
        if "Complex" in st.session_state.model_type:
            st.info("🔬 Complex-valued model detected. Analyzing complex weights...")
            
            # Get a sample batch for analysis
            sample_batch = data_loader.get_sample_batch('test')
            if sample_batch:
                x, y = sample_batch
                
                # Analyze weights
                weight_stats = {}
                for name, param in model.named_parameters():
                    if torch.is_complex(param):
                        magnitude = torch.abs(param)
                        phase = torch.angle(param)
                        
                        weight_stats[name] = {
                            'Magnitude Mean': f"{magnitude.mean().item():.4f}",
                            'Magnitude Std': f"{magnitude.std().item():.4f}",
                            'Phase Mean': f"{phase.mean().item():.4f}",
                            'Phase Std': f"{phase.std().item():.4f}"
                        }
                
                # Display weight statistics
                if weight_stats:
                    st.subheader("Complex Weight Statistics")
                    for name, stats in weight_stats.items():
                        with st.expander(f"📐 {name}"):
                            # Convert to DataFrame with proper string types
                            stats_df = pd.DataFrame(list(stats.items()), columns=['Metric', 'Value'])
                            st.dataframe(stats_df, width='stretch')
        else:
            st.info("📊 Real-valued model detected. Weight analysis available for complex models.")
    
    with tab2:
        st.subheader("Activation Analysis")
        
        # Get sample data
        sample_batch = data_loader.get_sample_batch('test')
        if sample_batch:
            x, y = sample_batch
            
            # Forward pass to get activations
            model.eval()
            with torch.no_grad():
                if "Complex" in st.session_state.model_type:
                    x_complex = data_loader.get_complex_input(x)
                    outputs = model(x_complex)
                    
                    # Analyze complex outputs
                    magnitude_stats = magnitude_statistics(outputs)
                    phase_div = phase_diversity(outputs)
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("📏 Magnitude Statistics")
                        for key, value in magnitude_stats.items():
                            st.metric(key.replace('_', ' ').title(), f"{value:.4f}")
                    
                    with col2:
                        st.subheader("🔄 Phase Analysis")
                        st.metric("Phase Diversity", f"{phase_div:.4f}")
                        
                        # Phase histogram
                        phases = torch.angle(outputs).flatten().numpy()
                        fig_phase = px.histogram(
                            x=phases,
                            title="Phase Distribution",
                            labels={'x': 'Phase (radians)', 'y': 'Frequency'}
                        )
                        st.plotly_chart(fig_phase, width='stretch')
                else:
                    outputs = model(x)
                    st.info("📊 Real-valued model outputs analyzed.")
    
    with tab3:
        st.subheader("Sample Predictions")
        
        # Get a few test samples
        sample_batch = data_loader.get_sample_batch('test')
        if sample_batch:
            x, y = sample_batch
            
            # Make predictions
            model.eval()
            with torch.no_grad():
                if "Complex" in st.session_state.model_type:
                    x_complex = data_loader.get_complex_input(x)
                    outputs = model(x_complex)
                    # Use magnitude for predictions
                    predictions = torch.abs(outputs).argmax(dim=1)
                else:
                    outputs = model(x)
                    predictions = outputs.argmax(dim=1)
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("🎯 Predictions vs Ground Truth")
                    # Fix DataFrame display by ensuring proper data types
                    results_data = {
                        'Sample': [str(i) for i in range(len(predictions))],
                        'Predicted': [str(p.item()) for p in predictions],
                        'Actual': [str(y_i.item()) for y_i in y],
                        'Correct': [str((p == y_i).item()) for p, y_i in zip(predictions, y)]
                    }
                    results_df = pd.DataFrame(results_data)
                    st.dataframe(results_df, width='stretch')
                
                with col2:
                    st.subheader("📊 Accuracy on Sample")
                    sample_acc = (predictions == y).float().mean().item()
                    st.metric("Sample Accuracy", f"{sample_acc:.2%}")


if __name__ == "__main__":
    main()
