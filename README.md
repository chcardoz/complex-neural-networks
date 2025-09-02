# Complex Neural Networks

A comprehensive implementation of complex-valued neural networks for MNIST digit classification with interactive training and visualization using Streamlit.

## Features

- **Complex-valued neural networks** with different activation functions
- **Multiple activation functions**: Complex ReLU, Modulus ReLU, zReLU
- **Loss functions**: Magnitude-based cross-entropy, phase-aware loss
- **Real-valued baseline** for comparison
- **Interactive training** with real-time progress
- **Comprehensive visualization** of training metrics and complex number analysis
- **Streamlit web interface** for easy experimentation

## Installation

1. Install uv (if not already installed):
```bash
pip install uv
```

2. Install dependencies:
```bash
uv sync
```

## Usage

### Streamlit App (Recommended)
Run the interactive web interface:
```bash
streamlit run app.py
```

### Command Line
Run experiments directly:
```bash
python main.py
```

## Project Structure

```
complex-neural-networks/
├── app.py                 # Streamlit web application
├── main.py               # Command-line entry point
├── models/               # Neural network models
│   ├── __init__.py
│   ├── complex_mlp.py   # Complex-valued MLP
│   ├── real_mlp.py      # Real-valued MLP
│   └── activations.py   # Complex activation functions
├── training/             # Training utilities
│   ├── __init__.py
│   ├── trainer.py       # Training loop
│   └── losses.py        # Loss functions
├── data/                 # Data loading and preprocessing
│   ├── __init__.py
│   └── mnist_loader.py  # MNIST data loader
├── utils/                # Utility functions
│   ├── __init__.py
│   ├── metrics.py       # Accuracy and evaluation metrics
│   └── visualization.py # Plotting and analysis functions
└── pyproject.toml       # Project configuration
```

## Complex Neural Networks

This project implements complex-valued neural networks that operate on complex numbers throughout the forward pass. Key concepts:

- **Complex weights and biases**: All parameters are complex numbers
- **Complex activations**: Special activation functions that preserve complex properties
- **Wirtinger gradients**: Proper gradient computation for complex-valued functions
- **Phase preservation**: Maintaining phase information through the network

## Activation Functions

1. **Complex ReLU**: Applies ReLU to real and imaginary parts separately
2. **Modulus ReLU**: Preserves phase, applies ReLU to magnitude
3. **zReLU**: ReLU in specific complex direction (positive real and imaginary)

## Loss Functions

1. **Magnitude Cross-Entropy**: Uses magnitude of complex outputs for classification
2. **Phase-Aware Loss**: Considers both magnitude and phase diversity

## Results

The complex-valued networks typically achieve similar or better accuracy compared to real-valued baselines while maintaining rich complex representations. The phase information provides additional degrees of freedom for learning complex patterns in the data.
