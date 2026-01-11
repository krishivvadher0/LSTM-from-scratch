# Replit.md

## Overview

This project implements a Long Short-Term Memory (LSTM) neural network from scratch in Python. The LSTM is designed for time series prediction, processing sequential data points stored in `data.txt`. The implementation includes core LSTM gates (forget gate, input gate, output gate) built using sigmoid and tanh activation functions, with support for training via gradient descent.

## User Preferences

Preferred communication style: Simple, everyday language.

## GitHub Integration
- **Manual Setup**: Using `GITHUB_TOKEN` secret for repository operations instead of native Replit connector.

## System Architecture

### Core Design Pattern
- **From-scratch implementation**: The LSTM is built without deep learning frameworks, using only Python's standard library (`math`, `random`) and `matplotlib` for visualization
- **Global state management**: Network state (weights, biases, hidden/cell states) is maintained through global variables for simplicity
- **Sequential processing**: Data is processed one point at a time through the LSTM gates

### LSTM Gate Structure
The network implements the standard LSTM architecture with three main operations:
1. **Forget Gate** (`long_term_memory_remember`): Controls what information to discard from cell state using sigmoid activation
2. **Input Gate** (`potential_memory_remember`): Determines what new information to store using sigmoid and tanh activations
3. **Output Gate** (`potential_short_term_memory`): Controls what parts of cell state to output using sigmoid and tanh activations

### Activation Functions
- **Sigmoid**: Used for gate outputs (values between 0 and 1)
- **Tanh**: Used for candidate values (values between -1 and 1)
- Overflow protection is implemented to handle extreme input values

### Data Flow
1. Load time series data from `data.txt` (50 normalized values between 0-1)
2. Process sequentially through LSTM gates
3. Track predictions in `output_list` and errors in `mse_history`
4. Visualize results using matplotlib

## External Dependencies

### Python Standard Library
- `math`: Mathematical operations (exp function for activation calculations)
- `random`: Weight initialization

### Third-Party Libraries
- `matplotlib.pyplot`: Plotting training progress and predictions

### Data Storage
- `data.txt`: Flat file containing normalized time series data (one value per line)
- No database required - all data is stored in memory during execution