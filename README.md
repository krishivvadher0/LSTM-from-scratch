
### Project Overview: Manual LSTM Implementation
This project features a Long Short-Term Memory (LSTM) Neural Network designed for trend analysis. Originally built in Scratch in 2023, the architecture was  translated directly into Python.

Unlike standard implementations that rely on deep learning libraries (like TensorFlow or PyTorch), this project builds the LSTM cell from first principles, manually handling the operations and state updates to demonstrate the underlying logic of Recurrent Neural Networks.

**Reference:** [Simplified Math Behind Complex LSTM Equations](https://medium.com/@leenabora1/simplified-math-behind-complex-lstm-equations-66cff0d52d78)

### Key Features
*   **Manual Architecture:** The LSTM cell is constructed from scratch, explicitly calculating the Forget, Input, and Output gates using raw mathematical operations without abstraction layers.
*   **Numerical Gradient Estimation:** Instead of standard backpropagation (chain rule), the network learns via finite difference approximation. It perturbs weights slightly to measure error changes, effectively estimating gradients numerically.
*   **Real-Time Visualisation:** Utilises Matplotlib to render a dynamic graph during training, displaying the input data (purple), the network's prediction (blue), and the Mean Squared Error history (red).

### Architecture & Mathematical Logic
**1. Activation Function**
*   **Function:** `sigmoid_or_tanh(func_type, x_val)`
*   This helper function manages non-linearity, switching modes based on the `func_type`:
    *   **Sigmoid (Type 1):** Used for gates to output values between 0 and 1.
        *Equation:* f(x) = 1 / (1 + e^-x)
    *   **Tanh (Type 2):** Used for cell state/candidate values to output values between -1 and 1.
        *Equation:* f(x) = (2 / (1 + e^-2x)) - 1

**2. The Forget Gate**
*   **Function:** `long_term_memory_remember(input_val)`
*   **Purpose:** Determines how much of the previous cell state should be retained or discarded.
*   **Logic:** Calculates a weighted sum of the previous hidden state and current input, adds a bias, and passes it through a Sigmoid activation.
*   **Operation:** Performs element-wise multiplication on the global `prev_cell_state`.
    *Equation:* C_new = C_prev * sigmoid(W_f * [h_prev, x] + b_f)

**3. The Input Gate & Update**
*   **Function:** `potential_memory_remember(input_val)`
*   **Purpose:** Decides what new information to store in the cell state.
*   **Logic:** Combines two layers:
    *   *Input Gate Layer (Sigmoid):* Decides which values will be updated.
    *   *Candidate Layer (Tanh):* Creates a vector of new candidate values.
*   **Operation:** Adds the product of these layers to the global `prev_cell_state`.
    *Equation:* C_final = C_prev + (sigmoid(W_i...) * tanh(W_c...))

**4. The Output Gate**
*   **Function:** `potential_short_term_memory(input_val)`
*   **Purpose:** Determines the new hidden state (the network's output for the current step).
*   **Logic:** Passes the current `prev_cell_state` through Tanh (pushing values between -1 and 1) and multiplies it by the Sigmoid output gate.
*   **Operation:** Updates the global `prev_hidden_state`.
    *Equation:* h_new = tanh(C_final) * sigmoid(W_o * [h_prev, x] + b_o)

### Training Methodology
The model employs a numerical approach to gradient descent:
1.  **Forward Pass:** The network iterates through the sequence, updating states based on inputs and weights.
2.  **Error Calculation:** Calculates the Mean Squared Error (MSE) between predictions and actual data.
3.  **Weight Perturbation:** The network adjusts a specific weight by a tiny amount.
4.  **Re-evaluation:** It re-runs the forward pass to check for error improvement.
5.  **Update:** The weight is updated proportional to the improvement (gradient) and the `learning_rate`.
6.  **Loop:** This process repeats for all 8 weights and 4 biases until the error drops below the threshold (1e-8).

### Dependencies
*   **Python 3.x**
*   **Matplotlib:** Required for live graphing and visualisation.

