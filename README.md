This is a Long Short-Term Memory (LSTM) Neural Network for analysing trends in data that I had made in 2023. I had originally made the programe in scratch and then directly translated it into python. 

Key Features
Manual Architecture: The LSTM cell is built from scratch, explicitly calculating the Forget Gate, Input Gate, and Output Gate using raw math operations.

Numerical Gradient Descent: Instead of standard backpropagation (chain rule), the network learns by perturbing weights slightly to measure error changes, effectively estimating gradients via finite differences.
​

Real-Time Visualization: Uses matplotlib to render a dynamic graph showing the input data (purple), the network's prediction (blue), and the Mean Squared Error history (red) as it trains.

How It Works
Forward Pass: The network iterates through the data sequence. At each step, it updates its prev_hidden_state and prev_cell_state based on the current input and the learned weights/biases.
Error Calculation: After a full pass, it calculates the Mean Squared Error (MSE) between its predictions and the actual data.

Sigmoid is used for the gates(forget, input, output) to output values between 0 and 1. 
Tanh is then used for the cell state and candidate values

Training Loop:

The network tweaks a weight by a tiny amount.

It re-runs the forward pass to see if the error improved.

It updates the weight proportional to the improvement (gradient) and the learning_rate.

This process repeats for all 8 weights and 4 biases until the error drops below 1e-8.

Dependencies
Python 3.x

Matplotlib: For live graphing 
