import math
import random
import matplotlib.pyplot as plt

lstm_weights = []
lstm_biases = []
output_list = []
mse_history = []
data_points = []

learning_rate = 0.0
prev_hidden_state = 0.0
prev_cell_state = 0.0
current_error = 0.0
max_mse_scaling = 0.0
reset_network_flag = 0

math_return_val = 0.0

def sigmoid_or_tanh(func_type, x_val):
    global math_return_val
    try:
        if func_type == 1:
            math_return_val = 1.0 / (1.0 + math.exp(0.0 - x_val))
        else:
            math_return_val = (2.0 / (1.0 + math.exp(0.0 - (2.0 * x_val)))) - 1.0
    except OverflowError:
        math_return_val = 0.0 if func_type == 1 else -1.0 if x_val < 0 else 1.0

def long_term_memory_remember(input_val):
    global prev_cell_state, math_return_val
    term = (prev_hidden_state * lstm_weights[0]) + (input_val * lstm_weights[1]) + lstm_biases[0]
    sigmoid_or_tanh(1, term)
    prev_cell_state = prev_cell_state * math_return_val

def potential_memory_remember(input_val):
    global prev_cell_state, math_return_val
    term_sig = (prev_hidden_state * lstm_weights[2]) + (input_val * lstm_weights[3]) + lstm_biases[1]
    sigmoid_or_tanh(1, term_sig)
    cache = math_return_val
    term_tanh = (prev_hidden_state * lstm_weights[4]) + (input_val * lstm_weights[5]) + lstm_biases[2]
    sigmoid_or_tanh(2, term_tanh)
    prev_cell_state = prev_cell_state + (cache * math_return_val)

def potential_short_term_memory(input_val):
    global prev_hidden_state, math_return_val
    sigmoid_or_tanh(2, prev_cell_state)
    cache = math_return_val
    term = (prev_hidden_state * lstm_weights[6]) + (input_val * lstm_weights[7]) + lstm_biases[3]
    sigmoid_or_tanh(1, term)
    prev_hidden_state = cache * math_return_val

def create_lstm(phs_arg, pcs_arg, input_val, is_new_network):
    global lstm_weights, lstm_biases, prev_hidden_state, prev_cell_state
    if is_new_network:
        lstm_weights.clear()
        for _ in range(8):
            lstm_weights.append(random.uniform(-0.5, 0.0))
        lstm_biases.clear()
        for _ in range(4):
            lstm_biases.append(0.0)
    prev_hidden_state = phs_arg
    prev_cell_state = pcs_arg
    long_term_memory_remember(input_val)
    potential_memory_remember(input_val)
    potential_short_term_memory(input_val)

def calculate_mse(is_probing):
    global current_error, max_mse_scaling
    k = 0
    sq_sum = 0.0
    for k in range(len(output_list)):
        if k < len(data_points):
            diff = data_points[k] - output_list[k]
            sq_sum = sq_sum + (diff * diff)
    mean_sq = sq_sum / len(output_list) if len(output_list) > 0 else 0
    if not is_probing:
        if mean_sq > max_mse_scaling:
            max_mse_scaling = mean_sq
        mse_history.append(mean_sq)
    else:
        current_error = mean_sq
    if len(mse_history) > 1:
        pass 

def draw_graph():
    plt.clf()
    x_data = []
    y_data = []
    for i, val in enumerate(data_points):
        x_data.append(i * (150 / len(data_points)))
        y_data.append(val * 150)
    plt.plot(x_data, y_data, color='purple', linewidth=1)
    x_out = []
    y_out = []
    for i, val in enumerate(output_list):
        x_out.append(i * (150 / len(output_list)))
        y_out.append(val * 150)
    plt.plot(x_out, y_out, color='blue', linewidth=1)
    if max_mse_scaling > 0:
        x_mse = []
        y_mse = []
        for i, val in enumerate(mse_history):
            x_mse.append(i * (150 / len(mse_history)))
            y_mse.append((val / max_mse_scaling) * 150)
        plt.plot(x_mse, y_mse, color='red', linewidth=1)
    plt.draw()
    plt.pause(0.01)

def train_network(iterations, is_probing):
    global output_list, prev_hidden_state, prev_cell_state, reset_network_flag
    if reset_network_flag == 1:
        prev_cell_state = 0.0
        prev_hidden_state = 0.0
    for _ in range(iterations):
        output_list.clear()
        output_list.append(0.0)
        max_val = 0.0
        for i in range(len(data_points) - 1):
            create_lstm(prev_hidden_state, prev_cell_state, data_points[i], (reset_network_flag == 1))
            if reset_network_flag == 1:
                reset_network_flag = 0
            output_list.append(prev_hidden_state)
            if prev_hidden_state > max_val:
                max_val = prev_hidden_state
        calculate_mse(is_probing)
        if not is_probing:
            draw_graph()
            backpropagate_weights()
            backpropagate_biases()

def backpropagate_weights():
    global current_error
    weight_index = len(lstm_weights) - 1
    for _ in range(len(lstm_weights)):
        train_network(1, True)
        old_error = current_error
        lstm_weights[weight_index] += 0.0001
        train_network(1, True)
        change_in_error = old_error - current_error
        lstm_weights[weight_index] -= 0.0001
        update_val = (change_in_error / 0.0001) * learning_rate
        lstm_weights[weight_index] += update_val
        weight_index -= 1

def backpropagate_biases():
    global current_error
    bias_index = len(lstm_biases) - 1
    for _ in range(len(lstm_biases)):
        train_network(1, True)
        old_error = current_error
        lstm_biases[bias_index] += 0.0001
        train_network(1, True)
        change_in_error = old_error - current_error
        lstm_biases[bias_index] -= 0.0001
        update_val = (change_in_error / 0.0001) * learning_rate
        lstm_biases[bias_index] += update_val
        bias_index -= 1

def when_green_flag_clicked():
    global reset_network_flag, learning_rate, max_mse_scaling, current_error
    mse_history.clear()
    reset_network_flag = 1
    learning_rate = 1.0
    max_mse_scaling = 0.0
    current_error = 1.0 
    plt.ion() 
    plt.show()
    while current_error >= 1e-8:
        train_network(1, False)
        if len(mse_history) > 1500:
            mse_history.pop(0)
            max_mse_scaling = 0.0
        if not (learning_rate < 0.002):
            learning_rate += -0.001
        #print(f"MSE: {current_error:.8f} | LR: {learning_rate:.4f}")

if __name__ == "__main__":
    try:
        with open("data.txt", "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    data_points.append(float(line))
        if not data_points:
            print("Error: data.txt is empty")
        else:
            when_green_flag_clicked()
    except FileNotFoundError:
        print("Error: data.txt file not found in the directory.")
