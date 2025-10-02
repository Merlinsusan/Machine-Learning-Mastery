import numpy as np

# States and transitions
states = np.arange(4)
transitions = np.array([
    [0.7, 0.3, 0.0, 0.0],  # From state 0
    [0.0, 0.6, 0.4, 0.0],  # From state 1
    [0.0, 0.0, 0.5, 0.5],  # From state 2
    [0.0, 0.0, 0.0, 1.0]   # From state 3 (terminal)
])
rewards = np.array([0, 0, 0, 1])
gamma = 0.9

# Initialize value function
value = np.zeros(4)

# Value iteration
for _ in range(20):
    new_value = np.zeros_like(value)
    for s in states:
        new_value[s] = rewards[s] + gamma * np.dot(transitions[s], value)
    value = new_value

print("Value function:", value)
