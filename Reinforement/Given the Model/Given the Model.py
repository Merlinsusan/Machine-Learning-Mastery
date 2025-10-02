import numpy as np

# Transition matrix (deterministic chain)
transitions = np.array([
    [0, 1, 0, 0],  # From state 0 → 1
    [0, 0, 1, 0],  # From state 1 → 2
    [0, 0, 0, 1],  # From state 2 → 3
    [0, 0, 0, 0]   # From state 3 → terminal
])

# Rewards for each state
rewards = np.array([0, 0, 0, 1])

# Initialize value function
value = np.zeros(4)

# Value Iteration loop
gamma = 0.9
for _ in range(10):
    new_value = rewards + gamma * np.sum(transitions * value, axis=1)
    value = new_value

# Extract optimal policy (best next state from each state)
policy = np.argmax(transitions * value, axis=1)

# Print results
print("Value function:", value)
print("Optimal policy (best next state from each state):", policy)
