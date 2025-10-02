import numpy as np

# 4 states (0 to 3), 2 actions: 0 = stay, 1 = move right
Q = np.zeros((4, 2))
alpha = 0.1
gamma = 0.9
episodes = 1000

for ep in range(episodes):
    state = 0
    while state < 3:
        action = np.argmax(Q[state])  # Greedy action
        if np.random.rand() < 0.1:   # ε-greedy exploration
            action = np.random.choice([0, 1])

        next_state = state + 1 if action == 1 else state
        reward = 1 if next_state == 3 else 0
        Q[state, action] += alpha * (reward + gamma * np.max(Q[next_state]) - Q[state, action])
        state = next_state

# Print learned Q-table
print("Q-table:")
for s in range(4):
    print(f"State {s}: Stay={Q[s, 0]:.2f}, MoveRight={Q[s, 1]:.2f}")

# Simulate final episode
print("\nSimulation after training:")
state = 0
steps = [state]
while state < 3:
    action = np.argmax(Q[state])
    state = state + 1 if action == 1 else state
    steps.append(state)

print("Agent path:", steps)
