import numpy as np

n_states = 3
gamma = 0.99
alpha = 0.01  

policy_weights = np.zeros(n_states)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()

def get_action(state):
    prob = 1 / (1 + np.exp(-policy_weights[state]))  
    return np.random.rand() < prob  

rewards_log = []

for episode in range(1000):
    states, actions, rewards = [], [], []
    state = 0

    while state < 3:
        action = get_action(state)
        reward = 1 if state == 2 and action else 0
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        state += 1

    G = sum(rewards)

    for s, a in zip(states, actions):
        prob = 1 / (1 + np.exp(-policy_weights[s]))
        grad = (a - prob) 
        policy_weights[s] += alpha * grad * G

    rewards_log.append(G)

print("Final policy weights:", policy_weights)
print("Average reward:", np.mean(rewards_log[-100:]))
