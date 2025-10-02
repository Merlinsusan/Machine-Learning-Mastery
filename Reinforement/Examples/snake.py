import pygame
import random
import numpy as np
from collections import deque

# --- Game Config ---
WIDTH, HEIGHT = 400, 400
BLOCK_SIZE = 20
FPS = 15
WHITE, BLACK, RED, GREEN = (255, 255, 255), (0, 0, 0), (255, 0, 0), (0, 255, 0)

# --- Directions ---
UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
DIRECTION_VECTORS = {UP: (0, -1), RIGHT: (1, 0), DOWN: (0, 1), LEFT: (-1, 0)}

# --- Pygame Init ---
pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Q-Learning Snake")
clock = pygame.time.Clock()

class SnakeGame:
    def __init__(self):
        self.reset()

    def reset(self):
        self.snake = deque([(WIDTH // 2, HEIGHT // 2)])
        self.direction = RIGHT
        self.score = 0
        self.food = self._place_food()
        return self._get_state()

    def _place_food(self):
        while True:
            x = random.randint(0, (WIDTH - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = random.randint(0, (HEIGHT - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            if (x, y) not in self.snake:
                return (x, y)

    def _get_state(self):
        head = self.snake[0]
        dx, dy = DIRECTION_VECTORS[self.direction]
        front = (head[0] + dx * BLOCK_SIZE, head[1] + dy * BLOCK_SIZE)
        left_dir = (self.direction - 1) % 4
        right_dir = (self.direction + 1) % 4
        lx, ly = DIRECTION_VECTORS[left_dir]
        rx, ry = DIRECTION_VECTORS[right_dir]
        left = (head[0] + lx * BLOCK_SIZE, head[1] + ly * BLOCK_SIZE)
        right = (head[0] + rx * BLOCK_SIZE, head[1] + ry * BLOCK_SIZE)

        def is_collision(pos):
            x, y = pos
            return (x < 0 or x >= WIDTH or y < 0 or y >= HEIGHT or pos in self.snake)

        food_x, food_y = self.food
        state = [
            is_collision(front),       # Danger ahead
            is_collision(left),        # Danger left
            is_collision(right),       # Danger right
            food_x < head[0],          # Food left
            food_x > head[0],          # Food right
            food_y < head[1],          # Food up
            food_y > head[1]           # Food down
        ]
        return np.array(state, dtype=int)

    def play_step(self, action):
        # Action: 0 = straight, 1 = right, 2 = left
        if action == 1:  # right turn
            self.direction = (self.direction + 1) % 4
        elif action == 2:  # left turn
            self.direction = (self.direction - 1) % 4

        dx, dy = DIRECTION_VECTORS[self.direction]
        head_x, head_y = self.snake[0]
        new_head = (head_x + dx * BLOCK_SIZE, head_y + dy * BLOCK_SIZE)

        # Collision check
        if new_head in self.snake or not (0 <= new_head[0] < WIDTH and 0 <= new_head[1] < HEIGHT):
            return -10, True, self.score

        self.snake.appendleft(new_head)

        if new_head == self.food:
            self.score += 1
            reward = 10
            self.food = self._place_food()
        else:
            self.snake.pop()
            reward = 0

        return reward, False, self.score

    def render(self):
        screen.fill(BLACK)
        for x, y in self.snake:
            pygame.draw.rect(screen, GREEN, pygame.Rect(x, y, BLOCK_SIZE, BLOCK_SIZE))
        fx, fy = self.food
        pygame.draw.rect(screen, RED, pygame.Rect(fx, fy, BLOCK_SIZE, BLOCK_SIZE))
        pygame.display.flip()

class Agent:
    def __init__(self, state_size, action_size):
        self.q_table = np.zeros((2 ** state_size, action_size))
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1
        self.state_size = state_size
        self.action_size = action_size

    def _state_to_index(self, state):
        return int("".join(map(str, state)), 2)

    def get_action(self, state):
        idx = self._state_to_index(state)
        if np.random.rand() < self.epsilon:
            return random.randint(0, self.action_size - 1)
        return np.argmax(self.q_table[idx])

    def update(self, state, action, reward, next_state):
        idx = self._state_to_index(state)
        next_idx = self._state_to_index(next_state)
        best_next = np.max(self.q_table[next_idx])
        self.q_table[idx, action] += self.alpha * (reward + self.gamma * best_next - self.q_table[idx, action])

# --- Training ---
episodes = 100
game = SnakeGame()
agent = Agent(state_size=7, action_size=3)

for episode in range(episodes):
    state = game.reset()
    total_reward = 0
    done = False
    while not done:
        pygame.event.pump()  # Ensure window stays responsive
        action = agent.get_action(state)
        reward, done, score = game.play_step(action)
        next_state = game._get_state()
        agent.update(state, action, reward, next_state)
        state = next_state
        total_reward += reward
        game.render()
        clock.tick(FPS)
    print(f"Episode {episode+1}: Score = {score}, Reward = {total_reward}")

pygame.quit()
