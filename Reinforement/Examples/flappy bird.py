import pygame
import random
import numpy as np

# Game Constants
pygame.init()
WIDTH, HEIGHT = 400, 600
BIRD_X = 50
GRAVITY = 0.25
FLAP = -6
PIPE_WIDTH = 60
PIPE_GAP = 150
FPS = 60
POPULATION_SIZE = 100
MUTATION_RATE = 0.1
INPUT_SIZE = 4  # bird_y, bird_vel, pipe_x, pipe_gap_y
WHITE, BLACK, BLUE, RED = (255, 255, 255), (0, 0, 0), (0, 0, 255), (255, 0, 0)

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("NeuroEvolution Flappy Bird")
clock = pygame.time.Clock()

class Pipe:
    def __init__(self):
        self.x = WIDTH
        self.height = random.randint(100, HEIGHT - PIPE_GAP - 100)

    def update(self):
        self.x -= 3

    def offscreen(self):
        return self.x < -PIPE_WIDTH

class Bird:
    def __init__(self, brain=None):
        self.y = HEIGHT // 2
        self.vel = 0
        self.alive = True
        self.score = 0
        self.fitness = 0
        self.brain = brain if brain is not None else np.random.randn(INPUT_SIZE)

    def flap(self):
        self.vel = FLAP

    def update(self):
        self.vel += GRAVITY
        self.y += self.vel
        self.score += 1  # Reward for staying alive

    def get_state(self, pipe):
        return np.array([
            self.y / HEIGHT,
            self.vel / 10,
            (pipe.x - BIRD_X) / WIDTH,
            pipe.height / HEIGHT
        ])

    def decide(self, pipe):
        state = self.get_state(pipe)
        output = np.dot(state, self.brain)
        return output > 0  # Flap if positive

    def mutate(self):
        new_brain = self.brain.copy()
        for i in range(len(new_brain)):
            if random.random() < MUTATION_RATE:
                new_brain[i] += np.random.randn() * 0.5
        return new_brain

# Evolution Logic
def next_generation(birds):
    # Sort birds by score (fitness)
    birds.sort(key=lambda b: b.score, reverse=True)
    best = birds[:2]  # Select top 2
    new_birds = []
    for _ in range(POPULATION_SIZE):
        parent = random.choice(best)
        child_brain = parent.mutate()
        new_birds.append(Bird(brain=child_brain))
    return new_birds

# Main Evolution Loop
generation = 1
birds = [Bird() for _ in range(POPULATION_SIZE)]

while True:
    pipes = [Pipe()]
    frame = 0

    while any(b.alive for b in birds):
        frame += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()

        # Add pipes periodically
        if frame % 90 == 0:
            pipes.append(Pipe())

        # Update pipes
        for pipe in pipes:
            pipe.update()
        pipes = [p for p in pipes if not p.offscreen()]

        # Get next pipe
        next_pipe = None
        for pipe in pipes:
            if pipe.x + PIPE_WIDTH > BIRD_X:
                next_pipe = pipe
                break

        # Update birds
        for bird in birds:
            if not bird.alive:
                continue
            if bird.decide(next_pipe):
                bird.flap()
            bird.update()

            # Collision with ground/ceiling
            if bird.y < 0 or bird.y > HEIGHT:
                bird.alive = False

            # Collision with pipe
            in_x = BIRD_X + 20 > next_pipe.x and BIRD_X < next_pipe.x + PIPE_WIDTH
            hit_top = bird.y < next_pipe.height
            hit_bottom = bird.y + 20 > next_pipe.height + PIPE_GAP
            if in_x and (hit_top or hit_bottom):
                bird.alive = False

        # Render
        screen.fill(WHITE)
        for bird in birds:
            if bird.alive:
                pygame.draw.rect(screen, BLUE, (BIRD_X, bird.y, 20, 20))
        for pipe in pipes:
            pygame.draw.rect(screen, BLACK, (pipe.x, 0, PIPE_WIDTH, pipe.height))
            pygame.draw.rect(screen, BLACK, (pipe.x, pipe.height + PIPE_GAP, PIPE_WIDTH, HEIGHT - pipe.height - PIPE_GAP))

        # Draw generation info
        font = pygame.font.SysFont(None, 24)
        gen_text = font.render(f"Gen: {generation}", True, RED)
        screen.blit(gen_text, (10, 10))

        pygame.display.flip()
        clock.tick(FPS)

    # Generation complete
    best_score = max(bird.score for bird in birds)
    print(f"Generation {generation} finished. Best Score: {best_score}")
    birds = next_generation(birds)
    generation += 1
