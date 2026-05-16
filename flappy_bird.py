"""
NEAT Flappy Bird — AI Neural Network Trainer
═════════════════════════════════════════════

Neural networks learn to play Flappy Bird through neuroevolution (NEAT).
Features moving pipes, progressive difficulty, and dual-mode visualization.

Layout: [Controls 160px] [Game 600px] [Dashboard 500px] = 1260px
"""

import pygame
import random
import os
import neat
import pickle
import math

pygame.font.init()

from dashboard import (
    Dashboard, ControlsPanel, Scoreboard,
    get_network_activations, snapshot_genome,
    LEFT_PANEL_WIDTH, RIGHT_PANEL_WIDTH,
)

# ═══════════════════════════════════════════════════════════════════════════════
#  LAYOUT
# ═══════════════════════════════════════════════════════════════════════════════
GAME_WIDTH  = 600
TOTAL_WIDTH = LEFT_PANEL_WIDTH + GAME_WIDTH + RIGHT_PANEL_WIDTH
WIN_HEIGHT  = 800
FLOOR       = 730

# ═══════════════════════════════════════════════════════════════════════════════
#  FONTS
# ═══════════════════════════════════════════════════════════════════════════════
def _font(size, bold=False):
    for n in ["segoeui", "arial", "helvetica"]:
        try:
            f = pygame.font.SysFont(n, size, bold=bold)
            if f: return f
        except Exception:
            continue
    return pygame.font.SysFont(None, size, bold=bold)

STAT_FONT  = _font(38, True)
LABEL_FONT = _font(22)
SMALL_FONT = _font(16)

# ═══════════════════════════════════════════════════════════════════════════════
#  DISPLAY
# ═══════════════════════════════════════════════════════════════════════════════
WIN = pygame.display.set_mode((TOTAL_WIDTH, WIN_HEIGHT))
pygame.display.set_caption("NEAT Flappy Bird — AI Neural Network Trainer")
GAME_SURFACE = WIN.subsurface((LEFT_PANEL_WIDTH, 0, GAME_WIDTH, WIN_HEIGHT))

# ═══════════════════════════════════════════════════════════════════════════════
#  ASSETS
# ═══════════════════════════════════════════════════════════════════════════════
pipe_img = pygame.transform.scale2x(
    pygame.image.load(os.path.join("imgs", "pipe.png")).convert_alpha()
)
bg_img = pygame.transform.scale(
    pygame.image.load(os.path.join("imgs", "bg.png")).convert_alpha(), (600, 900)
)
bird_images = [
    pygame.transform.scale2x(
        pygame.image.load(os.path.join("imgs", "bird" + str(x) + ".png"))
    ) for x in range(1, 4)
]
base_img = pygame.transform.scale2x(
    pygame.image.load(os.path.join("imgs", "base.png")).convert_alpha()
)

# ═══════════════════════════════════════════════════════════════════════════════
#  DASHBOARD, CONTROLS & SCOREBOARD
# ═══════════════════════════════════════════════════════════════════════════════
dashboard      = Dashboard(LEFT_PANEL_WIDTH + GAME_WIDTH)
controls_panel = ControlsPanel(0)
scoreboard     = Scoreboard()

# ═══════════════════════════════════════════════════════════════════════════════
#  GAME STATE
# ═══════════════════════════════════════════════════════════════════════════════
gen           = 0
DRAW_LINES    = False
SPEED_OPTIONS = [1, 2, 3, 5, 10, 0]
speed_index      = 0
paused           = False
training_ended   = False
should_reset     = False


class TrainingEndedException(Exception):
    """Raised when the user presses E to end training early."""

# ── DIFFICULTY PRESETS (user adjustable with [ / ] keys) ─────────────────────
#  Each preset controls: base values + how fast difficulty scales over 100 gens
DIFFICULTY_PRESETS = [
    {  # 0 = EASY — very gradual, stays easy until gen 60+
        "name": "Easy", "base_gap": 200, "base_vel": 5.0,
        "gap_decay": 0.3, "vel_growth": 0.012,
        "min_gap": 160, "max_vel": 6.2, "moving_score": 30,
    },
    {  # 1 = MEDIUM — moderate curve, medium by gen 30-40
        "name": "Medium", "base_gap": 190, "base_vel": 5.3,
        "gap_decay": 0.5, "vel_growth": 0.02,
        "min_gap": 150, "max_vel": 6.8, "moving_score": 20,
    },
    {  # 2 = HARD — challenging, hard by gen 40-50
        "name": "Hard", "base_gap": 175, "base_vel": 5.6,
        "gap_decay": 0.7, "vel_growth": 0.03,
        "min_gap": 140, "max_vel": 7.2, "moving_score": 12,
    },
]


# ═══════════════════════════════════════════════════════════════════════════════
#  GAME CLASSES
# ═══════════════════════════════════════════════════════════════════════════════
class Bird:
    """Bird class representing the flappy bird"""
    MAX_ROTATION = 25
    IMGS = bird_images
    ROT_VEL = 20
    ANIMATION_TIME = 5

    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.tilt = 0
        self.tick_count = 0
        self.vel = 0
        self.height = self.y
        self.img_count = 0
        self.img = self.IMGS[0]

    def jump(self):
        self.vel = -10.5
        self.tick_count = 0
        self.height = self.y

    def move(self):
        self.tick_count += 1
        d = self.vel * self.tick_count + 0.5 * 3 * self.tick_count ** 2
        if d >= 16:
            d = 16
        if d < 0:
            d -= 2
        self.y += d

        if d < 0 or self.y < self.height + 50:
            if self.tilt < self.MAX_ROTATION:
                self.tilt = self.MAX_ROTATION
        else:
            if self.tilt > -90:
                self.tilt -= self.ROT_VEL

    def draw(self, win):
        self.img_count += 1
        if self.img_count <= self.ANIMATION_TIME:
            self.img = self.IMGS[0]
        elif self.img_count <= self.ANIMATION_TIME * 2:
            self.img = self.IMGS[1]
        elif self.img_count <= self.ANIMATION_TIME * 3:
            self.img = self.IMGS[2]
        elif self.img_count <= self.ANIMATION_TIME * 4:
            self.img = self.IMGS[1]
        elif self.img_count == self.ANIMATION_TIME * 4 + 1:
            self.img = self.IMGS[0]
            self.img_count = 0
        if self.tilt <= -80:
            self.img = self.IMGS[1]
            self.img_count = self.ANIMATION_TIME * 2
        blitRotateCenter(win, self.img, (self.x, self.y), self.tilt)

    def get_mask(self):
        return pygame.mask.from_surface(self.img)


class Pipe:
    """Pipe with adjustable gap, speed, and moving (oscillation) support."""
    GAP = 200
    VEL = 5

    def __init__(self, x, gap=None, vel=None, moving=False,
                 move_speed=1.0, move_range=40):
        self.x = x
        self.height = 0
        if gap is not None:
            self.GAP = gap
        if vel is not None:
            self.VEL = vel

        # ── Moving pipe support ──────────────────────────────────────────
        self.moving = moving
        self.move_speed = move_speed
        self.move_range = move_range
        self.move_offset = 0.0
        self.move_dir = random.choice([-1, 1])

        self.top = 0
        self.bottom = 0
        self.base_height = 0
        self.PIPE_TOP = pygame.transform.flip(pipe_img, False, True)
        self.PIPE_BOTTOM = pipe_img
        self.passed = False
        self.set_height()

    def set_height(self):
        self.height = random.randrange(50, 450)
        self.base_height = self.height
        self.top = self.height - self.PIPE_TOP.get_height()
        self.bottom = self.height + self.GAP

    def move(self):
        self.x -= self.VEL

        # ── Oscillate up/down if moving ──────────────────────────────────
        if self.moving:
            self.move_offset += self.move_speed * self.move_dir
            if abs(self.move_offset) >= self.move_range:
                self.move_dir *= -1
            self.height = int(self.base_height + self.move_offset)
            # Clamp height so pipes stay on screen
            self.height = max(50, min(450, self.height))
            self.top = self.height - self.PIPE_TOP.get_height()
            self.bottom = self.height + self.GAP

    def draw(self, win):
        win.blit(self.PIPE_TOP, (self.x, self.top))
        win.blit(self.PIPE_BOTTOM, (self.x, self.bottom))

        # ── Visual indicator for moving pipes ────────────────────────────
        if self.moving:
            cx = self.x + self.PIPE_TOP.get_width() // 2
            arr_y = self.height - 10
            ac = (255, 80, 80)
            # Up arrow
            pygame.draw.polygon(win, ac, [
                (cx, arr_y - 10), (cx - 4, arr_y - 4), (cx + 4, arr_y - 4)])
            # Down arrow
            pygame.draw.polygon(win, ac, [
                (cx, arr_y + 10), (cx - 4, arr_y + 4), (cx + 4, arr_y + 4)])

    def collide(self, bird, win):
        bird_mask = bird.get_mask()
        top_mask = pygame.mask.from_surface(self.PIPE_TOP)
        bottom_mask = pygame.mask.from_surface(self.PIPE_BOTTOM)
        top_offset = (self.x - bird.x, self.top - round(bird.y))
        bottom_offset = (self.x - bird.x, self.bottom - round(bird.y))
        b_point = bird_mask.overlap(bottom_mask, bottom_offset)
        t_point = bird_mask.overlap(top_mask, top_offset)
        return bool(b_point or t_point)


class Base:
    """Moving floor of the game"""
    VEL = 5
    WIDTH = base_img.get_width()
    IMG = base_img

    def __init__(self, y, vel=None):
        self.y = y
        self.x1 = 0
        self.x2 = self.WIDTH
        if vel is not None:
            self.VEL = vel

    def move(self):
        self.x1 -= self.VEL
        self.x2 -= self.VEL
        if self.x1 + self.WIDTH < 0:
            self.x1 = self.x2 + self.WIDTH
        if self.x2 + self.WIDTH < 0:
            self.x2 = self.x1 + self.WIDTH

    def draw(self, win):
        win.blit(self.IMG, (self.x1, self.y))
        win.blit(self.IMG, (self.x2, self.y))


# ═══════════════════════════════════════════════════════════════════════════════
#  UTILITY
# ═══════════════════════════════════════════════════════════════════════════════
def blitRotateCenter(surf, image, topleft, angle):
    rotated = pygame.transform.rotate(image, angle)
    new_rect = rotated.get_rect(center=image.get_rect(topleft=topleft).center)
    surf.blit(rotated, new_rect.topleft)


def make_pipe(x, gap, vel, score, moving_score=20, min_gap=150):
    """Create a pipe with random gap variation + moving after score threshold."""
    # Gentle variable gap: randomize ±10px around current_gap
    actual_gap = gap + random.randint(-10, 10)
    # Safety floor: bird is ~48px tall, gap must always be passable
    actual_gap = max(min_gap, actual_gap)

    # Moving pipes activate at moving_score threshold
    moving = score >= moving_score
    if moving:
        s_over = score - moving_score
        move_speed = min(2.0, 0.6 + s_over * 0.08)
        move_range = min(65, 20 + s_over * 2)
    else:
        move_speed = 0
        move_range = 0

    return Pipe(x, actual_gap, vel, moving, move_speed, move_range)


# ═══════════════════════════════════════════════════════════════════════════════
#  DRAW WINDOW
# ═══════════════════════════════════════════════════════════════════════════════
def draw_window(win, birds, pipes, base, score, gen_num, pipe_ind, best_idx=0):
    g = GAME_SURFACE

    if gen_num == 0:
        gen_num = 1

    g.blit(bg_img, (0, 0))

    for pipe in pipes:
        pipe.draw(g)

    base.draw(g)

    for i, bird in enumerate(birds):
        if DRAW_LINES:
            try:
                pygame.draw.line(g, (255, 0, 0),
                    (bird.x + bird.img.get_width() / 2,
                     bird.y + bird.img.get_height() / 2),
                    (pipes[pipe_ind].x + pipes[pipe_ind].PIPE_TOP.get_width() / 2,
                     pipes[pipe_ind].height), 5)
                pygame.draw.line(g, (255, 0, 0),
                    (bird.x + bird.img.get_width() / 2,
                     bird.y + bird.img.get_height() / 2),
                    (pipes[pipe_ind].x + pipes[pipe_ind].PIPE_BOTTOM.get_width() / 2,
                     pipes[pipe_ind].bottom), 5)
            except IndexError:
                pass

        if i == best_idx and len(birds) > 1:
            cx = int(bird.x + bird.img.get_width() / 2)
            cy = int(bird.y + bird.img.get_height() / 2)
            glow = pygame.Surface((64, 64), pygame.SRCALPHA)
            pygame.draw.circle(glow, (255, 200, 50, 45), (32, 32), 32)
            g.blit(glow, (cx - 32, cy - 32))

        bird.draw(g)

    # HUD
    sc_txt = STAT_FONT.render(f"Score: {score}", True, (20, 25, 45))
    sc_bg = pygame.Surface((sc_txt.get_width() + 24, 44), pygame.SRCALPHA)
    pygame.draw.rect(sc_bg, (255, 255, 255, 180), (0, 0, sc_bg.get_width(), 44), border_radius=8)
    pygame.draw.rect(sc_bg, (210, 214, 225, 255), (0, 0, sc_bg.get_width(), 44), 2, border_radius=8)
    g.blit(sc_bg, (GAME_WIDTH - sc_txt.get_width() - 30, 6))
    g.blit(sc_txt, (GAME_WIDTH - sc_txt.get_width() - 18, 10))

    info_bg = pygame.Surface((155, 100), pygame.SRCALPHA)
    pygame.draw.rect(info_bg, (255, 255, 255, 180), (0, 0, 155, 100), border_radius=8)
    pygame.draw.rect(info_bg, (210, 214, 225, 255), (0, 0, 155, 100), 2, border_radius=8)
    g.blit(info_bg, (8, 8))
    g.blit(LABEL_FONT.render(f"Gen: {gen_num}", True, (20, 25, 45)), (18, 14))
    g.blit(LABEL_FONT.render(f"Alive: {len(birds)}", True, (20, 25, 45)), (18, 40))
    speed = SPEED_OPTIONS[speed_index]
    g.blit(LABEL_FONT.render(f"Speed: {'MAX' if speed == 0 else f'{speed}x'}",
                             True, (0, 110, 230)), (18, 66))

    # Moving pipes warning
    m = dashboard.metrics
    if m.pipes_moving:
        warn_bg = pygame.Surface((170, 24), pygame.SRCALPHA)
        pygame.draw.rect(warn_bg, (200, 0, 0, 120), (0, 0, 170, 24), border_radius=6)
        g.blit(warn_bg, (GAME_WIDTH // 2 - 85, FLOOR + 15))
        g.blit(SMALL_FONT.render("PIPES ARE MOVING!", True, (255, 200, 200)),
               (GAME_WIDTH // 2 - 78, FLOOR + 17))

    if paused:
        po = pygame.Surface((GAME_WIDTH, WIN_HEIGHT), pygame.SRCALPHA)
        po.fill((255, 255, 255, 120))
        g.blit(po, (0, 0))
        g.blit(STAT_FONT.render("PAUSED", True, (230, 100, 0)),
               (GAME_WIDTH // 2 - 70, WIN_HEIGHT // 2 - 25))
        g.blit(SMALL_FONT.render("P to resume  |  SPACE to step",
               True, (40, 45, 65)),
               (GAME_WIDTH // 2 - 120, WIN_HEIGHT // 2 + 25))

    controls_panel.render(win, m)
    dashboard.render(win)
    pygame.display.update()


# ═══════════════════════════════════════════════════════════════════════════════
#  NEAT EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
def eval_genomes(genomes, config):
    global WIN, gen, DRAW_LINES, speed_index, paused, training_ended, should_reset
    win = WIN
    gen += 1

    # Check if user ended training
    if training_ended:
        raise TrainingEndedException("User ended training")

    # ── Difficulty scaling (uses preset + gradual gen-based ramp) ────────
    m = dashboard.metrics
    dp = DIFFICULTY_PRESETS[m.difficulty_preset]
    ga = max(0, gen - 2)
    current_gap = dp["base_gap"] if not m.gap_shrink_enabled \
        else max(dp["min_gap"], dp["base_gap"] - ga * dp["gap_decay"])
    current_vel = min(dp["max_vel"], dp["base_vel"] + ga * dp["vel_growth"])
    moving_score = dp["moving_score"]
    min_gap = dp["min_gap"]

    m.generation = gen
    m.pipe_gap = int(current_gap)
    m.pipe_speed = round(current_vel, 1)
    m.reset_gen_deaths()

    # ── Create networks and birds ────────────────────────────────────────
    nets, birds, ge = [], [], []
    for genome_id, genome in genomes:
        genome.fitness = 0
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        nets.append(net)
        birds.append(Bird(230, 350))
        ge.append(genome)

    m.total_population = len(birds)

    base = Base(FLOOR, current_vel)
    pipes = [make_pipe(700, int(current_gap), current_vel, 0, moving_score, min_gap)]
    score = 0
    clock = pygame.time.Clock()
    pipe_ind = 0
    run_loop = True
    step_frame = False

    while run_loop and len(birds) > 0:
        speed = SPEED_OPTIONS[speed_index]
        if speed != 0:
            clock.tick(30 * speed)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                scoreboard.end_session(m.best_score_session, gen,
                                       m.current_best_fitness)
                pygame.quit()
                quit()

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_PLUS, pygame.K_EQUALS,
                                 pygame.K_RIGHT, pygame.K_UP):
                    speed_index = min(len(SPEED_OPTIONS) - 1, speed_index + 1)
                elif event.key in (pygame.K_MINUS, pygame.K_LEFT, pygame.K_DOWN):
                    speed_index = max(0, speed_index - 1)
                elif event.key == pygame.K_0:
                    speed_index = len(SPEED_OPTIONS) - 1
                elif event.key == pygame.K_1:
                    speed_index = 0
                elif event.key == pygame.K_p:
                    paused = not paused
                elif event.key == pygame.K_SPACE:
                    if paused:
                        step_frame = True
                elif event.key == pygame.K_d:
                    DRAW_LINES = not DRAW_LINES
                elif event.key == pygame.K_v:
                    modes = ["beginner", "advanced", "network", "history"]
                    idx = modes.index(m.viz_mode) if m.viz_mode in modes else 0
                    m.viz_mode = modes[(idx + 1) % 4]
                elif event.key == pygame.K_LEFTBRACKET:
                    m.difficulty_preset = max(0, m.difficulty_preset - 1)
                elif event.key == pygame.K_RIGHTBRACKET:
                    m.difficulty_preset = min(2, m.difficulty_preset + 1)
                elif event.key == pygame.K_g:
                    m.gap_shrink_enabled = not m.gap_shrink_enabled
                elif event.key == pygame.K_e:
                    training_ended = True
                    raise TrainingEndedException("User ended training")
                elif event.key == pygame.K_r:
                    training_ended = True
                    should_reset = True
                    raise TrainingEndedException("User reset training")
                # History navigation (works in any mode)
                elif event.key in (pygame.K_COMMA, pygame.K_LESS):
                    if m.genome_snapshots:
                        m.history_index = max(0, m.history_index - 1)
                elif event.key in (pygame.K_PERIOD, pygame.K_GREATER):
                    if m.genome_snapshots:
                        m.history_index = min(len(m.genome_snapshots) - 1,
                                              m.history_index + 1)
                elif event.key == pygame.K_HOME:
                    m.history_index = 0
                elif event.key == pygame.K_END:
                    if m.genome_snapshots:
                        m.history_index = len(m.genome_snapshots) - 1

        m.paused = paused
        m.speed_multiplier = SPEED_OPTIONS[speed_index]

        if paused and not step_frame:
            draw_window(WIN, birds, pipes, base, score, gen, pipe_ind)
            clock.tick(30)
            continue
        step_frame = False

        m.gen_frames += 1
        m.best_gen_frames = max(m.best_gen_frames, m.gen_frames)

        pipe_ind = 0
        if len(birds) > 0 and len(pipes) > 1:
            if birds[0].x > pipes[0].x + pipes[0].PIPE_TOP.get_width():
                pipe_ind = 1

        # Best bird
        best_idx, best_fit = 0, -1e9
        for i, g in enumerate(ge):
            f = g.fitness if g.fitness is not None else 0
            if f > best_fit:
                best_fit = f
                best_idx = i

        # Neural network activation
        for x, bird in enumerate(birds):
            ge[x].fitness += 0.1
            bird.move()

            inputs = (
                bird.y,
                abs(bird.y - pipes[pipe_ind].height),
                abs(bird.y - pipes[pipe_ind].bottom),
            )
            output = nets[x].activate(inputs)

            if x == best_idx:
                m.update_best_genome_info(ge[x], nets[x], inputs, output[0])

            if output[0] > 0.5:
                bird.jump()

        base.move()

        # ── Collisions ───────────────────────────────────────────────────
        to_remove = set()
        rem = []
        add_pipe = False

        for pipe in pipes:
            pipe.move()
            for i, bird in enumerate(birds):
                if i not in to_remove and pipe.collide(bird, win):
                    ge[i].fitness -= 1
                    to_remove.add(i)
                    m.deaths_pipe += 1

            if pipe.x + pipe.PIPE_TOP.get_width() < 0:
                rem.append(pipe)

            if not pipe.passed and len(birds) > 0 and pipe.x < birds[0].x:
                pipe.passed = True
                add_pipe = True

        for i, bird in enumerate(birds):
            if i not in to_remove:
                if bird.y + bird.img.get_height() - 10 >= FLOOR:
                    to_remove.add(i)
                    m.deaths_floor += 1
                elif bird.y < -50:
                    to_remove.add(i)
                    m.deaths_ceiling += 1

        for i in sorted(to_remove, reverse=True):
            nets.pop(i)
            ge.pop(i)
            birds.pop(i)

        if add_pipe:
            score += 1
            for genome in ge:
                genome.fitness += 5
            pipes.append(make_pipe(GAME_WIDTH, int(current_gap), current_vel,
                                   score, moving_score, min_gap))

            # Update moving pipes status in metrics
            m.pipes_moving = score >= moving_score
            if m.pipes_moving:
                m.pipe_move_range = min(80, 25 + (score - 5) * 3)

        for r in rem:
            pipes.remove(r)

        m.update_score(score)
        m.alive_count = len(birds)
        scoreboard.update(score, gen, best_fit if best_fit > -1e9 else 0)

        # Refresh best_idx
        best_idx, best_fit = 0, -1e9
        if ge:
            for i, g in enumerate(ge):
                f = g.fitness if g.fitness is not None else 0
                if f > best_fit:
                    best_fit = f
                    best_idx = i

        draw_window(WIN, birds, pipes, base, score, gen, pipe_ind, best_idx)

        sdsp = "MAX" if SPEED_OPTIONS[speed_index] == 0 else \
               f"{SPEED_OPTIONS[speed_index]}x"
        pygame.display.set_caption(
            f"NEAT Flappy Bird  |  Gen {gen}  |  Score {score}  |  "
            f"Alive {len(birds)}/{m.total_population}  |  {sdsp}"
        )

    # ── End of generation — record fitness and topology ──────────────────
    fitnesses = [g.fitness for _, g in genomes if g.fitness is not None]
    if fitnesses:
        m.record_generation_end(max(fitnesses), sum(fitnesses) / len(fitnesses))

    # Record topology evolution of best genome
    best_end = max((g for _, g in genomes),
                   key=lambda g: g.fitness if g.fitness else 0,
                   default=None)
    if best_end:
        m.record_topology(gen, best_end)


# ═══════════════════════════════════════════════════════════════════════════════
#  CUSTOM REPORTER
# ═══════════════════════════════════════════════════════════════════════════════
class DashboardReporter(neat.reporting.BaseReporter):
    def post_evaluate(self, config, population, species, best_genome):
        dashboard.metrics.species_count = len(species.species)


# ═══════════════════════════════════════════════════════════════════════════════
#  HISTORY REPLAY LOOP
# ═══════════════════════════════════════════════════════════════════════════════
def history_loop():
    """Post-training history replay loop.

    Lets the user scrub through the evolution history, seeing the network
    architecture at each generation with diff highlighting.
    """
    global should_reset
    m = dashboard.metrics
    m.viz_mode = "history"
    if m.genome_snapshots:
        m.history_index = len(m.genome_snapshots) - 1  # start at latest
    m.training_ended = True

    clock = pygame.time.Clock()

    while True:
        clock.tick(30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                scoreboard.end_session(m.best_score_session, gen,
                                       m.current_best_fitness)
                pygame.quit()
                quit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    should_reset = True
                    return
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key in (pygame.K_COMMA, pygame.K_LESS,
                                 pygame.K_LEFT):
                    m.history_index = max(0, m.history_index - 1)
                    m.replay_playing = False
                if event.key in (pygame.K_PERIOD, pygame.K_GREATER,
                                 pygame.K_RIGHT):
                    if m.genome_snapshots:
                        m.history_index = min(
                            len(m.genome_snapshots) - 1,
                            m.history_index + 1)
                    m.replay_playing = False
                if event.key == pygame.K_SPACE:
                    m.replay_playing = not m.replay_playing
                if event.key == pygame.K_HOME:
                    m.history_index = 0
                    m.replay_playing = False
                if event.key == pygame.K_END:
                    if m.genome_snapshots:
                        m.history_index = len(m.genome_snapshots) - 1
                    m.replay_playing = False
                if event.key == pygame.K_v:
                    modes = ["beginner", "advanced", "network", "history"]
                    idx = modes.index(m.viz_mode) if m.viz_mode in modes else 0
                    m.viz_mode = modes[(idx + 1) % 4]

        # Auto-play: advance every 0.5s
        if m.replay_playing and m.genome_snapshots:
            m.replay_timer += 1
            if m.replay_timer >= 15:
                m.replay_timer = 0
                if m.history_index < len(m.genome_snapshots) - 1:
                    m.history_index += 1
                else:
                    m.replay_playing = False

        # Render
        g = GAME_SURFACE
        g.blit(bg_img, (0, 0))

        # Overlay on game area
        overlay = pygame.Surface((GAME_WIDTH, WIN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 180))
        g.blit(overlay, (0, 0))

        title = STAT_FONT.render("HISTORY MODE", True, (0, 110, 230))
        g.blit(title, (GAME_WIDTH // 2 - title.get_width() // 2, 120))

        if m.genome_snapshots:
            idx = min(m.history_index, len(m.genome_snapshots) - 1)
            gn = m.genome_snapshots[idx][0]
            sub = LABEL_FONT.render(
                f"Viewing Gen {gn}  ({idx + 1}/{len(m.genome_snapshots)})",
                True, (40, 45, 65))
        else:
            sub = LABEL_FONT.render("No evolution data recorded",
                                     True, (80, 88, 110))
        g.blit(sub, (GAME_WIDTH // 2 - sub.get_width() // 2, 180))

        status = "PLAYING" if m.replay_playing else "PAUSED"
        sc = (30, 170, 70) if m.replay_playing else (140, 145, 165)
        st = LABEL_FONT.render(status, True, sc)
        g.blit(st, (GAME_WIDTH // 2 - st.get_width() // 2, 220))

        nav = SMALL_FONT.render(
            "< > Navigate  |  SPACE Play  |  R Restart  |  ESC Exit",
            True, (80, 88, 110))
        g.blit(nav, (GAME_WIDTH // 2 - nav.get_width() // 2, 280))

        # Training summary
        sy = 360
        for line in [
            f"Total Generations:  {gen}",
            f"Best Score:  {m.best_score_session}",
            f"Best Fitness:  {m.current_best_fitness:.1f}",
            f"Final Nodes:  {m.node_count}",
            f"Final Connections:  {m.enabled_connections}",
        ]:
            lt = SMALL_FONT.render(line, True, (40, 45, 65))
            g.blit(lt, (GAME_WIDTH // 2 - lt.get_width() // 2, sy))
            sy += 22

        controls_panel.render(WIN, m)
        dashboard.render(WIN)
        pygame.display.update()


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def run(config_file):
    global gen, training_ended, should_reset

    while True:  # Outer loop allows reset
        gen = 0
        training_ended = False
        should_reset = False
        # Re-create fresh metrics for new training session
        from dashboard import TrainingMetrics
        dashboard.metrics = TrainingMetrics()

        config = neat.config.Config(
            neat.DefaultGenome, neat.DefaultReproduction,
            neat.DefaultSpeciesSet, neat.DefaultStagnation,
            config_file,
        )

        p = neat.Population(config)
        p.add_reporter(neat.StdOutReporter(True))
        stats = neat.StatisticsReporter()
        p.add_reporter(stats)
        p.add_reporter(DashboardReporter())

        try:
            winner = p.run(eval_genomes, 100)
        except TrainingEndedException:
            print(f"\nTraining ended by user at generation {gen}")
            winner = stats.best_genome()
        except Exception as e:
            print(f"\nTraining ended: {e}")
            winner = stats.best_genome()

        scoreboard.end_session(
            dashboard.metrics.best_score_session, gen,
            dashboard.metrics.current_best_fitness,
        )

        print("\n" + "=" * 60)
        print("  TRAINING COMPLETE" if not training_ended else "  TRAINING STOPPED")
        print("=" * 60)
        if winner:
            print(f"\nBest genome:\n{winner!s}")
        print(f"\nSession Summary:")
        print(f"  Generations:    {gen}")
        print(f"  Best Score:     {dashboard.metrics.best_score_session}")
        print(f"  Best Fitness:   {dashboard.metrics.current_best_fitness:.1f}")
        print(f"  All-Time Best:  {scoreboard.data['all_time_best_score']}")

        if winner:
            try:
                os.makedirs("output", exist_ok=True)
                import visualize
                visualize.plot_stats(stats, view=False,
                                     filename="output/avg_fitness.svg")
                visualize.plot_species(stats, view=False,
                                       filename="output/speciation.svg")
                visualize.draw_net(
                    config, winner, view=False,
                    filename="output/winner_network",
                    node_names={-1: "Bird Y", -2: "Dist Top",
                                -3: "Dist Bot", 0: "Jump"},
                )
                print("\n  Charts saved to output/ folder")
            except Exception as e:
                print(f"\n  Post-training charts skipped: {e}")

            try:
                with open("best.pickle", "wb") as f:
                    pickle.dump(winner, f)
                print("  Winner genome saved to best.pickle")
            except Exception as e:
                print(f"  Could not save winner: {e}")

        print("=" * 60)

        # Enter history replay mode (unless resetting)
        if not should_reset:
            history_loop()

        if should_reset:
            print("\n  Resetting training...\n")
            continue  # Restart the training loop
        else:
            break  # Exit completely


if __name__ == "__main__":
    local_dir = os.path.dirname(__file__)
    config_path = os.path.join(local_dir, "config-feedforward.txt")
    run(config_path)
