"""
dashboard.py — Dual-Mode AI Training Visualization Dashboard
═════════════════════════════════════════════════════════════

Two visualization modes toggled with [V]:
  SIMPLE   → Beginner-friendly: boxes, thinking bubble, brain growth
  ADVANCED → Technical: full topology, mutation log, complexity chart

Layout:
  LEFT PANEL  (160px) → Controls, speed/progress/difficulty indicators
  RIGHT PANEL (500px) → Neural network visualization + evolution tracking
"""

import pygame
import math
import json
import os
from datetime import datetime

pygame.font.init()

# ═══════════════════════════════════════════════════════════════════════════════
#  EXPORTED LAYOUT CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
LEFT_PANEL_WIDTH  = 160
RIGHT_PANEL_WIDTH = 500
PANEL_HEIGHT      = 800

# ═══════════════════════════════════════════════════════════════════════════════
#  COLOR PALETTE (LIGHT THEME)
# ═══════════════════════════════════════════════════════════════════════════════
DARK_BG        = (240, 242, 245)
CARD_BG        = (255, 255, 255)
CARD_BG_LIGHT  = (248, 249, 252)
BORDER         = (210, 214, 225)
GRID_COLOR     = (230, 234, 242)

TEXT_WHITE     = (20, 25, 45)       # Used for titles on light bg
TEXT_PRIMARY   = (40, 45, 65)
TEXT_SECONDARY = (80, 88, 110)
TEXT_MUTED     = (140, 145, 165)

ACCENT_BLUE    = (0, 110, 230)
ACCENT_CYAN    = (0, 160, 200)
ACCENT_GREEN   = (30, 170, 70)
ACCENT_RED     = (220, 40, 60)
ACCENT_GOLD    = (210, 150, 0)
ACCENT_PURPLE  = (110, 60, 220)
ACCENT_PINK    = (210, 60, 130)
ACCENT_ORANGE  = (230, 100, 0)

NODE_INPUT     = (40, 160, 120)
NODE_HIDDEN    = (110, 60, 220)
NODE_OUTPUT    = (230, 140, 20)
WEIGHT_POS     = (30, 170, 70)
WEIGHT_NEG     = (220, 40, 60)
WEIGHT_OFF     = (190, 195, 210)

PADDING = 10

# ═══════════════════════════════════════════════════════════════════════════════
#  FONTS
# ═══════════════════════════════════════════════════════════════════════════════
def _font(size, bold=False):
    for name in ["segoeui", "arial", "helvetica"]:
        try:
            f = pygame.font.SysFont(name, size, bold=bold)
            if f:
                return f
        except Exception:
            continue
    return pygame.font.SysFont(None, size, bold=bold)

FONT_TITLE  = _font(16, True)
FONT_HEADER = _font(12, True)
FONT_BODY   = _font(11)
FONT_VALUE  = _font(14, True)
FONT_SMALL  = _font(10)
FONT_TINY   = _font(9)
FONT_BIG    = _font(20, True)


# ═══════════════════════════════════════════════════════════════════════════════
#  GENOME SNAPSHOT & COMPARISON — detects evolutionary changes
# ═══════════════════════════════════════════════════════════════════════════════
def snapshot_genome(genome):
    """Create a lightweight snapshot of genome topology for comparison."""
    if genome is None:
        return None
    return {
        "nodes": set(genome.nodes.keys()),
        "connections": {
            k: (v.weight, v.enabled) for k, v in genome.connections.items()
        },
    }


def compare_snapshots(prev, curr):
    """Compare two genome snapshots. Returns (advanced_log, beginner_log)."""
    if prev is None or curr is None:
        return [], []

    pn, cn = prev["nodes"], curr["nodes"]
    pc = {k for k, (w, e) in prev["connections"].items() if e}
    cc = {k for k, (w, e) in curr["connections"].items() if e}

    new_nodes = cn - pn
    lost_nodes = pn - cn
    new_conns = cc - pc
    lost_conns = pc - cc

    wc = 0
    for k in pc & cc:
        pw = prev["connections"].get(k, (0, True))[0]
        cw = curr["connections"].get(k, (0, True))[0]
        if abs(pw - cw) > 0.15:
            wc += 1

    # Advanced log (technical)
    adv = []
    for n in sorted(new_nodes):
        adv.append(f"+Node H{n}")
    for n in sorted(lost_nodes):
        adv.append(f"-Node H{n}")
    for c in sorted(new_conns)[:4]:
        w = curr["connections"].get(c, (0, True))[0]
        adv.append(f"+Conn {c[0]}->{c[1]} ({w:.1f})")
    for c in sorted(lost_conns)[:3]:
        adv.append(f"-Conn {c[0]}->{c[1]}")
    if wc:
        adv.append(f"~{wc} weight changes")

    # Beginner log (plain English)
    beg = []
    if new_nodes:
        beg.append(f"Grew {len(new_nodes)} new brain cell{'s' if len(new_nodes) > 1 else ''}!")
    if new_conns:
        beg.append(f"Made {len(new_conns)} new connection{'s' if len(new_conns) > 1 else ''}!")
    if lost_nodes or lost_conns:
        t = len(lost_nodes) + len(lost_conns)
        beg.append(f"Pruned {t} unused part{'s' if t > 1 else ''}.")
    if wc:
        beg.append(f"Fine-tuned {wc} connection strength{'s' if wc > 1 else ''}.")
    if not beg:
        beg.append("Minor brain adjustments.")

    return adv, beg


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA CLASS
# ═══════════════════════════════════════════════════════════════════════════════
class TrainingMetrics:
    """Centralized storage for all training data."""

    def __init__(self):
        self.generation = 0
        self.total_generations = 100
        self.score = 0
        self.best_score_session = 0
        self.alive_count = 0
        self.total_population = 0
        self.speed_multiplier = 1
        self.paused = False

        self.viz_mode = "beginner"

        # Fitness
        self.fitness_history_best = []
        self.fitness_history_avg = []
        self.current_best_fitness = 0.0
        self.current_avg_fitness = 0.0
        self.live_best_fitness = 0.0

        # Network info
        self.best_genome = None
        self.best_net = None
        self.best_bird_inputs = (0, 0, 0)
        self.best_bird_output = 0.0
        self.node_count = 0
        self.connection_count = 0
        self.enabled_connections = 0
        self.species_count = 0

        # Deaths
        self.deaths_pipe = 0
        self.deaths_floor = 0
        self.deaths_ceiling = 0

        # Difficulty
        self.pipe_gap = 200
        self.pipe_speed = 5.0
        self.pipes_moving = False
        self.pipe_move_range = 0

        # Survival
        self.gen_frames = 0
        self.best_gen_frames = 0

        # ── EVOLUTION TRACKING ───────────────────────────────────────────
        self.topology_history = []        # [(gen, nodes, conns, enabled)]
        self.mutation_log_advanced = []   # technical change strings
        self.mutation_log_beginner = []   # plain English change strings
        self.prev_genome_snapshot = None  # for comparison
        self.new_nodes = set()            # nodes added in latest evolution
        self.new_connections = set()      # connections added in latest evolution
        self.genome_snapshots = []        # [(gen, snapshot_dict)] full history

        # ── HISTORY / REPLAY ─────────────────────────────────────────
        self.history_index = 0
        self.replay_playing = False
        self.replay_timer = 0
        self.training_ended = False

        # ── DIFFICULTY PRESET (user adjustable with [ / ] keys) ──────────
        self.difficulty_preset = 0        # 0=Easy, 1=Medium, 2=Hard
        self.gap_shrink_enabled = True    # G key toggles gap shrinking

    def update_score(self, score):
        self.score = score
        if score > self.best_score_session:
            self.best_score_session = score

    def record_generation_end(self, best_fitness, avg_fitness):
        self.fitness_history_best.append(best_fitness)
        self.fitness_history_avg.append(avg_fitness)

    def update_best_genome_info(self, genome, net, inputs, output):
        self.best_genome = genome
        self.best_net = net
        self.best_bird_inputs = inputs
        self.best_bird_output = output
        if genome:
            self.node_count = len(genome.nodes) + 3 + 1
            self.connection_count = len(genome.connections)
            self.enabled_connections = sum(
                1 for c in genome.connections.values() if c.enabled
            )
            f = genome.fitness if genome.fitness else 0
            self.current_best_fitness = f
            self.live_best_fitness = max(self.live_best_fitness, f)

    def reset_gen_deaths(self):
        self.deaths_pipe = 0
        self.deaths_floor = 0
        self.deaths_ceiling = 0
        self.gen_frames = 0
        self.live_best_fitness = 0.0

    def record_topology(self, gen, genome):
        """Record topology at generation end and detect mutations."""
        if genome is None:
            return
        curr_snap = snapshot_genome(genome)
        nodes = len(genome.nodes) + 4
        conns = len(genome.connections)
        enabled = sum(1 for c in genome.connections.values() if c.enabled)
        self.topology_history.append((gen, nodes, conns, enabled))

        # Track what's NEW for dynamic highlighting
        if self.prev_genome_snapshot:
            prev_n = self.prev_genome_snapshot["nodes"]
            curr_n = curr_snap["nodes"]
            prev_c = set(self.prev_genome_snapshot["connections"].keys())
            curr_c = set(curr_snap["connections"].keys())
            self.new_nodes = curr_n - prev_n
            self.new_connections = curr_c - prev_c
        else:
            self.new_nodes = set()
            self.new_connections = set()

        adv, beg = compare_snapshots(self.prev_genome_snapshot, curr_snap)
        if adv:
            prefix = f"Gen {gen}: "
            self.mutation_log_advanced.extend([prefix + a for a in adv[:5]])
        if beg:
            self.mutation_log_beginner = beg  # latest changes only

        self.prev_genome_snapshot = curr_snap
        self.mutation_log_advanced = self.mutation_log_advanced[-25:]

        # Store full snapshot for history replay
        self.genome_snapshots.append((gen, curr_snap))


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def lerp_color(c1, c2, t):
    t = max(0.0, min(1.0, t))
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def draw_rounded_rect(surface, color, rect, radius, border=0, border_color=None):
    x, y, w, h = rect
    radius = min(radius, w // 2, h // 2)
    if radius < 1:
        pygame.draw.rect(surface, color, rect)
        if border > 0 and border_color:
            pygame.draw.rect(surface, border_color, rect, border)
        return
    pygame.draw.rect(surface, color, (x + radius, y, w - 2 * radius, h))
    pygame.draw.rect(surface, color, (x, y + radius, w, h - 2 * radius))
    for cx, cy in [(x+radius, y+radius), (x+w-radius, y+radius),
                   (x+radius, y+h-radius), (x+w-radius, y+h-radius)]:
        pygame.draw.circle(surface, color, (cx, cy), radius)
    if border > 0 and border_color:
        pygame.draw.rect(surface, border_color, (x, y, w, h), border, border_radius=radius)


def draw_arrow(surface, color, start, end, thickness=2):
    sx, sy = int(start[0]), int(start[1])
    ex, ey = int(end[0]), int(end[1])
    pygame.draw.line(surface, color, (sx, sy), (ex, ey), thickness)
    dx, dy = ex - sx, ey - sy
    length = math.sqrt(dx * dx + dy * dy)
    if length < 1:
        return
    dx /= length
    dy /= length
    s = 7
    tip = (ex, ey)
    left = (ex - s * dx + s * 0.5 * dy, ey - s * dy - s * 0.5 * dx)
    right = (ex - s * dx - s * 0.5 * dy, ey - s * dy + s * 0.5 * dx)
    pygame.draw.polygon(surface, color, [tip, left, right])


def draw_key_badge(surface, x, y, key_text, action_text, active=False):
    # Key label (the letter/symbol)
    k_color = (255, 255, 255) if active else TEXT_PRIMARY
    key_surf = FONT_TINY.render(key_text, True, k_color)
    
    kw = max(key_surf.get_width() + 8, 20)
    # Background: Accent color if active, light gray border/fill if inactive
    bg = ACCENT_BLUE if active else (220, 224, 235)
    draw_rounded_rect(surface, bg, (x, y, kw, 17), 3)
    
    if not active:
        pygame.draw.rect(surface, BORDER, (x, y, kw, 17), 1, border_radius=3)
        
    surface.blit(key_surf, (x + (kw - key_surf.get_width()) // 2, y + 1))
    
    # Action text (the description)
    act_c = ACCENT_BLUE if active else TEXT_SECONDARY
    act = FONT_TINY.render(action_text, True, act_c)
    surface.blit(act, (x + kw + 5, y + 2))
    return 21


def draw_progress_bar(surface, x, y, w, h, progress, color, bg_color=None):
    if bg_color is None:
        bg_color = (32, 36, 52)
    draw_rounded_rect(surface, bg_color, (x, y, w, h), h // 2)
    fill_w = max(h, int(w * max(0, min(progress, 1.0)))) if progress > 0 else 0
    if fill_w > 0:
        draw_rounded_rect(surface, color, (x, y, fill_w, h), h // 2)


def get_network_activations(net, inputs):
    if net is None or inputs is None:
        return {}
    values = {}
    try:
        for i, v in zip(net.input_nodes, inputs):
            values[i] = v
        for node, act_fn, agg_fn, bias, response, links in net.node_evals:
            node_inputs = [values[i] * w for i, w in links if i in values]
            s = agg_fn(node_inputs)
            values[node] = act_fn(bias + response * s)
    except Exception:
        pass
    return values


def get_ai_thoughts(inputs, output):
    bird_y, dist_top, dist_bot = inputs
    if bird_y < 200:
        h_msg = "I'm flying very high up!"
    elif bird_y < 400:
        h_msg = "I'm at a comfortable height."
    elif bird_y < 600:
        h_msg = "I'm getting a bit low..."
    else:
        h_msg = "I'm dangerously low!"

    if dist_top < 60 and dist_bot < 60:
        p_msg = "I'm right in the gap — careful!"
    elif dist_top < 100:
        p_msg = "The top pipe is very close!"
    elif dist_bot < 100:
        p_msg = "The bottom pipe is very close!"
    else:
        p_msg = "I have some room to maneuver."

    if output > 0.5:
        conf = min(int(output * 100), 99)
        d_msg = f"JUMP! ({conf}% confident)"
    else:
        conf = min(int((1 - output) * 100), 99)
        d_msg = f"Stay steady ({conf}% confident)"

    return h_msg, p_msg, d_msg


# ═══════════════════════════════════════════════════════════════════════════════
#                         LEFT PANEL — CONTROLS
# ═══════════════════════════════════════════════════════════════════════════════
class ControlsPanel:
    def __init__(self, x=0):
        self.x = x
        self.width = LEFT_PANEL_WIDTH
        self.height = PANEL_HEIGHT

    def render(self, surface, metrics):
        pygame.draw.rect(surface, DARK_BG, (self.x, 0, self.width, self.height))
        pygame.draw.line(surface, BORDER,
                         (self.x + self.width - 1, 0),
                         (self.x + self.width - 1, self.height), 1)

        x = self.x + 8
        w = self.width - 16
        y = 10

        title = FONT_TITLE.render("CONTROLS", True, TEXT_WHITE)
        surface.blit(title, (x, y)); y += 24

        # SPEED
        surface.blit(FONT_HEADER.render("SPEED", True, ACCENT_CYAN), (x, y)); y += 18
        spd = metrics.speed_multiplier
        y += draw_key_badge(surface, x, y, "+", "Speed Up", spd > 1 and spd != 0)
        y += draw_key_badge(surface, x, y, "-", "Speed Down")
        y += draw_key_badge(surface, x, y, "0", "Max Speed", spd == 0)
        y += draw_key_badge(surface, x, y, "1", "Normal (1x)", spd == 1)
        y += 8

        # PLAYBACK
        surface.blit(FONT_HEADER.render("PLAYBACK", True, ACCENT_CYAN), (x, y)); y += 18
        y += draw_key_badge(surface, x, y, "P", "Pause / Resume", metrics.paused)
        y += draw_key_badge(surface, x, y, "SPC", "Step 1 Frame")
        y += 8

        # DISPLAY
        surface.blit(FONT_HEADER.render("DISPLAY", True, ACCENT_CYAN), (x, y)); y += 18
        y += draw_key_badge(surface, x, y, "D", "AI Vision Lines")
        y += draw_key_badge(surface, x, y, "V", "Toggle View")
        y += 8

        # DIFFICULTY
        surface.blit(FONT_HEADER.render("DIFFICULTY", True, ACCENT_CYAN), (x, y)); y += 18
        dp = metrics.difficulty_preset
        y += draw_key_badge(surface, x, y, "[", "Easier", dp == 0)
        y += draw_key_badge(surface, x, y, "]", "Harder", dp == 2)
        diff_names = ["EASY", "MEDIUM", "HARD"]
        diff_colors = [ACCENT_GREEN, ACCENT_ORANGE, ACCENT_RED]
        surface.blit(FONT_VALUE.render(diff_names[dp], True, diff_colors[dp]),
                     (x + 60, y - 36))
        y += 4
        gs = metrics.gap_shrink_enabled
        y += draw_key_badge(surface, x, y, "G", "Gap Shrink", gs)
        gs_txt = "ON" if gs else "OFF"
        gs_c = ACCENT_GREEN if gs else ACCENT_RED
        surface.blit(FONT_TINY.render(gs_txt, True, gs_c), (x + 100, y - 14))
        surface.blit(FONT_TINY.render(f"Gap: {metrics.pipe_gap}px", True, TEXT_MUTED),
                     (x, y))
        y += 10

        # TRAINING
        surface.blit(FONT_HEADER.render("TRAINING", True, ACCENT_CYAN), (x, y)); y += 18
        y += draw_key_badge(surface, x, y, "E", "End & History",
                            metrics.training_ended)
        y += draw_key_badge(surface, x, y, "R", "Reset Training")
        y += 6

        # HISTORY
        surface.blit(FONT_HEADER.render("HISTORY", True, ACCENT_CYAN), (x, y)); y += 18
        y += draw_key_badge(surface, x, y, "<", "Prev Gen")
        y += draw_key_badge(surface, x, y, ">", "Next Gen")

        pygame.draw.line(surface, BORDER, (x, y), (x + w, y), 1); y += 10

        # Speed indicator
        surface.blit(FONT_SMALL.render("SPEED", True, TEXT_MUTED), (x, y)); y += 13
        if spd == 0:
            prog, txt = 1.0, "MAX"
        else:
            prog, txt = min(spd / 10.0, 1.0), f"{spd}x"
        draw_progress_bar(surface, x, y, w, 8, prog, ACCENT_ORANGE)
        surface.blit(FONT_TINY.render(txt, True, ACCENT_ORANGE),
                     (x + w - FONT_TINY.size(txt)[0], y + 10)); y += 24

        # Generation
        surface.blit(FONT_SMALL.render("GENERATION", True, TEXT_MUTED), (x, y)); y += 13
        gp = metrics.generation / max(metrics.total_generations, 1)
        draw_progress_bar(surface, x, y, w, 8, gp, ACCENT_BLUE)
        gt = f"{metrics.generation}/{metrics.total_generations}"
        surface.blit(FONT_TINY.render(gt, True, ACCENT_BLUE),
                     (x + w - FONT_TINY.size(gt)[0], y + 10)); y += 24

        # Difficulty — reflects the PRESET directly
        surface.blit(FONT_SMALL.render("DIFFICULTY", True, TEXT_MUTED), (x, y)); y += 13
        dp = metrics.difficulty_preset
        diff_progress = dp / 2.0  # 0=Easy→0, 1=Medium→0.5, 2=Hard→1
        diff_colors_bar = [ACCENT_GREEN, ACCENT_ORANGE, ACCENT_RED]
        dc = diff_colors_bar[dp]
        draw_progress_bar(surface, x, y, w, 8, diff_progress, dc)
        dl = ["Easy", "Medium", "Hard"][dp]
        surface.blit(FONT_TINY.render(dl, True, dc),
                     (x + w - FONT_TINY.size(dl)[0], y + 10)); y += 24

        # Survival
        surface.blit(FONT_SMALL.render("BEST SURVIVAL", True, TEXT_MUTED), (x, y)); y += 13
        secs = metrics.best_gen_frames / 30.0
        surface.blit(FONT_VALUE.render(f"{secs:.1f}s", True, ACCENT_GOLD), (x, y)); y += 20

        # Moving pipes indicator
        if metrics.pipes_moving:
            surface.blit(FONT_SMALL.render("MOVING PIPES", True, ACCENT_RED), (x, y)); y += 13
            surface.blit(FONT_VALUE.render("ACTIVE", True, ACCENT_RED), (x, y)); y += 18
        y += 6

        # View mode
        surface.blit(FONT_SMALL.render("VIEW MODE", True, TEXT_MUTED), (x, y)); y += 13
        vm = metrics.viz_mode
        if vm == "beginner":
            mode, mc = "SIMPLE", ACCENT_GREEN
        elif vm == "advanced":
            mode, mc = "ADVANCED", ACCENT_PURPLE
        elif vm == "network":
            mode, mc = "NETWORK", ACCENT_CYAN
        else:
            mode, mc = "HISTORY", ACCENT_GOLD
        surface.blit(FONT_VALUE.render(mode, True, mc), (x, y))


# ═══════════════════════════════════════════════════════════════════════════════
#                    RIGHT PANEL — SHARED COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════════
def _draw_mode_title(surface, x, y, w, title_text, badge_text, badge_color):
    draw_rounded_rect(surface, CARD_BG, (x, y, w, 32), 6)
    surface.blit(FONT_TITLE.render(title_text, True, TEXT_WHITE), (x + 8, y + 6))
    badge = FONT_TINY.render(badge_text, True, badge_color)
    bw = badge.get_width() + 14
    bx = x + w - bw - 6
    draw_rounded_rect(surface, (badge_color[0]//8, badge_color[1]//8, badge_color[2]//8),
                      (bx, y + 6, bw, 18), 9)
    pygame.draw.rect(surface, badge_color, (bx, y + 6, bw, 18), 1, border_radius=9)
    surface.blit(badge, (bx + 7, y + 8))


def _draw_chart(surface, x, y, w, h, metrics, title, simple=False):
    """Fitness chart — FIXED to show data from generation 1."""
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render(title, True, TEXT_SECONDARY), (x + 8, y + 6))

    CX, CY, CW, CH = x + 36, y + 24, w - 48, h - 42

    pygame.draw.rect(surface, (248, 249, 252), (CX, CY, CW, CH))
    for i in range(5):
        gy = CY + CH * i // 4
        pygame.draw.line(surface, GRID_COLOR, (CX, gy), (CX + CW, gy), 1)

    best = metrics.fitness_history_best
    avg = metrics.fitness_history_avg

    # ── FIXED: Show useful data even with 0-1 data points ────────────
    if len(best) == 0:
        if metrics.live_best_fitness > 0:
            # Show live fitness value during first generation
            msg = FONT_BODY.render(
                f"Gen 1 running... Best fitness: {metrics.live_best_fitness:.0f}",
                True, ACCENT_GREEN,
            )
            surface.blit(msg, (CX + CW // 2 - msg.get_width() // 2, CY + CH // 2 - 18))
            # Draw a pulsing dot to show activity
            pulse = (pygame.time.get_ticks() % 1000) / 1000
            r = int(4 + 3 * abs(math.sin(pulse * math.pi)))
            pygame.draw.circle(surface, ACCENT_GREEN,
                               (CX + CW // 2, CY + CH // 2 + 8), r)
        else:
            msg = FONT_SMALL.render("Starting first generation...", True, TEXT_MUTED)
            surface.blit(msg, (CX + CW // 2 - msg.get_width() // 2, CY + CH // 2 - 6))
        return

    if len(best) == 1:
        # Single data point — draw as a labeled dot
        max_val = max(best[0], 1)
        val_y = CY + CH - (best[0] / max_val) * CH * 0.8
        px, py = CX + CW // 2, int(val_y)
        # Glow
        glow = pygame.Surface((32, 32), pygame.SRCALPHA)
        pygame.draw.circle(glow, (45, 215, 95, 60), (16, 16), 16)
        surface.blit(glow, (px - 16, py - 16))
        pygame.draw.circle(surface, ACCENT_GREEN, (px, py), 5)
        lbl = FONT_SMALL.render(f"Gen 1: {best[0]:.0f}", True, ACCENT_GREEN)
        surface.blit(lbl, (px - lbl.get_width() // 2, py - 18))
        # Y axis
        for i in range(5):
            val = max_val * (4 - i) / 4
            lt = FONT_TINY.render(f"{val:.0f}", True, TEXT_MUTED)
            surface.blit(lt, (CX - lt.get_width() - 2, CY + CH * i // 4 - 5))
        return

    # Normal chart: 2+ data points
    max_val = max(max(best), max(avg) if avg else 0)
    if max_val <= 0:
        max_val = 1

    for i in range(5):
        val = max_val * (4 - i) / 4
        lt = FONT_TINY.render(f"{val:.0f}", True, TEXT_MUTED)
        surface.blit(lt, (CX - lt.get_width() - 2, CY + CH * i // 4 - 5))

    def pts(data):
        return [(CX + (i / max(len(data) - 1, 1)) * CW,
                 max(CY, min(CY + CH, CY + CH - (v / max_val) * CH)))
                for i, v in enumerate(data)]

    if not simple and len(avg) >= 2:
        pygame.draw.lines(surface, ACCENT_BLUE, False, pts(avg), 2)

    if len(best) >= 2:
        points = pts(best)
        pygame.draw.lines(surface, ACCENT_GREEN, False, points, 2)
        last = points[-1]
        pygame.draw.circle(surface, ACCENT_GREEN, (int(last[0]), int(last[1])), 4)

    # Legend
    ly = y + h - 14
    pygame.draw.line(surface, ACCENT_GREEN, (CX, ly), (CX + 12, ly), 2)
    lbl = "Best AI" if simple else "Best"
    surface.blit(FONT_TINY.render(lbl, True, ACCENT_GREEN), (CX + 16, ly - 5))
    if not simple:
        pygame.draw.line(surface, ACCENT_BLUE, (CX + 55, ly), (CX + 67, ly), 2)
        surface.blit(FONT_TINY.render("Average", True, ACCENT_BLUE), (CX + 71, ly - 5))

    if simple and len(best) >= 3:
        r = best[-3:]
        if r[-1] > r[0] * 1.05:
            tt, tc = "Improving!", ACCENT_GREEN
        elif r[-1] < r[0] * 0.95:
            tt, tc = "Struggling...", ACCENT_RED
        else:
            tt, tc = "Stable", ACCENT_GOLD
        surface.blit(FONT_SMALL.render(tt, True, tc),
                     (CX + CW - FONT_SMALL.size(tt)[0], y + 6))


# ═══════════════════════════════════════════════════════════════════════════════
#              RIGHT PANEL — BEGINNER MODE COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════════
def _draw_beginner_network(surface, x, y, w, h, metrics, fc):
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render(
        "WHAT THE BIRD SEES  >>>  WHAT IT DOES", True, TEXT_SECONDARY),
        (x + 8, y + 6))

    if metrics.best_genome is None:
        surface.blit(FONT_BODY.render(
            "Training starting... please wait!", True, TEXT_MUTED),
            (x + w // 2 - 100, y + h // 2 - 6))
        return

    inputs = metrics.best_bird_inputs
    output = metrics.best_bird_output

    moving_tag = " (MOVING!)" if metrics.pipes_moving else ""

    input_data = [
        ("My Height", f"{inputs[0]:.0f}px", NODE_INPUT),
        ("Top Pipe Dist", f"{inputs[1]:.0f}px" + moving_tag, (100, 180, 255)),
        ("Bot Pipe Dist", f"{inputs[2]:.0f}px" + moving_tag, (100, 180, 255)),
    ]

    BOX_X, BOX_W, BOX_H, GAP = x + 10, 130, 38, 7
    total_h = len(input_data) * BOX_H + (len(input_data) - 1) * GAP
    start_y = y + 24 + (h - 30 - total_h) // 2

    DEC_W, DEC_H = 108, total_h
    DEC_X, DEC_Y = x + w - DEC_W - 10, start_y

    is_j = output > 0.5
    dec_bg = lerp_color(CARD_BG, ACCENT_GREEN if is_j else ACCENT_ORANGE,
                        0.25 + abs(output - 0.5) * 0.5)
    draw_rounded_rect(surface, dec_bg, (DEC_X, DEC_Y, DEC_W, DEC_H), 8, 2,
                      ACCENT_GREEN if is_j else ACCENT_ORANGE)

    dt = FONT_BIG.render("JUMP!" if is_j else "WAIT", True, TEXT_WHITE)
    surface.blit(dt, (DEC_X + (DEC_W - dt.get_width()) // 2, DEC_Y + DEC_H // 2 - 22))

    conf = min(int(output * 100), 99) if is_j else min(int((1 - output) * 100), 99)
    ct = FONT_SMALL.render(f"{conf}% sure", True, TEXT_WHITE)
    surface.blit(ct, (DEC_X + (DEC_W - ct.get_width()) // 2, DEC_Y + DEC_H // 2 + 6))

    draw_progress_bar(surface, DEC_X + 10, DEC_Y + DEC_H // 2 + 24,
                      DEC_W - 20, 6, min(abs(output), 1.0),
                      ACCENT_GREEN if is_j else ACCENT_ORANGE)

    genome = metrics.best_genome
    connections = {}
    if genome:
        for cg in genome.connections.values():
            if cg.enabled:
                connections[cg.key] = cg.weight

    input_keys = list(metrics.best_net.input_nodes) if metrics.best_net else [-1, -2, -3]

    for i, (label, value, color) in enumerate(input_data):
        by = start_y + i * (BOX_H + GAP)
        draw_rounded_rect(surface, (color[0]//5, color[1]//5, color[2]//5),
                          (BOX_X, by, BOX_W, BOX_H), 6, 1, color)
        surface.blit(FONT_TINY.render(label, True, color), (BOX_X + 7, by + 3))
        surface.blit(FONT_VALUE.render(value[:18], True, TEXT_WHITE), (BOX_X + 7, by + 17))

        arrow_s = (BOX_X + BOX_W + 4, by + BOX_H // 2)
        arrow_e = (DEC_X - 4, DEC_Y + DEC_H // 2)

        wt = connections.get((input_keys[i], 0), 0) if i < len(input_keys) else 0
        if wt > 0:
            ac = lerp_color(GRID_COLOR, WEIGHT_POS, min(abs(wt) / 3, 1))
        else:
            ac = lerp_color(GRID_COLOR, WEIGHT_NEG, min(abs(wt) / 3, 1))
        draw_arrow(surface, ac, arrow_s, arrow_e, max(1, min(4, int(abs(wt) * 1.2))))

        pt = ((fc + i * 12) % 40) / 40.0
        px = arrow_s[0] + (arrow_e[0] - arrow_s[0]) * pt
        py = arrow_s[1] + (arrow_e[1] - arrow_s[1]) * pt
        pygame.draw.circle(surface, TEXT_WHITE, (int(px), int(py)), 3)

    surface.blit(FONT_TINY.render(
        "Green=helps jump  Red=prevents  Thick=strong",
        True, TEXT_MUTED), (x + 8, y + h - 13))


def _draw_ai_thinking(surface, x, y, w, h, metrics):
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("THE AI IS THINKING...", True, ACCENT_GOLD),
                 (x + 8, y + 5))

    if metrics.best_genome is None:
        surface.blit(FONT_BODY.render(
            '"Learning to fly... please wait!"', True, TEXT_MUTED), (x + 16, y + 24))
        return

    h_msg, p_msg, d_msg = get_ai_thoughts(
        metrics.best_bird_inputs, metrics.best_bird_output)

    ty = y + 22
    for msg in [h_msg, p_msg]:
        surface.blit(FONT_BODY.render(f'  "{msg}"', True, TEXT_PRIMARY), (x + 8, ty))
        ty += 14

    color = ACCENT_GREEN if metrics.best_bird_output > 0.5 else ACCENT_ORANGE
    surface.blit(FONT_BODY.render(f'  "{d_msg}"', True, color), (x + 8, ty))


def _draw_brain_evolution(surface, x, y, w, h, metrics):
    """Beginner: shows how the brain is growing + recent mutations."""
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("HOW THE BRAIN IS GROWING", True, TEXT_SECONDARY),
                 (x + 8, y + 5))

    by = y + 22
    # Complexity bar
    surface.blit(FONT_TINY.render("Simple", True, TEXT_MUTED), (x + 8, by))
    ct_r = FONT_TINY.render("Complex", True, TEXT_MUTED)
    surface.blit(ct_r, (x + w - 8 - ct_r.get_width(), by))
    by += 11

    max_complexity = 20
    current = metrics.node_count + metrics.enabled_connections
    progress = min(current / max_complexity, 1.0)
    bar_c = lerp_color(ACCENT_GREEN, ACCENT_PURPLE, progress)
    draw_progress_bar(surface, x + 8, by, w - 16, 8, progress, bar_c)
    by += 13

    stats = f"{metrics.node_count} brain cells  |  {metrics.enabled_connections} connections"
    surface.blit(FONT_SMALL.render(stats, True, TEXT_PRIMARY), (x + 8, by))
    by += 16

    # Recent changes
    changes = metrics.mutation_log_beginner
    if changes:
        surface.blit(FONT_TINY.render("WHAT CHANGED:", True, ACCENT_GOLD), (x + 8, by))
        by += 13
        for ch in changes[:3]:
            surface.blit(FONT_BODY.render(f'  "{ch}"', True, TEXT_PRIMARY), (x + 8, by))
            by += 13
    else:
        surface.blit(FONT_BODY.render("  Waiting for first evolution...",
                                       True, TEXT_MUTED), (x + 8, by))


def _draw_beginner_stats(surface, x, y, w, h, metrics):
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("QUICK STATS", True, TEXT_SECONDARY), (x + 8, y + 5))

    stats = [
        ("Score",        str(metrics.score),                                     ACCENT_GOLD),
        ("Best Score",   str(metrics.best_score_session),                        ACCENT_GREEN),
        ("Birds Alive",  f"{metrics.alive_count}/{metrics.total_population}",   ACCENT_CYAN),
        ("Training Rnd", str(metrics.generation),                                ACCENT_BLUE),
    ]

    col_w = (w - 24) // 2
    sy = y + 22
    for i, (label, value, color) in enumerate(stats):
        col, row = i % 2, i // 2
        sx = x + 8 + col * (col_w + 8)
        ry = sy + row * 36
        draw_rounded_rect(surface, CARD_BG_LIGHT, (sx, ry, col_w, 32), 5)
        surface.blit(FONT_TINY.render(label.upper(), True, TEXT_MUTED), (sx + 6, ry + 2))
        surface.blit(FONT_VALUE.render(value, True, color), (sx + 6, ry + 15))


# ═══════════════════════════════════════════════════════════════════════════════
#              RIGHT PANEL — ADVANCED MODE COMPONENTS
# ═══════════════════════════════════════════════════════════════════════════════
def _draw_advanced_network(surface, x, y, w, h, metrics, fc):
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("NETWORK TOPOLOGY", True, TEXT_SECONDARY),
                 (x + 8, y + 6))

    pulse = abs(math.sin(fc * 0.06)) * 0.5 + 0.5
    dc = lerp_color((210, 214, 225), ACCENT_GREEN, pulse)
    pygame.draw.circle(surface, dc, (x + w - 14, y + 13), 4)
    surface.blit(FONT_TINY.render("LIVE", True,
                 ACCENT_GREEN if pulse > 0.5 else TEXT_MUTED),
                 (x + w - 42, y + 8))

    NX, NY, NW, NH = x + 30, y + 26, w - 60, h - 46

    genome, net = metrics.best_genome, metrics.best_net
    if genome is None or net is None:
        surface.blit(FONT_BODY.render("Waiting for first generation...",
                     True, TEXT_MUTED), (x + w // 2 - 90, y + h // 2 - 6))
        return

    activations = get_network_activations(net, metrics.best_bird_inputs)
    input_keys = list(net.input_nodes)
    output_keys = list(net.output_nodes)
    hidden_keys = sorted(k for k in genome.nodes
                         if k not in input_keys and k not in output_keys)

    node_pos = {}
    radius = 14
    IX, OX = NX + 40, NX + NW - 40
    labels_in = ["Bird Y", "Dist Top", "Dist Bot"]
    labels_out = ["Jump"]

    for i, k in enumerate(input_keys):
        sp = NH / (len(input_keys) + 1)
        node_pos[k] = (IX, NY + sp * (i + 1))

    for i, k in enumerate(output_keys):
        sp = NH / (len(output_keys) + 1)
        node_pos[k] = (OX, NY + sp * (i + 1))

    if hidden_keys:
        cols = max(1, (len(hidden_keys) + 3) // 4)
        cs = (OX - IX - 70) / (cols + 1)
        for i, k in enumerate(hidden_keys):
            c, r = i // 4, i % 4
            ric = min(4, len(hidden_keys) - c * 4)
            sp = NH / (ric + 1)
            node_pos[k] = (IX + 50 + cs * (c + 1), NY + sp * (r + 1))

    # Connections — NEW connections get dynamic highlighting
    for cg in genome.connections.values():
        ik, ok = cg.key
        if ik not in node_pos or ok not in node_pos:
            continue
        s, e = node_pos[ik], node_pos[ok]
        is_new_conn = cg.key in metrics.new_connections
        if cg.enabled:
            wt = cg.weight
            col = (lerp_color((30, 50, 38), WEIGHT_POS, min(abs(wt)/3, 1)) if wt > 0
                   else lerp_color((50, 30, 38), WEIGHT_NEG, min(abs(wt)/3, 1)))
            th = max(1, min(4, int(abs(wt) * 1.3)))
            # NEW connection: pulse bright green and thicker
            if is_new_conn:
                pulse = abs(math.sin(fc * 0.08)) * 0.6 + 0.4
                col = lerp_color(col, ACCENT_GREEN, pulse * 0.8)
                th = max(th, 3)
            pygame.draw.line(surface, col, (int(s[0]), int(s[1])),
                             (int(e[0]), int(e[1])), th)
            mx = int((s[0]+e[0])/2)
            my = int((s[1]+e[1])/2)
            lbl_c = ACCENT_GREEN if is_new_conn else TEXT_MUTED
            surface.blit(FONT_TINY.render(f"{wt:.1f}", True, lbl_c),
                         (mx - 8, my - 6))
            # NEW badge on connection
            if is_new_conn:
                nt = FONT_TINY.render("NEW", True, ACCENT_GREEN)
                surface.blit(nt, (mx - 8, my - 18))
        else:
            pygame.draw.line(surface, WEIGHT_OFF, (int(s[0]), int(s[1])),
                             (int(e[0]), int(e[1])), 1)

    # Nodes — NEW nodes get pulsing glow + "NEW!" tag
    for k, (nx, ny) in node_pos.items():
        act = activations.get(k, 0)
        if k in input_keys:
            bc, lbl = NODE_INPUT, labels_in[input_keys.index(k)]
        elif k in output_keys:
            bc, lbl = NODE_OUTPUT, labels_out[output_keys.index(k)]
        else:
            bc, lbl = NODE_HIDDEN, f"H{k}"

        is_new_node = k in metrics.new_nodes
        ai = min(abs(act) / 2.0, 1.0) if act else 0

        # Dynamic glow for new nodes
        if is_new_node:
            glow_pulse = abs(math.sin(fc * 0.07)) * 0.6 + 0.4
            glow_r = radius + 6 + int(4 * glow_pulse)
            glow_surf = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
            alpha = int(80 * glow_pulse)
            pygame.draw.circle(glow_surf, (45, 215, 95, alpha),
                               (glow_r, glow_r), glow_r)
            surface.blit(glow_surf, (int(nx) - glow_r, int(ny) - glow_r))

        gc = lerp_color(CARD_BG, bc, ai * 0.25)
        pygame.draw.circle(surface, gc, (int(nx), int(ny)), radius + 4)
        fill = lerp_color(CARD_BG, bc, 0.25 + ai * 0.75)
        # New nodes: brighter fill
        if is_new_node:
            fill = lerp_color(fill, ACCENT_GREEN, 0.4)
        pygame.draw.circle(surface, fill, (int(nx), int(ny)), radius)
        border_c = ACCENT_GREEN if is_new_node else bc
        pygame.draw.circle(surface, border_c, (int(nx), int(ny)), radius, 2)

        vt = FONT_TINY.render(f"{act:.1f}", True, TEXT_WHITE)
        surface.blit(vt, (int(nx) - vt.get_width()//2, int(ny) - vt.get_height()//2))
        lt = FONT_TINY.render(lbl, True, TEXT_SECONDARY)
        surface.blit(lt, (int(nx) - lt.get_width()//2, int(ny) + radius + 2))

        # NEW! tag above the node
        if is_new_node:
            new_tag = FONT_SMALL.render("NEW!", True, ACCENT_GREEN)
            surface.blit(new_tag, (int(nx) - new_tag.get_width()//2,
                                   int(ny) - radius - 14))

    dec = metrics.best_bird_output
    ds = FONT_SMALL.render("JUMP!" if dec > 0.5 else "wait",
                           True, ACCENT_GREEN if dec > 0.5 else ACCENT_RED)
    if output_keys and output_keys[0] in node_pos:
        oy = node_pos[output_keys[0]][1]
        surface.blit(ds, (OX + radius + 6, int(oy) - 6))

    surface.blit(FONT_TINY.render(
        "Green=+wt  Red=-wt  Glow=NEW  Pulse=active",
        True, TEXT_MUTED), (x + 8, y + h - 12))


def _draw_network_evolution(surface, x, y, w, h, metrics):
    """Advanced: topology complexity chart + mutation log."""
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("NETWORK EVOLUTION", True, TEXT_SECONDARY),
                 (x + 8, y + 5))

    half_w = (w - 24) // 2
    lx, ly = x + 8, y + 20

    history = metrics.topology_history
    if history:
        # Left: mini bar chart of nodes and connections over time
        max_n = max(h[1] for h in history)
        max_c = max(max(h[2] for h in history), 1)
        ch_h = h - 34

        surface.blit(FONT_TINY.render("Nodes", True, NODE_HIDDEN), (lx, ly))
        surface.blit(FONT_TINY.render("Conns", True, ACCENT_BLUE), (lx + 38, ly))
        ly += 12

        charts = history[-25:]
        bar_w = max(2, min(5, (half_w - 4) // max(len(charts) * 2, 1)))
        for i, (gen, nodes, conns, en) in enumerate(charts):
            bx = lx + i * (bar_w * 2 + 2)
            if bx + bar_w * 2 > lx + half_w:
                break
            nh = max(1, int((nodes / max(max_n, 1)) * (ch_h - 24)))
            ch = max(1, int((conns / max(max_c, 1)) * (ch_h - 24)))
            base_y = ly + ch_h - 24
            pygame.draw.rect(surface, NODE_HIDDEN,
                             (bx, base_y - nh, bar_w, nh))
            pygame.draw.rect(surface, ACCENT_BLUE,
                             (bx + bar_w, base_y - ch, bar_w, ch))
    else:
        surface.blit(FONT_BODY.render("Evolving...", True, TEXT_MUTED),
                     (lx, ly + 20))

    # Right: mutation log
    rx, ry = x + 8 + half_w + 8, y + 20
    surface.blit(FONT_TINY.render("MUTATION LOG", True, ACCENT_GOLD), (rx, ry))
    ry += 13

    changes = metrics.mutation_log_advanced[-8:]
    if changes:
        for ch in changes:
            c = (ACCENT_GREEN if "+" in ch[:6] else
                 ACCENT_RED if "-" in ch[:6] else TEXT_PRIMARY)
            surface.blit(FONT_TINY.render(ch[:35], True, c), (rx, ry))
            ry += 11
    else:
        surface.blit(FONT_TINY.render("No mutations yet", True, TEXT_MUTED), (rx, ry))


def _draw_advanced_stats(surface, x, y, w, h, metrics):
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("TRAINING STATS", True, TEXT_SECONDARY),
                 (x + 8, y + 5))

    stats = [
        ("Score",       str(metrics.score),                                  ACCENT_GOLD),
        ("Best Score",  str(metrics.best_score_session),                     ACCENT_GREEN),
        ("Alive",       f"{metrics.alive_count}/{metrics.total_population}", ACCENT_CYAN),
        ("Speed",       "MAX" if metrics.speed_multiplier == 0 else
                        f"{metrics.speed_multiplier}x",                      ACCENT_ORANGE),
        ("Best Fit",    f"{metrics.current_best_fitness:.1f}",               ACCENT_PURPLE),
        ("Species",     str(metrics.species_count),                          ACCENT_PINK),
        ("Nodes",       str(metrics.node_count),                             TEXT_PRIMARY),
        ("Connections",  f"{metrics.enabled_connections}/{metrics.connection_count}",
                                                                              TEXT_PRIMARY),
    ]

    col_w = (w - 24) // 2
    sy = y + 22
    for i, (label, value, color) in enumerate(stats):
        col, row = i % 2, i // 2
        sx = x + 8 + col * (col_w + 8)
        ry = sy + row * 32
        draw_rounded_rect(surface, CARD_BG_LIGHT, (sx, ry, col_w, 28), 5)
        surface.blit(FONT_TINY.render(label.upper(), True, TEXT_MUTED), (sx + 5, ry + 1))
        surface.blit(FONT_VALUE.render(value, True, color), (sx + 5, ry + 13))

    # Deaths
    dy = sy + 4 * 32 + 4
    surface.blit(FONT_HEADER.render("DEATHS THIS GENERATION", True, TEXT_SECONDARY),
                 (x + 8, dy))
    dy += 15
    dx = x + 8
    for label, count, color in [("Pipe", metrics.deaths_pipe, ACCENT_RED),
                                ("Floor", metrics.deaths_floor, ACCENT_ORANGE),
                                ("Sky", metrics.deaths_ceiling, ACCENT_BLUE)]:
        txt = f"{label}: {count}"
        ds = FONT_SMALL.render(txt, True, color)
        surface.blit(ds, (dx, dy))
        dx += ds.get_width() + 14

    dy += 18
    surface.blit(FONT_SMALL.render(
        f"Pipe Gap: {metrics.pipe_gap}px  |  Speed: {metrics.pipe_speed:.1f}"
        + ("  |  MOVING!" if metrics.pipes_moving else ""),
        True, TEXT_MUTED if not metrics.pipes_moving else ACCENT_RED),
        (x + 8, dy))


# ═══════════════════════════════════════════════════════════════════════════════
#          RIGHT PANEL — LIVE NETWORK VIEW COMPONENTS  (3rd mode)
# ═══════════════════════════════════════════════════════════════════════════════
def _draw_full_network(surface, x, y, w, h, metrics, fc):
    """Full-panel live network architecture — the centerpiece of the Network view.

    Draws large nodes with pulsing activations, animated data-flow particles
    traveling along connections, and dynamic "NEW!" highlights when the topology
    changes between generations.
    """
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)

    # Header
    surface.blit(FONT_HEADER.render("LIVE TOPOLOGY", True, ACCENT_CYAN),
                 (x + 8, y + 6))

    pulse_live = abs(math.sin(fc * 0.06)) * 0.5 + 0.5
    dc = lerp_color((35, 40, 60), ACCENT_CYAN, pulse_live)
    pygame.draw.circle(surface, dc, (x + w - 14, y + 13), 4)
    surface.blit(FONT_TINY.render("LIVE", True,
                 ACCENT_CYAN if pulse_live > 0.5 else TEXT_MUTED),
                 (x + w - 42, y + 8))

    # Network area
    NX, NY, NW, NH = x + 12, y + 28, w - 24, h - 48

    genome, net = metrics.best_genome, metrics.best_net
    if genome is None or net is None:
        msg = FONT_BIG.render("Waiting for first generation...", True, TEXT_MUTED)
        surface.blit(msg, (x + w // 2 - msg.get_width() // 2, y + h // 2 - 14))
        return

    activations = get_network_activations(net, metrics.best_bird_inputs)
    input_keys = list(net.input_nodes)
    output_keys = list(net.output_nodes)
    hidden_keys = sorted(k for k in genome.nodes
                         if k not in input_keys and k not in output_keys)

    # ── Large node layout ────────────────────────────────────────────────
    node_pos = {}
    radius = 22
    labels_in = ["Bird Y", "Top Pipe", "Bot Pipe"]
    labels_out = ["Jump"]

    IX = NX + 70
    OX = NX + NW - 70

    for i, k in enumerate(input_keys):
        sp = NH / (len(input_keys) + 1)
        node_pos[k] = (IX, NY + sp * (i + 1))

    for i, k in enumerate(output_keys):
        sp = NH / (len(output_keys) + 1)
        node_pos[k] = (OX, NY + sp * (i + 1))

    if hidden_keys:
        cols = max(1, (len(hidden_keys) + 3) // 4)
        cs = (OX - IX - 100) / (cols + 1)
        for i, k in enumerate(hidden_keys):
            c, r = i // 4, i % 4
            ric = min(4, len(hidden_keys) - c * 4)
            sp = NH / (ric + 1)
            node_pos[k] = (IX + 60 + cs * (c + 1), NY + sp * (r + 1))

    # ── Layer labels ─────────────────────────────────────────────────────
    il = FONT_SMALL.render("INPUT", True, NODE_INPUT)
    surface.blit(il, (IX - il.get_width() // 2, NY - 2))
    ol = FONT_SMALL.render("OUTPUT", True, NODE_OUTPUT)
    surface.blit(ol, (OX - ol.get_width() // 2, NY - 2))
    if hidden_keys:
        hl = FONT_SMALL.render("HIDDEN", True, NODE_HIDDEN)
        mid_x = (IX + OX) // 2
        surface.blit(hl, (mid_x - hl.get_width() // 2, NY - 2))

    # ── Draw connections ─────────────────────────────────────────────────
    for cg in genome.connections.values():
        ik, ok = cg.key
        if ik not in node_pos or ok not in node_pos:
            continue
        s, e = node_pos[ik], node_pos[ok]
        is_new = cg.key in metrics.new_connections

        if cg.enabled:
            wt = cg.weight
            base_col = (lerp_color((30, 50, 38), WEIGHT_POS, min(abs(wt)/3, 1))
                        if wt > 0
                        else lerp_color((50, 30, 38), WEIGHT_NEG, min(abs(wt)/3, 1)))
            th = max(2, min(5, int(abs(wt) * 1.5)))

            # NEW connection: thick bright green pulse
            if is_new:
                p = abs(math.sin(fc * 0.08)) * 0.6 + 0.4
                base_col = lerp_color(base_col, ACCENT_GREEN, p * 0.85)
                th = max(th, 4)

            pygame.draw.line(surface, base_col,
                             (int(s[0]), int(s[1])),
                             (int(e[0]), int(e[1])), th)

            # Weight label
            mx, my = int((s[0]+e[0])/2), int((s[1]+e[1])/2)
            wl_c = ACCENT_GREEN if is_new else TEXT_MUTED
            wl = FONT_TINY.render(f"{wt:.2f}", True, wl_c)
            surface.blit(wl, (mx - wl.get_width()//2, my - 12))

            # NEW badge on connection
            if is_new:
                nb = FONT_SMALL.render("NEW", True, ACCENT_GREEN)
                surface.blit(nb, (mx - nb.get_width()//2, my + 2))

            # ── DATA FLOW PARTICLES ──────────────────────────────────
            # Animated dots traveling along each enabled connection
            speed = 0.015 + abs(wt) * 0.008
            for dot_offset in [0.0, 0.33, 0.66]:
                t = ((fc * speed) + dot_offset) % 1.0
                px = s[0] + (e[0] - s[0]) * t
                py = s[1] + (e[1] - s[1]) * t
                dot_alpha = int(180 * (1.0 - abs(t - 0.5) * 2))
                dot_surf = pygame.Surface((8, 8), pygame.SRCALPHA)
                dot_col = ACCENT_GREEN if wt > 0 else ACCENT_RED
                pygame.draw.circle(dot_surf, (*dot_col, dot_alpha), (4, 4), 3)
                surface.blit(dot_surf, (int(px) - 4, int(py) - 4))
        else:
            # Disabled connections: dim dashed appearance
            pygame.draw.line(surface, WEIGHT_OFF,
                             (int(s[0]), int(s[1])),
                             (int(e[0]), int(e[1])), 1)

    # ── Draw nodes ───────────────────────────────────────────────────────
    for k, (nx, ny) in node_pos.items():
        act = activations.get(k, 0)
        if k in input_keys:
            bc = NODE_INPUT
            lbl = labels_in[input_keys.index(k)]
        elif k in output_keys:
            bc = NODE_OUTPUT
            lbl = labels_out[output_keys.index(k)]
        else:
            bc = NODE_HIDDEN
            lbl = f"H{k}"

        is_new = k in metrics.new_nodes
        ai = min(abs(act) / 2.0, 1.0) if act else 0

        # ── NEW-node glow animation ──────────────────────────────────
        if is_new:
            gp = abs(math.sin(fc * 0.065)) * 0.6 + 0.4
            gr = radius + 10 + int(6 * gp)
            gs = pygame.Surface((gr * 2, gr * 2), pygame.SRCALPHA)
            alpha = int(90 * gp)
            pygame.draw.circle(gs, (45, 215, 95, alpha), (gr, gr), gr)
            surface.blit(gs, (int(nx) - gr, int(ny) - gr))

        # Outer glow (activation-based)
        gc = lerp_color(CARD_BG, bc, ai * 0.3)
        pygame.draw.circle(surface, gc, (int(nx), int(ny)), radius + 5)

        # Fill
        fill = lerp_color(CARD_BG, bc, 0.3 + ai * 0.7)
        if is_new:
            fill = lerp_color(fill, ACCENT_GREEN, 0.45)
        pygame.draw.circle(surface, fill, (int(nx), int(ny)), radius)

        # Border
        border_c = ACCENT_GREEN if is_new else bc
        pygame.draw.circle(surface, border_c, (int(nx), int(ny)), radius, 2)

        # Activation value (large)
        vt = FONT_VALUE.render(f"{act:.2f}", True, TEXT_WHITE)
        surface.blit(vt, (int(nx) - vt.get_width()//2,
                          int(ny) - vt.get_height()//2))

        # Label below
        lt = FONT_SMALL.render(lbl, True, TEXT_SECONDARY)
        surface.blit(lt, (int(nx) - lt.get_width()//2, int(ny) + radius + 4))

        # NEW! tag above
        if is_new:
            nt = FONT_VALUE.render("NEW!", True, ACCENT_GREEN)
            surface.blit(nt, (int(nx) - nt.get_width()//2,
                              int(ny) - radius - 18))

    # ── Decision indicator ───────────────────────────────────────────────
    dec = metrics.best_bird_output
    if output_keys and output_keys[0] in node_pos:
        ox, oy = node_pos[output_keys[0]]
        is_j = dec > 0.5
        col = ACCENT_GREEN if is_j else ACCENT_RED
        txt = "JUMP!" if is_j else "WAIT"
        dt = FONT_BIG.render(txt, True, col)
        surface.blit(dt, (int(ox) + radius + 10, int(oy) - 12))
        conf = int(dec * 100) if is_j else int((1 - dec) * 100)
        ct = FONT_SMALL.render(f"{min(conf, 99)}%", True, col)
        surface.blit(ct, (int(ox) + radius + 10, int(oy) + 12))

    # Legend
    ly = y + h - 15
    surface.blit(FONT_TINY.render(
        "Green=+wt  Red=-wt  Dots=data flow  Glow=NEW node/conn",
        True, TEXT_MUTED), (x + 8, ly))


def _draw_evolution_timeline(surface, x, y, w, h, metrics):
    """Timeline of recent topology changes — bottom section of Network view."""
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("EVOLUTION TIMELINE", True, ACCENT_GOLD),
                 (x + 8, y + 5))

    # Count summary
    nn = len(metrics.new_nodes)
    nc = len(metrics.new_connections)
    if nn > 0 or nc > 0:
        parts = []
        if nn: parts.append(f"+{nn} node{'s' if nn > 1 else ''}")
        if nc: parts.append(f"+{nc} conn{'s' if nc > 1 else ''}")
        summary = "  |  ".join(parts)
        surface.blit(FONT_BODY.render(f"Latest: {summary}", True, ACCENT_GREEN),
                     (x + 8, y + 22))
    else:
        surface.blit(FONT_BODY.render("Latest: No structural changes", True, TEXT_MUTED),
                     (x + 8, y + 22))

    # Detailed mutation log
    ry = y + 40
    changes = metrics.mutation_log_advanced[-8:]
    if changes:
        for ch in changes:
            if ry + 12 > y + h - 4:
                break
            c = (ACCENT_GREEN if "+" in ch[:8] else
                 ACCENT_RED if "-" in ch[:8] else TEXT_PRIMARY)
            # Highlight prefix (Gen X:)
            surface.blit(FONT_TINY.render(ch[:42], True, c), (x + 12, ry))
            ry += 11
    else:
        surface.blit(FONT_BODY.render(
            "  Waiting for evolution to begin...", True, TEXT_MUTED),
            (x + 8, ry))

    # Beginner-friendly latest changes
    beg = metrics.mutation_log_beginner
    if beg and ry + 14 < y + h:
        ry = max(ry, y + h - 18)
        joined = "  ".join(beg[:2])
        surface.blit(FONT_TINY.render(joined[:65], True, ACCENT_GOLD),
                     (x + 8, ry))


def _draw_complexity_summary(surface, x, y, w, h, metrics):
    """Complexity stats bar — shows brain size and growth trend."""
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)

    # Complexity bar
    max_complexity = 30
    current = metrics.node_count + metrics.enabled_connections
    progress = min(current / max_complexity, 1.0)
    bar_c = lerp_color(ACCENT_CYAN, ACCENT_PURPLE, progress)

    surface.blit(FONT_TINY.render("Simple", True, TEXT_MUTED), (x + 8, y + 6))
    cr = FONT_TINY.render("Complex", True, TEXT_MUTED)
    surface.blit(cr, (x + w - 8 - cr.get_width(), y + 6))
    draw_progress_bar(surface, x + 8, y + 18, w - 16, 10, progress, bar_c)

    # Stats line
    stats = (f"{metrics.node_count} nodes  |  "
             f"{metrics.enabled_connections} connections  |  "
             f"Gen {metrics.generation}")
    surface.blit(FONT_SMALL.render(stats, True, TEXT_PRIMARY), (x + 8, y + 34))

    # Topology history mini-trend
    hist = metrics.topology_history
    if len(hist) >= 2:
        prev_n = hist[-2][1]
        curr_n = hist[-1][1]
        if curr_n > prev_n:
            trend = "Growing"
            tc = ACCENT_GREEN
        elif curr_n < prev_n:
            trend = "Pruning"
            tc = ACCENT_RED
        else:
            trend = "Stable"
            tc = ACCENT_GOLD
        surface.blit(FONT_SMALL.render(trend, True, tc),
                     (x + w - 8 - FONT_SMALL.size(trend)[0], y + 34))


# ═══════════════════════════════════════════════════════════════════════════════
#          RIGHT PANEL — HISTORY VIEW COMPONENTS  (4th mode)
# ═══════════════════════════════════════════════════════════════════════════════
def _draw_history_network(surface, x, y, w, h, metrics, fc):
    """Draw the network architecture from a historical snapshot.

    Shows the topology at a specific generation with diff highlighting:
    green glow = node/connection added at this generation,
    red ghost = node/connection that was removed.
    """
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)

    snaps = metrics.genome_snapshots
    if not snaps:
        msg = FONT_BIG.render("No history yet — train first!", True, TEXT_MUTED)
        surface.blit(msg, (x + w // 2 - msg.get_width() // 2, y + h // 2 - 14))
        return

    idx = max(0, min(metrics.history_index, len(snaps) - 1))
    gen_num, snap = snaps[idx]
    prev_snap = snaps[idx - 1][1] if idx > 0 else None

    # Header
    surface.blit(FONT_HEADER.render(
        f"GENERATION {gen_num}  ({idx + 1}/{len(snaps)})", True, ACCENT_GOLD),
        (x + 8, y + 6))

    NX, NY, NW, NH = x + 12, y + 28, w - 24, h - 48

    # ── Classify nodes ───────────────────────────────────────────────────
    input_keys = [-1, -2, -3]
    output_keys = [0]
    hidden_keys = sorted(n for n in snap["nodes"] if n != 0)
    labels_in = ["Bird Y", "Top Pipe", "Bot Pipe"]
    labels_out = ["Jump"]

    # Detect changes from previous generation
    if prev_snap:
        new_nodes = snap["nodes"] - prev_snap["nodes"]
        removed_nodes = prev_snap["nodes"] - snap["nodes"]
        curr_c = set(k for k, (w2, e) in snap["connections"].items() if e)
        prev_c = set(k for k, (w2, e) in prev_snap["connections"].items() if e)
        new_conns = curr_c - prev_c
        removed_conns = prev_c - curr_c
    else:
        new_nodes = set()
        removed_nodes = set()
        new_conns = set()
        removed_conns = set()

    # ── Layout ───────────────────────────────────────────────────────────
    node_pos = {}
    radius = 22
    IX, OX = NX + 70, NX + NW - 70

    for i, k in enumerate(input_keys):
        sp = NH / (len(input_keys) + 1)
        node_pos[k] = (IX, NY + sp * (i + 1))

    for i, k in enumerate(output_keys):
        sp = NH / (len(output_keys) + 1)
        node_pos[k] = (OX, NY + sp * (i + 1))

    if hidden_keys:
        cols = max(1, (len(hidden_keys) + 3) // 4)
        cs = (OX - IX - 100) / max(cols + 1, 1)
        for i, k in enumerate(hidden_keys):
            c, r = i // 4, i % 4
            ric = min(4, len(hidden_keys) - c * 4)
            sp = NH / (ric + 1)
            node_pos[k] = (IX + 60 + cs * (c + 1), NY + sp * (r + 1))

    # ── Layer labels ─────────────────────────────────────────────────────
    il = FONT_SMALL.render("INPUT", True, NODE_INPUT)
    surface.blit(il, (IX - il.get_width() // 2, NY - 2))
    ol = FONT_SMALL.render("OUTPUT", True, NODE_OUTPUT)
    surface.blit(ol, (OX - ol.get_width() // 2, NY - 2))
    if hidden_keys:
        hl = FONT_SMALL.render("HIDDEN", True, NODE_HIDDEN)
        surface.blit(hl, ((IX + OX) // 2 - hl.get_width() // 2, NY - 2))

    # ── Draw removed connections (ghosted red) ───────────────────────────
    if prev_snap:
        for key, (weight, enabled) in prev_snap["connections"].items():
            if key in removed_conns and enabled:
                ik, ok = key
                if ik in node_pos and ok in node_pos:
                    s, e = node_pos[ik], node_pos[ok]
                    fade = abs(math.sin(fc * 0.05)) * 0.3 + 0.15
                    col = lerp_color(CARD_BG, ACCENT_RED, fade)
                    pygame.draw.line(surface, col,
                                     (int(s[0]), int(s[1])),
                                     (int(e[0]), int(e[1])), 2)
                    mx = int((s[0] + e[0]) / 2)
                    my = int((s[1] + e[1]) / 2)
                    surface.blit(FONT_TINY.render("REMOVED", True, ACCENT_RED),
                                 (mx - 18, my - 6))

    # ── Draw current connections ─────────────────────────────────────────
    for key, (weight, enabled) in snap["connections"].items():
        ik, ok = key
        if ik not in node_pos or ok not in node_pos:
            continue
        s, e = node_pos[ik], node_pos[ok]
        is_new = key in new_conns

        if enabled:
            col = (lerp_color((30, 50, 38), WEIGHT_POS, min(abs(weight) / 3, 1))
                   if weight > 0
                   else lerp_color((50, 30, 38), WEIGHT_NEG, min(abs(weight) / 3, 1)))
            th = max(2, min(5, int(abs(weight) * 1.5)))

            if is_new:
                p = abs(math.sin(fc * 0.08)) * 0.6 + 0.4
                col = lerp_color(col, ACCENT_GREEN, p * 0.85)
                th = max(th, 4)

            pygame.draw.line(surface, col,
                             (int(s[0]), int(s[1])),
                             (int(e[0]), int(e[1])), th)
            mx, my = int((s[0] + e[0]) / 2), int((s[1] + e[1]) / 2)
            wl_c = ACCENT_GREEN if is_new else TEXT_MUTED
            surface.blit(FONT_TINY.render(f"{weight:.2f}", True, wl_c),
                         (mx - 10, my - 8))
            if is_new:
                surface.blit(FONT_SMALL.render("NEW", True, ACCENT_GREEN),
                             (mx - 11, my + 2))
        else:
            pygame.draw.line(surface, WEIGHT_OFF,
                             (int(s[0]), int(s[1])),
                             (int(e[0]), int(e[1])), 1)

    # ── Draw nodes ───────────────────────────────────────────────────────
    for k, (nx, ny) in node_pos.items():
        if k in input_keys:
            bc, lbl = NODE_INPUT, labels_in[input_keys.index(k)]
        elif k in output_keys:
            bc, lbl = NODE_OUTPUT, labels_out[output_keys.index(k)]
        else:
            bc, lbl = NODE_HIDDEN, f"H{k}"

        is_new = k in new_nodes

        if is_new:
            gp = abs(math.sin(fc * 0.065)) * 0.6 + 0.4
            gr = radius + 10 + int(6 * gp)
            gs = pygame.Surface((gr * 2, gr * 2), pygame.SRCALPHA)
            pygame.draw.circle(gs, (45, 215, 95, int(90 * gp)), (gr, gr), gr)
            surface.blit(gs, (int(nx) - gr, int(ny) - gr))

        gc = lerp_color(CARD_BG, bc, 0.15)
        pygame.draw.circle(surface, gc, (int(nx), int(ny)), radius + 5)
        fill = lerp_color(CARD_BG, bc, 0.5)
        if is_new:
            fill = lerp_color(fill, ACCENT_GREEN, 0.45)
        pygame.draw.circle(surface, fill, (int(nx), int(ny)), radius)
        border_c = ACCENT_GREEN if is_new else bc
        pygame.draw.circle(surface, border_c, (int(nx), int(ny)), radius, 2)

        lt = FONT_SMALL.render(lbl, True, TEXT_WHITE)
        surface.blit(lt, (int(nx) - lt.get_width() // 2, int(ny) - 6))

        if is_new:
            nt = FONT_VALUE.render("NEW!", True, ACCENT_GREEN)
            surface.blit(nt, (int(nx) - nt.get_width() // 2,
                              int(ny) - radius - 18))

    # Stats footer
    en = sum(1 for (w2, e) in snap["connections"].values() if e)
    foot = f"Nodes: {len(hidden_keys) + 4}  |  Conns: {en}"
    if new_nodes or new_conns:
        foot += f"  |  +{len(new_nodes)}n +{len(new_conns)}c this gen"
    if removed_nodes or removed_conns:
        foot += f"  |  -{len(removed_nodes)}n -{len(removed_conns)}c"
    surface.blit(FONT_TINY.render(foot, True, TEXT_MUTED), (x + 8, y + h - 15))


def _draw_history_nav(surface, x, y, w, h, metrics):
    """Navigation controls for history replay."""
    draw_rounded_rect(surface, CARD_BG, (x, y, w, h), 6, 1, BORDER)
    surface.blit(FONT_HEADER.render("EVOLUTION REPLAY", True, ACCENT_GOLD),
                 (x + 8, y + 5))

    snaps = metrics.genome_snapshots
    total = len(snaps) if snaps else 0
    idx = metrics.history_index

    # Progress bar
    by = y + 22
    progress = (idx / max(total - 1, 1)) if total > 1 else 0
    draw_progress_bar(surface, x + 8, by, w - 16, 10, progress, ACCENT_GOLD)
    by += 14

    gen_txt = f"Gen {snaps[idx][0]}" if snaps and idx < total else "—"
    pos_txt = f"{idx + 1} / {total}" if total else "0 / 0"
    surface.blit(FONT_VALUE.render(gen_txt, True, TEXT_WHITE), (x + 8, by))
    surface.blit(FONT_SMALL.render(pos_txt, True, TEXT_SECONDARY),
                 (x + w - 8 - FONT_SMALL.size(pos_txt)[0], by + 2))
    by += 22

    # Controls
    playing = metrics.replay_playing
    play_c = ACCENT_GREEN if playing else TEXT_MUTED
    by += draw_key_badge(surface, x + 8, by, "<", "Previous Gen")
    by += draw_key_badge(surface, x + 8, by, ">", "Next Gen")
    by += draw_key_badge(surface, x + 8, by, "SPC", "Play" if not playing else "Pause",
                         playing)
    by += draw_key_badge(surface, x + 8, by, "HOME", "First Gen")
    by += draw_key_badge(surface, x + 8, by, "END", "Last Gen")

    by += 6
    pygame.draw.line(surface, BORDER, (x + 8, by), (x + w - 8, by), 1)
    by += 6

    by += draw_key_badge(surface, x + 8, by, "E", "End & History",
                         metrics.training_ended)
    by += draw_key_badge(surface, x + 8, by, "R", "Reset Training")


# ═══════════════════════════════════════════════════════════════════════════════
#                   DASHBOARD ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════════════
class Dashboard:
    def __init__(self, panel_x):
        self.x = panel_x
        self.width = RIGHT_PANEL_WIDTH
        self.height = PANEL_HEIGHT
        self.metrics = TrainingMetrics()
        self.frame_count = 0

    def render(self, surface):
        self.frame_count += 1
        pygame.draw.rect(surface, DARK_BG, (self.x, 0, self.width, self.height))
        pygame.draw.line(surface, BORDER, (self.x, 0), (self.x, self.height), 2)

        x, w, m = self.x + PADDING, self.width - 2 * PADDING, self.metrics

        if m.viz_mode == "beginner":
            self._render_beginner(surface, x, w, m)
        elif m.viz_mode == "advanced":
            self._render_advanced(surface, x, w, m)
        elif m.viz_mode == "network":
            self._render_network(surface, x, w, m)
        else:
            self._render_history(surface, x, w, m)

    def _render_beginner(self, surface, x, w, m):
        y = 6
        _draw_mode_title(surface, x, y, w, "HOW THE AI LEARNS", "SIMPLE", ACCENT_GREEN)
        y += 38
        _draw_beginner_network(surface, x, y, w, 172, m, self.frame_count)
        y += 178
        _draw_ai_thinking(surface, x, y, w, 60, m)
        y += 66
        _draw_brain_evolution(surface, x, y, w, 100, m)
        y += 106
        _draw_chart(surface, x, y, w, 125, m, "IS THE AI GETTING SMARTER?", simple=True)
        y += 131
        _draw_beginner_stats(surface, x, y, w, 98, m)
        y += 104
        surface.blit(FONT_TINY.render("Press [V] for Advanced View",
                     True, TEXT_MUTED), (x + w // 2 - 70, y))

    def _render_advanced(self, surface, x, w, m):
        y = 6
        _draw_mode_title(surface, x, y, w, "NEURAL NETWORK MONITOR", "ADVANCED", ACCENT_PURPLE)
        y += 38
        _draw_advanced_network(surface, x, y, w, 190, m, self.frame_count)
        y += 196
        _draw_network_evolution(surface, x, y, w, 108, m)
        y += 114
        _draw_chart(surface, x, y, w, 125, m, "FITNESS PROGRESSION", simple=False)
        y += 131
        _draw_advanced_stats(surface, x, y, w, 178, m)
        y += 184
        surface.blit(FONT_TINY.render("Press [V] for Live Network View",
                     True, TEXT_MUTED), (x + w // 2 - 76, y))

    def _render_network(self, surface, x, w, m):
        """3rd mode: Full-panel live network architecture."""
        y = 6
        _draw_mode_title(surface, x, y, w,
                         "LIVE BRAIN ARCHITECTURE", "NETWORK", ACCENT_CYAN)
        y += 38
        _draw_full_network(surface, x, y, w, 520, m, self.frame_count)
        y += 526
        _draw_evolution_timeline(surface, x, y, w, 130, m)
        y += 136
        _draw_complexity_summary(surface, x, y, w, 60, m)
        y += 66
        surface.blit(FONT_TINY.render("Press [V] for History View",
                     True, TEXT_MUTED), (x + w // 2 - 60, y))

    def _render_history(self, surface, x, w, m):
        """4th mode: Historical evolution replay."""
        y = 6
        _draw_mode_title(surface, x, y, w,
                         "EVOLUTION HISTORY", "HISTORY", ACCENT_GOLD)
        y += 38
        _draw_history_network(surface, x, y, w, 480, m, self.frame_count)
        y += 486
        _draw_history_nav(surface, x, y, w, 188, m)
        y += 194
        surface.blit(FONT_TINY.render("Press [V] for Simple View",
                     True, TEXT_MUTED), (x + w // 2 - 60, y))


# ═══════════════════════════════════════════════════════════════════════════════
#  SCOREBOARD
# ═══════════════════════════════════════════════════════════════════════════════
class Scoreboard:
    def __init__(self, filepath="scoreboard.json"):
        self.filepath = filepath
        self.data = self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {"all_time_best_score": 0, "all_time_best_generation": 0,
                "all_time_best_fitness": 0.0, "sessions": []}

    def save(self):
        try:
            with open(self.filepath, "w") as f:
                json.dump(self.data, f, indent=2)
        except IOError:
            pass

    def update(self, score, generation, fitness):
        changed = False
        if score > self.data["all_time_best_score"]:
            self.data["all_time_best_score"] = score
            self.data["all_time_best_generation"] = generation
            changed = True
        if fitness > self.data["all_time_best_fitness"]:
            self.data["all_time_best_fitness"] = round(fitness, 1)
            changed = True
        if changed:
            self.save()

    def end_session(self, best_score, generations, best_fitness):
        self.data["sessions"].append({
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "best_score": best_score,
            "generations": generations,
            "best_fitness": round(best_fitness, 1),
        })
        self.data["sessions"] = self.data["sessions"][-20:]
        self.save()
