# 🧠 NEAT Flappy Bird — AI Neural Network Trainer

An AI-powered Flappy Bird where neural networks **learn to play from scratch** using neuroevolution. Watch the AI evolve in real-time through a dual-mode visualization dashboard that shows exactly how the neural network learns, thinks, and improves.

---

## 🌟 Features

### 🎮 Core Game
- Classic Flappy Bird gameplay — birds fly through pipes, score points
- **25 AI birds** train simultaneously per generation
- **Pixel-perfect collision** using pygame masks
- **Progressive difficulty** — pipe gaps shrink and speed increases over generations
- **Moving pipes** — After score 5, pipes oscillate up and down with increasing speed
- **Variable pipe gaps** — Each pipe gets a randomized gap size for extra challenge

### 🧬 AI Training (NEAT Algorithm)
- **NeuroEvolution of Augmenting Topologies** — the network structure itself evolves
- Neural networks start with zero hidden nodes and grow connections over generations
- Species-based competition prevents premature convergence
- Fitness-based selection: birds that survive longer and pass more pipes reproduce

### 📊 Dual-Mode Visualization Dashboard

#### 🟢 Simple Mode (for Everyone)
- **"What the Bird Sees → What It Does"** — Box-based network with plain English labels
- **Animated data flow arrows** — Watch information travel through the brain
- **AI Thinking bubble** — Plain English thoughts: *"I'm flying low... JUMP! (82% confident)"*
- **"How the Brain is Growing"** — Complexity bar + plain English mutation descriptions
- **"Is the AI Getting Smarter?"** — Live fitness chart with trend indicators
- **Quick Stats** — Score, Birds Alive, Training Round

#### 🟣 Advanced Mode (for Developers/Researchers)
- **Full network topology** — Node-edge diagram with weights, activations, and glow effects
- **Live activation values** — See real numbers flowing through each node
- **Network Evolution** — Complexity bar chart showing nodes/connections growing + mutation log
- **Fitness progression chart** — Best and average fitness with labeled axes
- **Technical stats** — Fitness, species count, nodes, connections, death causes, moving pipe status
- **Connection legend** — Green = positive weight, Red = negative, Thickness = strength

### 🎛️ Controls Panel (Left Side)
- Full keyboard shortcut reference always visible
- **Speed indicator** — Visual progress bar showing current training speed
- **Generation progress** — How far through the 100 generations
- **Difficulty meter** — Shows current difficulty level (Easy/Medium/Hard)
- **Moving pipes indicator** — Shows when pipes start oscillating
- **Survival timer** — Longest survival time in seconds
- **View mode indicator** — Shows current visualization mode

### ⚡ Game Controls
- **Speed control** — Train at 1x, 2x, 3x, 5x, 10x, or MAX (uncapped) speed
- **Pause/Resume** — Freeze training and step frame-by-frame
- **Debug lines** — Toggle red lines showing what the AI "sees"
- **View toggle** — Switch between Simple and Advanced dashboard

### 🏆 Persistent Scoreboard
- Saves all-time best scores to `scoreboard.json`
- Tracks session history with dates, scores, and fitness values
- Survives across multiple training runs

---

## 🖥️ Interface Layout

```
┌──────────────┬────────────────────────────┬───────────────────────────────────────┐
│              │                            │                                       │
│   CONTROLS   │                            │   🧠 HOW THE AI LEARNS     [SIMPLE]  │
│              │                            │                                       │
│   SPEED      │                            │   ┌──────────┐      ┌─────────────┐  │
│   [+] Up     │                            │   │ Height   │ ───→ │             │  │
│   [-] Down   │    FLAPPY BIRD GAME        │   │ Top Pipe │ ───→ │   JUMP!     │  │
│   [0] Max    │                            │   │ Bot Pipe │ ───→ │   82%       │  │
│   [1] 1x     │        Score: 12           │   └──────────┘      └─────────────┘  │
│              │        Gen: 5              │                                       │
│   PLAYBACK   │        Alive: 23/50        │   💭 "I should JUMP! (82% sure)"     │
│   [P] Pause  │        Speed: 2x           │                                       │
│   [SPC] Step │                            │   📈 IS THE AI GETTING SMARTER?       │
│              │                            │   ▁▂▃▅▇ Improving!                   │
│   DISPLAY    │                            │                                       │
│   [D] Lines  │                            │   📊 Score: 12   Best: 42            │
│   [V] View   │                            │      Birds: 23   Round: 5            │
│              │                            │                                       │
│   ─────────  │                            │   Press [V] for Advanced View         │
│   Speed ████ │                            │                                       │
│   Gen  █████ │                            │                                       │
│   Diff ██░░░ │                            │                                       │
│              │                            │                                       │
└──────────────┴────────────────────────────┴───────────────────────────────────────┘
     160px              600px                            500px             = 1260px
```

---

## 🧬 How NEAT Works (Simple Explanation)

### What is NEAT?
**NEAT** (NeuroEvolution of Augmenting Topologies) is an algorithm that evolves neural networks using principles inspired by biological evolution.

### The Learning Process

```
Generation 1                   Generation 15                  Generation 50
┌──────────────┐           ┌──────────────┐             ┌──────────────┐
│ 25 birds     │           │ 25 birds     │             │ 25 birds     │
│ Random brain │ ─evolve─→ │ Growing brain│  ─evolve─→  │ Complex brain│
│ 3→1 network  │           │ 3→H→1 (5n)  │             │ 3→HH→1 (8n) │
│ Score: 0     │           │ Score: 3     │             │ Score: 20+   │
│ Static pipes │           │ MOVING pipes │             │ Fast + tight │
└──────────────┘           └──────────────┘             └──────────────┘
```

1. **Start**: 25 birds spawn, each with a random tiny brain (neural network)
2. **Play**: All birds play simultaneously — each neural network decides when to jump
3. **Evaluate**: Birds that survive longer and pass more pipes get higher **fitness**
4. **Challenge**: After score 5, pipes start MOVING up/down to test the AI
5. **Evolve**: Best brains reproduce with random mutations:
   - New connections between neurons
   - New neurons (hidden nodes) added
   - Connection weights adjusted
6. **Repeat**: A new generation of 25 birds plays with evolved brains
7. **Result**: Over 50-100 generations, the brain grows from simple to complex

### What the AI "Sees" (3 Inputs)
| Input | What it means |
|-------|---------------|
| **Bird Y** | How high/low the bird is on screen |
| **Distance to Top Pipe** | Gap between bird and the top pipe edge |
| **Distance to Bottom Pipe** | Gap between bird and the bottom pipe edge |

### What the AI "Decides" (1 Output)
| Output value | Action |
|-------------|--------|
| **> 0.5** | JUMP (flap wings) |
| **≤ 0.5** | Don't jump (fall with gravity) |

### How the Brain Evolves
- **Starts**: 3 inputs → 1 output (direct connections, no hidden neurons)
- **Evolves**: NEAT may add hidden neurons and new connections
- **Weights**: Connection strengths are adjusted via mutation
- **Species**: Similar brains compete within species to protect innovation

---

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Game Engine** | [Pygame](https://www.pygame.org/) | Game rendering, input handling, collision detection |
| **AI Algorithm** | [NEAT-Python](https://neat-python.readthedocs.io/) | Neuroevolution — evolving neural network topology |
| **Visualization** | Pygame (real-time) + [Matplotlib](https://matplotlib.org/) (post-training) | Live dashboard + SVG charts |
| **Network Graphs** | [Graphviz](https://graphviz.org/) | Post-training network topology SVGs |
| **Data** | JSON | Persistent scoreboard storage |
| **Language** | Python 3.8+ | Everything |

---

## 📁 Project Structure

```
NEAT-Flappy-Bird/
├── flappy_bird.py            # Main game — NEAT training loop, game classes, rendering
├── dashboard.py              # Dual-mode visualization dashboard + controls panel
├── visualize.py              # Post-training charts (fitness, species, network SVGs)
├── config-feedforward.txt    # NEAT algorithm configuration (population, mutation rates)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── imgs/                     # Game sprites
│   ├── bird1.png, bird2.png, bird3.png   # Bird animation frames
│   ├── pipe.png              # Pipe sprite
│   ├── bg.png                # Background
│   └── base.png              # Ground/floor
├── scoreboard.json           # Persistent high scores (auto-generated)
├── best.pickle               # Saved winner genome (auto-generated)
└── output/                   # Post-training charts (auto-generated)
    ├── avg_fitness.svg        # Fitness progression chart
    ├── speciation.svg         # Species evolution chart
    └── winner_network.svg     # Best neural network topology
```

---

## 🚀 Installation & Running

### Prerequisites
- Python 3.8 or newer
- pip (Python package manager)

### Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the training
python flappy_bird.py
```

### What Happens When You Run
1. A **1260×800 window** opens with three panels
2. **25 birds** start playing simultaneously
3. Watch the **left panel** for controls, the **center** for the game, the **right** for AI visualization
4. Training runs for up to **100 generations** — watch the brain evolve!
5. After score 5, **pipes start moving** — the real challenge begins
6. After training, charts are saved to `output/` and the best brain to `best.pickle`

---

## 🎮 Keyboard Controls

| Key | Action | Description |
|-----|--------|-------------|
| `+` / `=` / `→` / `↑` | **Speed Up** | Increase training speed (1x → 2x → 3x → 5x → 10x → MAX) |
| `-` / `←` / `↓` | **Speed Down** | Decrease training speed |
| `0` | **Max Speed** | Remove FPS cap — train as fast as possible |
| `1` | **Normal Speed** | Reset to 1x (30 FPS) |
| `P` | **Pause / Resume** | Freeze training; screen shows PAUSED overlay |
| `SPACE` | **Step Frame** | While paused, advance exactly one frame |
| `D` | **Debug Lines** | Toggle red lines showing bird-to-pipe distances |
| `V` | **Toggle View** | Switch between Simple and Advanced dashboard |

---

## ⚙️ Configuration

The NEAT algorithm is configured in `config-feedforward.txt`:

| Parameter | Default | What it does |
|-----------|---------|-------------|
| `pop_size` | 25 | Number of birds per generation |
| `fitness_threshold` | 1000 | Training stops when a bird reaches this fitness |
| `num_inputs` | 3 | Bird Y, distance to top pipe, distance to bottom pipe |
| `num_outputs` | 1 | Single output: jump probability |
| `activation_default` | tanh | Activation function (output range: -1 to 1) |
| `num_hidden` | 0 | Starting hidden nodes (NEAT adds them via mutation) |
| `conn_add_prob` | 0.6 | Chance of adding a new connection per mutation |
| `node_add_prob` | 0.3 | Chance of adding a new hidden node per mutation |
| `weight_mutate_rate` | 0.8 | Chance of mutating connection weights |

### Difficulty Scaling
The game gets progressively harder to challenge the AI:
- **Pipe gap**: Starts at ~180px (with ±20px random variation per pipe), decreases 3px/gen (min ~130px)
- **Pipe speed**: Starts at 6.0, increases by 0.15 per generation (max 8.0)
- **Moving pipes**: After score 5, pipes oscillate up/down. Speed and range increase with score.
- Scaling begins after generation 2

---

## 📊 Dashboard Sections Explained

### Simple Mode — "How the AI Learns"

| Section | What it shows |
|---------|---------------|
| **Network Boxes** | Three input boxes (what the bird sees) connected by arrows to a decision box (jump or wait). Arrow color shows whether each input encourages jumping (green) or waiting (red). Animated dots show data flowing through the brain. |
| **AI Thinking** | Plain English interpretation of what the AI is "thinking" right now. Example: *"I'm at a comfortable height" • "Top pipe is very close!" • "JUMP! (82% confident)"* |
| **Brain Evolution** | Shows how the brain is growing: complexity bar (Simple → Complex), brain cell count + connections, and plain English descriptions of recent mutations (e.g., *"Grew 2 new brain cells!"*) |
| **Getting Smarter?** | Live fitness chart with trend indicator (Improving/Stable/Struggling). Shows live fitness even during gen 1. |
| **Quick Stats** | Score, best score, birds alive, training round. |

### Advanced Mode — "Neural Network Monitor"

| Section | What it shows |
|---------|---------------|
| **Network Topology** | Full node-and-edge graph. Circle nodes show activation values. Lines show connections — green for positive weights, red for negative, thickness for strength. Hidden nodes appear as the network evolves. |
| **Network Evolution** | Split panel: Left shows topology complexity bar chart (nodes + connections growth over generations). Right shows a detailed mutation log with color-coded entries (+Node in green, -Conn in red, ~weight changes). |
| **Fitness Progression** | Chart with two lines: best fitness (green) and average fitness (blue) per generation. Numerical Y-axis labels. |
| **Training Stats** | 8 metric cards plus death tracker (Pipe/Floor/Ceiling), pipe difficulty, and moving pipe status. |

---

## 🔧 Methodology

### Fitness Function
```
fitness = (0.1 × frames_survived) + (5 × pipes_passed) - (1 × if_hit_pipe)
```

- Birds earn **0.1 fitness per frame** just for staying alive
- Birds earn **+5 bonus** for each pipe successfully passed
- Birds lose **-1** if they crash into a pipe (minor penalty)
- Birds that hit the floor or fly too high are removed with no additional penalty

### Selection & Reproduction
- **Elitism**: Top 2 genomes carry over unchanged
- **Survival threshold**: Top 20% of each species reproduce
- **Species protection**: Similar brains compete within species, protecting novel structures
- **Stagnation**: Species that don't improve for 15 generations are eliminated

### Why NEAT?
Traditional neural networks require you to design the network architecture manually. NEAT is different — it **evolves both the weights AND the structure** of the network. This means:
- Networks start minimal (just inputs → output)
- Complexity is added only when it helps performance
- The algorithm discovers the right architecture automatically

---

## 🐛 Bug Fixes (From Original)

| Bug | Fix |
|-----|-----|
| Bird removal during forward iteration caused wrong birds to be removed | Changed to `to_remove` set with reverse-order removal |
| Bare `except:` silently swallowed all errors | Changed to `except IndexError:` |
| `pipe.passed` check used stale `bird` variable from ended loop | Changed to `birds[0].x` (all birds share same X position) |
| `visualize.py` imported but never called | Wired into post-training phase with error handling |

---

## 📝 License

This project is for educational and personal use.
