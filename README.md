<h1 align="center">D2AC: Diffusion Actor Meets Distributional Critic</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2510.03508"><img src="https://img.shields.io/badge/arXiv-2510.03508-b31b1b.svg" alt="arXiv"></a>
  <a href="https://openreview.net/forum?id=8KbstCUXhH"><img src="https://img.shields.io/badge/Published_in-TMLR_2025-blue.svg" alt="TMLR"></a>
  <a href="https://d2ac-actor-critic.github.io/"><img src="https://img.shields.io/badge/Project-Page-green.svg" alt="Project Page"></a>
</p>

<p align="center">
  <img src="assets/d2ac_method.png" width="90%"/>
</p>

**D2AC** is a model-free actor-critic reinforcement learning algorithm that pairs a **distributional critic** (categorical return distribution with clipped double Q-learning) with a **diffusion actor** trained via a novel one-step policy improvement objective. D2AC achieves state-of-the-art performance across 18 challenging continuous control tasks — including high-dimensional locomotion (Humanoid, Dog), dexterous manipulation with sparse rewards (Shadow Hand), and a biology-inspired predator-prey benchmark — while being competitive with model-based methods like TD-MPC2 at an order of magnitude less compute.

<p align="center">
  <a href="https://arxiv.org/abs/2510.03508"><b>Paper</b></a> &nbsp;|&nbsp;
  <a href="https://d2ac-actor-critic.github.io/"><b>Project Page</b></a> &nbsp;|&nbsp;
  <a href="https://openreview.net/forum?id=8KbstCUXhH"><b>OpenReview</b></a>
</p>

---

## Environments

D2AC works out of the box across a wide range of environments, including locomotion and manipulation with both dense and sparse rewards.

<p align="center">
  <img src="assets/environments.png" width="95%"/>
</p>

---

## Results

### Dense Rewards — DeepMind Control Suite

D2AC achieves the best sample efficiency and asymptotic performance among model-free methods across 12 locomotion tasks, and is competitive with model-based TD-MPC2 without requiring a learned world model or planning.

<p align="center">
  <img src="assets/dm_control_results.png" width="95%"/>
</p>

### Sparse Rewards — Multi-Goal RL

On goal-conditioned manipulation tasks with binary sparse rewards, D2AC consistently outperforms or matches prior methods, with large margins on the challenging 20-DoF Shadow Hand domains.

<p align="center">
  <img src="assets/goal_rl_results.png" width="95%"/>
</p>

---

## Getting Started

### Prerequisites

- Python 3.10
- CUDA 11.8 (for GPU training)
- Conda (recommended)

The dense-reward and sparse-reward experiments use **separate environments** due to different simulator dependencies (DeepMind Control Suite vs. Gymnasium Robotics).

### Installation — Dense Rewards

```bash
cd dense_rewards

# Option 1: From the frozen environment file
conda env create --file environment_linux.yml

# Option 2: Manual setup
conda create -n d2ac python=3.10
conda activate d2ac
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install dm_control dm-env brax mujoco
pip install --upgrade "jax[cuda11_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install pandas tensorboardx
```

### Installation — Sparse Rewards

```bash
cd sparse_rewards

# Option 1: From the frozen environment file
conda env create --file environment_linux.yml

# Option 2: Manual setup
conda create -n d2ac_sparse python=3.10
conda activate d2ac_sparse
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install gymnasium-robotics opencv-python tensorboardx pandas
```

---

## Usage

### Dense Reward Environments

Run from the `dense_rewards/` directory:

```bash
# Dog Run
python -m d2ac.run --env dm:dog:run \
  --num_envs 4 --num_test_envs 4 --max_env_steps 3000000 \
  --targ_entropy_coef 0.0 --backup_method distributional \
  --discrete_mode linear --vmin -1000.0 --vmax 1000.0 --num_bins 201 \
  --n_sampling_steps_train 5 --n_sampling_steps_inference 2 --n_sampling_steps_planning 5 \
  --action_sampling_mode one_step --scalings edm --n_time_embed 32 \
  --pi_iters 2 --adamw
```

Change the `--env` flag to train on other DeepMind Control Suite tasks:

| Environment | `--env` flag |
|---|---|
| Walker Run | `dm:walker:run` |
| Hopper Hop | `dm:hopper:hop` |
| Quadruped Walk | `dm:quadruped:walk` |
| Humanoid Stand / Walk / Run | `dm:humanoid:stand` / `walk` / `run` |
| Dog Stand / Walk / Run / Trot | `dm:dog:stand` / `walk` / `run` / `trot` |
| Finger Turn Easy / Hard | `dm:finger:turn_easy` / `turn_hard` |
| Cheetah Run | `dm:cheetah:run` |

### Sparse Reward Environments

Run from the `sparse_rewards/` directory:

```bash
# Fetch Pick-and-Place
python -m d2ac.run --env gym:fetch:pick_and_place \
  --clip_inputs --normalize_inputs --adamw \
  --target_update_freq 10 --max_env_steps 2000000

# Shadow Hand Egg Rotation
python -m d2ac.run --env gym:hand:manipulate_egg_rotate \
  --n_workers 20 --gamma 0.99 --clip_inputs --normalize_inputs --adamw \
  --target_update_freq 10 --max_env_steps 5000000
```

Available goal-conditioned environments:

| Environment | `--env` flag |
|---|---|
| Fetch Reach / Push / Slide / Pick-and-Place | `gym:fetch:reach` / `push` / `slide` / `pick_and_place` |
| Shadow Hand Block / Egg / Pen | `gym:hand:manipulate_block` / `manipulate_egg_rotate` / `manipulate_pen` |

### Monitoring

Training logs are saved to TensorBoard:

```bash
tensorboard --logdir exp/
```

---

## Repository Structure

```
d2ac-public/
├── dense_rewards/                 # Dense-reward experiments (DeepMind Control Suite)
│   ├── d2ac/
│   │   ├── agent/                 # D2AC agent (diffusion actor + distributional critic)
│   │   ├── algo/                  # Main training loop
│   │   ├── configs/               # Environment and algorithm configs
│   │   ├── nets/                  # Network architectures
│   │   ├── replay/                # Replay buffer
│   │   ├── trainer/               # Policy and value function updates
│   │   ├── utils/                 # Logging, math, environment utilities
│   │   └── run.py                 # Entry point
│   └── environment_linux.yml
├── sparse_rewards/                # Sparse-reward experiments (Gymnasium Robotics)
│   ├── d2ac/
│   │   ├── agent/                 # Goal-conditioned D2AC agent with normalizer
│   │   ├── configs/               # Environment and algorithm configs
│   │   ├── learn/                 # Trainer for sparse reward settings
│   │   ├── nets/                  # Network architectures
│   │   ├── replay/                # Replay buffer with HER support
│   │   ├── runner/                # Training orchestration and rollouts
│   │   ├── utils/                 # Utilities and vectorized env wrappers
│   │   └── run.py                 # Entry point
│   ├── rl_utils/                  # Shared RL utilities
│   └── environment_linux.yml
└── assets/                        # Figures for README
```

---

## Citation

If you find this code useful, please cite our paper:

```bibtex
@article{zhang2025d2ac,
  title={D2 Actor Critic: Diffusion Actor Meets Distributional Critic},
  author={Zhang, Lunjun and Han, Shuo and Lyu, Hanrui and Stadie, Bradly C},
  journal={Transactions on Machine Learning Research (TMLR)},
  year={2025},
  url={https://openreview.net/forum?id=8KbstCUXhH}
}
```
