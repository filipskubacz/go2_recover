# go2_recover

Standalone IsaacLab v3.1 extension for physically plausible Unitree Go2 fall recovery and self-righting with pure RL.

## Tasks

- `Isaac-Recovery-Flat-UnitreeGo2` — flat-ground fall recovery with curriculum over fallen-pose difficulty.
- `Isaac-Recovery-Rough-UnitreeGo2` — uneven and sloped terrain fall recovery (`HfRandomUniform`, `HfPyramidSloped`, `HfInvertedPyramidSloped`).

## Installation

Install editable into the IsaacLab `.venv`:

```bash
uv pip install --python /home/filip/IsaacLab/.venv/bin/python -e /home/filip/go2_recover --no-deps
```

## Training

Train with IsaacLab's unified CLI (defaults to `newton_mjwarp`; pass `physics=isaacsim_physx` to switch to PhysX):

```bash
cd /home/filip/IsaacLab

# Flat terrain fall recovery (Newton MJWarp default)
uv run isaaclab train --rl_library rsl_rl --task Isaac-Recovery-Flat-UnitreeGo2 --num_envs 4096 --headless

# Rough / sloped terrain fall recovery
uv run isaaclab train --rl_library rsl_rl --task Isaac-Recovery-Rough-UnitreeGo2 --num_envs 4096 --headless

# Switch physics backend to PhysX
uv run isaaclab train --rl_library rsl_rl --task Isaac-Recovery-Flat-UnitreeGo2 --num_envs 4096 --headless physics=isaacsim_physx
```

## Playback

Visualize a trained checkpoint interactively (uses `play_mode()` with full reset difficulty and noise disabled):

```bash
cd /home/filip/IsaacLab
uv run isaaclab play --rl_library rsl_rl --task Isaac-Recovery-Flat-UnitreeGo2 --num_envs 32 --checkpoint /path/to/model.pt
```

## Evaluation

Run structured recovery evaluation across fallen pose modes (side, supine, crumpled, etc.):

```bash
cd /home/filip/IsaacLab
uv run python /home/filip/go2_recover/scripts/eval_recovery.py \
    --task Isaac-Recovery-Flat-UnitreeGo2 \
    --checkpoint /path/to/model.pt
```
