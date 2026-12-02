# Recording & Rendering `go2_recover` Rollouts in Blender

This guide describes the simplest end-to-end workflow to record deterministic evaluation rollouts from `go2_recover` into animated USD files and render them in **Blender (4.0+)**.

## Why USD?

- **Backend-agnostic:** Works identically with both `newton_mjwarp` (default) and `isaacsim_physx`, including `--headless` runs.
- **Native Blender support:** Blender 4.0+ imports `.usda` / `.usdc` files with animated `timeSamples`, meshes, and materials directly—no third-party plugins required.
- **Self-contained output:** `scripts/record_usd.py` caches and exports a local `go2_asset.usdc` (with collision meshes hidden) alongside each `<mode>.usda` animation file, so Blender does not need network access or IsaacLab's `/tmp` cache.

---

## Step 1: Record Evaluation Rollouts

From `/home/filip/IsaacLab` (or using `/home/filip/go2_recover/.venv/bin/python`), run `scripts/record_usd.py` with your trained checkpoint:

```bash
cd /home/filip/IsaacLab

# Record all 5 fallen modes (prone, side_left, side_right, back, falling)
uv run python /home/filip/go2_recover/scripts/record_usd.py \
    --task Isaac-Recovery-Flat-UnitreeGo2 \
    --checkpoint /path/to/model.pt \
    --output_dir /home/filip/go2_recover/recordings \
    --headless
```

### Useful Options

- `--modes prone back` — record only specific recovery modes.
- `--episode_s 7.0` — rollout duration in seconds (default `7.0`).
- `--task Isaac-Recovery-Rough-UnitreeGo2` — also exports the static terrain mesh into the `.usda` so uneven/sloped ground matches the robot's contacts.
- `physics=isaacsim_physx` — optionally switch physics backend to PhysX.

Output in `--output_dir`:
- `go2_asset.usdc` — flattened, self-contained Unitree Go2 visual asset.
- `<mode>.usda` — animated USD stage referencing `./go2_asset.usdc` at `1 / step_dt` fps (typically `50.0` fps) with the robot centered around `(0, 0, z)`.

---

## Step 2: Import into Blender

1. Open **Blender (4.0+)** and delete the default Cube (`X -> Delete`).
2. Go to **File -> Import -> Universal Scene Description (.usd\*)**.
3. Select `<output_dir>/<mode>.usda`.
4. In the import options (right-hand panel), ensure **Import Animation** and **Meshes** are checked, then click **Import USD**.
5. Press **Space** to preview the recovery animation in the viewport.

---

## Step 3: Set Up High-Quality Cycles Rendering

1. **Render Engine:**
   - In **Render Properties** (camera icon), set **Render Engine** to **Cycles**.
   - Set **Device** to **GPU Compute** (if available).
   - Enable **Denoising** (**OpenImageDenoise**).
   - Set **Max Samples** to `128`–`256` (good quality/speed balance).
2. **Lighting:**
   - **Quickest realistic look (HDRI):** In **Shader Editor**, switch the mode dropdown from *Object* to *World*, add an **Environment Texture** node (`Shift+A -> Texture -> Environment Texture`), load an `.exr` HDRI, and connect it to *Background -> World Output*.
   - Or add a soft **Area Light** (`Shift+A -> Light -> Area`) above and slightly in front of the robot.
3. **Ground Plane (for Flat Terrain):**
   - Add a plane (`Shift+A -> Mesh -> Plane`, scale `S -> 10`) at `Z = 0`.
   - Either give it a subtle matte material (Roughness `0.7`–`0.9`), or enable **Object Properties -> Visibility -> Shadow Catcher** if rendering over an HDRI/transparent background.
4. **Camera & Output:**
   - Frame the robot in the viewport and press `Ctrl + Alt + Numpad 0` to snap the active camera to your view.
   - In **Output Properties** (printer icon), set resolution (e.g. `1920x1080`), frame rate (`50` fps to match `step_dt = 0.02s`), and output format (**FFmpeg Video** with **MPEG-4 / H.264**, or **PNG** sequence).
   - Render the full animation with **Render -> Render Animation** (`Ctrl + F12`).
