from __future__ import annotations

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episodes", type=int, default=5)
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import numpy as np
import omni.timeline
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
from isaacsim.core.experimental.objects import Cube
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.manipulators.examples.franka import FrankaPickPlace

BIN_TARGETS = {
    0: np.array([-0.3, -0.3, 0.12]),
    1: np.array([-0.3, 0.0, 0.12]),
    2: np.array([-0.3, 0.3, 0.12]),
}
CLASS_COLORS = {0: [1.0, 0.0, 0.0], 1: [0.0, 1.0, 0.0], 2: [0.0, 0.0, 1.0]}
CUBE_SIZE = np.array([0.0515, 0.0515, 0.0515])


def main():
    rng = np.random.default_rng(args.seed)
    SimulationManager.set_physics_sim_device(args.device)
    simulation_app.update()

    task = FrankaPickPlace()
    task.setup_scene(cube_size=CUBE_SIZE)

    materials = {}
    for c, rgb in CLASS_COLORS.items():
        m = PreviewSurfaceMaterial(f"/Visual_materials/cls{c}")
        m.set_input_values("diffuseColor", rgb)
        materials[c] = m
    cube_view = Cube(paths="/World/Cube")

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()

    ep = 0
    need_start = True
    while simulation_app.is_running() and ep < args.episodes:
        if SimulationManager.is_simulating():
            if need_start:
                cls = int(rng.integers(0, 3))
                pos = np.array([rng.uniform(0.40, 0.60), rng.uniform(-0.20, 0.20), CUBE_SIZE[2] / 2])
                task.target_position = BIN_TARGETS[cls]
                task.reset(cube_position=pos)
                cube_view.apply_visual_materials(materials[cls])
                print(f"[episode {ep}] class={cls} cube_pos={pos}")
                need_start = False
            task.forward("damped-least-squares")
            if task.is_done():
                print(f"[episode {ep}] done")
                ep += 1
                need_start = True
        simulation_app.update()

    print("all episodes finished; close the window to exit")
    while simulation_app.is_running():
        simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
