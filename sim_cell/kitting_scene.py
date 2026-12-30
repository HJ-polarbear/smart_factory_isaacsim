from __future__ import annotations

import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--cls", type=int, choices=[0, 1, 2], default=0, help="class id -> target bin")
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import numpy as np
import omni.timeline
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.manipulators.examples.franka import FrankaPickPlace

# class id -> target [x, y, z]; values are placeholders to tune in simulation
BIN_TARGETS = {
    0: np.array([-0.3, -0.3, 0.12]),
    1: np.array([-0.3, 0.0, 0.12]),
    2: np.array([-0.3, 0.3, 0.12]),
}


def main():
    rng = np.random.default_rng(args.seed)
    size = rng.uniform(0.04, 0.06, size=3)
    pos = np.array([rng.uniform(0.40, 0.60), rng.uniform(-0.20, 0.20), size[2] / 2])
    print(f"seed={args.seed} class={args.cls} cube_pos={pos} size={size}")

    SimulationManager.set_physics_sim_device(args.device)
    simulation_app.update()

    task = FrankaPickPlace()
    task.setup_scene(
        cube_initial_position=pos,
        cube_size=size,
        target_position=BIN_TARGETS[args.cls],
    )

    omni.timeline.get_timeline_interface().play()
    simulation_app.update()

    reset_needed, done = True, False
    while simulation_app.is_running():
        if SimulationManager.is_simulating() and not done:
            if reset_needed:
                task.reset(cube_position=pos)
                reset_needed = False
            task.forward("damped-least-squares")
        if task.is_done() and not done:
            print("done picking and placing")
            done = True
        simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
    finally:
        simulation_app.close()
