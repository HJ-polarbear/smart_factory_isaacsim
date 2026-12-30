from __future__ import annotations

import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--per-class", type=int, default=5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--out", type=str, default=os.path.expanduser("~/smart_factory_kitting/data"))
args, _ = parser.parse_known_args()

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": args.headless})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, UsdGeom, Vt

CLASSES = ["cube", "sphere", "bar"]


def make_scene(stage):
    dome = stage.DefinePrim("/World/DomeLight", "DomeLight")
    dome.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(800.0)
    dome.CreateAttribute("inputs:color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))

    table = UsdGeom.Cube.Define(stage, "/World/Table")
    table.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(table).SetScale(Gf.Vec3f(1.0, 1.0, 0.01))
    UsdGeom.XformCommonAPI(table).SetTranslate(Gf.Vec3d(0, 0, -0.005))
    table.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(0.5, 0.5, 0.5)]))

    cam = UsdGeom.Camera.Define(stage, "/World/Camera")
    UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0, 0, 0.8))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))

    cube = UsdGeom.Cube.Define(stage, "/World/Obj_cube")
    cube.CreateSizeAttr(0.05)
    sph = UsdGeom.Sphere.Define(stage, "/World/Obj_sphere")
    sph.CreateRadiusAttr(0.03)
    bar = UsdGeom.Cube.Define(stage, "/World/Obj_bar")
    bar.CreateSizeAttr(0.04)
    UsdGeom.XformCommonAPI(bar).SetScale(Gf.Vec3f(3.0, 1.0, 1.0))
    return {"cube": cube, "sphere": sph, "bar": bar}


def randomize(stage, objs, cls, rng):
    for name, g in objs.items():
        img = UsdGeom.Imageable(g)
        img.MakeVisible() if name == cls else img.MakeInvisible()
    g = objs[cls]
    s = rng.uniform(0.8, 1.2)
    base = Gf.Vec3f(3.0, 1.0, 1.0) if cls == "bar" else Gf.Vec3f(1.0, 1.0, 1.0)
    api = UsdGeom.XformCommonAPI(g)
    api.SetScale(Gf.Vec3f(base[0] * s, base[1] * s, base[2] * s))
    z = {"cube": 0.025, "sphere": 0.03, "bar": 0.02}[cls] * s
    api.SetTranslate(Gf.Vec3d(rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), z))
    api.SetRotate(Gf.Vec3f(0, 0, rng.uniform(0, 360)))
    rgb = rng.uniform(0.1, 1.0, size=3)
    g.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in rgb])]))
    dome = stage.GetPrimAtPath("/World/DomeLight")
    dome.GetAttribute("inputs:intensity").Set(float(rng.uniform(300, 1500)))


def main():
    rng = np.random.default_rng(args.seed)
    omni.usd.get_context().new_stage()
    rep.orchestrator.set_capture_on_play(False)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    objs = make_scene(stage)

    rp = rep.create.render_product("/World/Camera", (224, 224))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "classes.txt"), "w") as f:
        f.write("\n".join(CLASSES))

    randomize(stage, objs, CLASSES[0], rng)
    for _ in range(5):
        rep.orchestrator.step(rt_subframes=4)
    rep.orchestrator.wait_until_complete()

    for cls in CLASSES:
        out_dir = os.path.join(args.out, cls)
        print(f"class {cls} -> {out_dir}")
        writer = rep.writers.get("BasicWriter")
        writer.initialize(output_dir=out_dir, rgb=True)
        writer.attach(rp)
        for i in range(args.per_class):
            randomize(stage, objs, cls, rng)
            rep.orchestrator.step(rt_subframes=64)
        rep.orchestrator.wait_until_complete()
        writer.detach()

    rp.destroy()


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()
finally:
    simulation_app.close()
