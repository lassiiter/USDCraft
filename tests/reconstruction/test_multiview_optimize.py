"""Integration tests for `usdcraft recon-pack-multiview` and `usdcraft recon-optimize`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import trimesh

from usdcraft.cli import main

HAS_IDR = importlib.util.find_spec("idr") is not None


@pytest.mark.skipif(not HAS_IDR, reason="Optional `idr` GPU optimizer package not installed")
def test_cli_recon_pack_and_optimize_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    gt = trimesh.creation.box(extents=(0.10, 0.07, 0.09))
    gt.apply_translation([0.0, 0.0, 0.045])
    gt_path = tmp_path / "gt_box.obj"
    gt.export(gt_path)

    ev_dir = tmp_path / "mv_evidence"
    rc = main(["recon-pack-multiview", str(gt_path), "--output", str(ev_dir), "--views", "6", "--resolution", "160"])
    assert rc == 0
    pack_out = json.loads(capsys.readouterr().out)
    assert pack_out["ok"] is True
    assert Path(pack_out["manifest_path"]).is_file()

    model_src = '''\
from sdk import (
    ArticulatedObject, BaseMode, Box, Inertial, Origin,
    RigidBodyProperties, TestContext, TestReport, estimate_mass_from_density,
)

PARAMS = {
    "sx": (0.070, 0.040, 0.160),
    "sy": (0.050, 0.030, 0.140),
    "sz": (0.065, 0.035, 0.150),
}
PHYSICS_META = {"material_class": "wood", "resting_plane": "z_min"}


def build_object_model(params=None) -> ArticulatedObject:
    p = {k: v[0] for k, v in PARAMS.items()}
    if params:
        p.update(params)
    size = (p["sx"], p["sy"], p["sz"])
    model = ArticulatedObject(name="param_box", base_mode=BaseMode.FLOATING)
    model.meta["mode"] = "static"
    shape = Box(size)
    mass = estimate_mass_from_density(shape, 650.0)
    model.physics_material("wood", static_friction=0.5, dynamic_friction=0.4, restitution=0.05, density=650.0)
    mat = model.material("wood_vis", rgba=(0.55, 0.35, 0.18, 1.0), roughness=0.6)
    body = model.part(
        "body",
        inertial=Inertial.from_geometry(shape, mass=mass, origin=Origin(xyz=(0.0, 0.0, size[2] * 0.5))),
        rigid_body=RigidBodyProperties(physics_material="wood"),
    )
    body.visual(shape, origin=Origin(xyz=(0.0, 0.0, size[2] * 0.5)), material=mat, name="box")
    return model


def run_tests() -> TestReport:
    ctx = TestContext(object_model)
    b = ctx.part_world_aabb("body")
    ctx.check("rests_on_ground", b is not None and abs(b[0][2]) < 1e-4)
    return ctx.report()


object_model = build_object_model()
'''
    model_path = tmp_path / "model.py"
    model_path.write_text(model_src, encoding="utf-8")

    out_dir = tmp_path / "opt_out"
    compile_dir = tmp_path / "compiled"
    rc2 = main([
        "recon-optimize",
        str(model_path),
        str(ev_dir),
        "--output",
        str(out_dir),
        "--budget",
        "12",
        "--max-iters",
        "25",
        "--write-back",
        "--check",
        "--compile-out",
        str(compile_dir),
    ])
    assert rc2 == 0
    opt_out = json.loads(capsys.readouterr().out)
    assert opt_out["ok"] is True
    assert opt_out["iou_after"] > 0.96
    assert opt_out["drop_test_passed"] is True
    assert opt_out["wrote_back"] is True
    assert opt_out["usdcraft_check_ok"] is True
    assert (compile_dir / "model.urdf").is_file()
    assert (compile_dir / "isaac" / "asset.usda").is_file()
