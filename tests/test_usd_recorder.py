# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for USD rollout recording utilities."""

from __future__ import annotations

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from go2_recover.utils.usd_recorder import (
    UsdRolloutRecorder,
    _convert_mdl_materials_to_preview_surface,
)


def _make_dummy_robot_usd(path) -> None:
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/go2_description").GetPrim()
    stage.SetDefaultPrim(root)
    for name in ("base", "FL_hip"):
        body = UsdGeom.Xform.Define(stage, f"/go2_description/{name}")
        body.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
        body.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
        UsdGeom.Cube.Define(stage, f"/go2_description/{name}/visuals")
        UsdGeom.Cube.Define(stage, f"/go2_description/{name}/collisions")
    stage.GetRootLayer().Save()


def test_usd_rollout_recorder_writes_time_samples_and_mesh(tmp_path):
    robot_usd = tmp_path / "go2_asset.usdc"
    _make_dummy_robot_usd(robot_usd)

    out_usda = tmp_path / "prone.usda"
    recorder = UsdRolloutRecorder(
        output_usda=out_usda,
        robot_usd_ref=robot_usd,
        body_names=["base", "FL_hip"],
        step_dt=0.02,
        env_origin=(10.0, 20.0, 0.0),
    )
    recorder.add_static_mesh(
        "/Terrain",
        vertices=np.array([[10.0, 20.0, 0.0], [11.0, 20.0, 0.0], [10.0, 21.0, 0.0]]),
        triangles=np.array([[0, 1, 2]]),
    )

    # Frame 0 and Frame 1 (XYZW identity quaternion)
    pos0 = np.array([[10.0, 20.0, 0.1], [10.2, 20.1, 0.1]])
    pos1 = np.array([[10.0, 20.0, 0.35], [10.2, 20.1, 0.35]])
    quat_xyzw = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])

    recorder.record_step(pos0, quat_xyzw)
    recorder.record_step(pos1, quat_xyzw)
    saved = recorder.save()

    assert saved == out_usda
    stage = Usd.Stage.Open(str(saved))
    assert stage.GetTimeCodesPerSecond() == 50.0
    assert stage.GetStartTimeCode() == 0.0
    assert stage.GetEndTimeCode() == 1.0

    base_prim = stage.GetPrimAtPath("/Robot/base")
    assert base_prim.IsValid()
    xf = UsdGeom.Xformable(base_prim)
    ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
    assert ops["xformOp:translate"].Get(time=0) == Gf.Vec3d(0.0, 0.0, 0.1)
    assert ops["xformOp:translate"].Get(time=1) == Gf.Vec3d(0.0, 0.0, 0.35)
    assert ops["xformOp:orient"].Get(time=0) == Gf.Quatd(1.0, 0.0, 0.0, 0.0)

    terrain_prim = stage.GetPrimAtPath("/Terrain")
    assert terrain_prim.IsValid()
    pts = UsdGeom.Mesh(terrain_prim).GetPointsAttr().Get()
    assert np.allclose(np.array(pts[0]), [0.0, 0.0, 0.0])


def test_convert_mdl_materials_to_preview_surface(tmp_path):
    usd_path = tmp_path / "mdl_mat.usda"
    stage = Usd.Stage.CreateNew(str(usd_path))
    stage.DefinePrim("/Robot/base/visuals")
    mat = UsdShade.Material.Define(stage, "/Looks/BodyMat")
    mdl = UsdShade.Shader.Define(stage, "/Looks/BodyMat/Shader")
    mdl.CreateIdAttr("UsdPreviewSurface")
    mdl.GetPrim().CreateAttribute(
        "info:implementationSource", Sdf.ValueTypeNames.Token
    ).Set("sourceAsset")
    mdl.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(
        Gf.Vec3f(0.9, 0.95, 0.95)
    )
    mat.CreateOutput("mdl:surface", Sdf.ValueTypeNames.Token).ConnectToSource(
        mdl.ConnectableAPI(), "out"
    )

    _convert_mdl_materials_to_preview_surface(stage)

    assert stage.GetPrimAtPath("/Robot/base/visuals").GetTypeName() == "Xform"
    surface_out = mat.GetSurfaceOutput()
    assert surface_out.HasConnectedSource()
    src_api, _, _ = surface_out.GetConnectedSource()
    pv = UsdShade.Shader(src_api.GetPrim())
    assert pv.GetIdAttr().Get() == "UsdPreviewSurface"
    assert pv.GetInput("diffuseColor").Get() == Gf.Vec3f(0.9, 0.95, 0.95)
