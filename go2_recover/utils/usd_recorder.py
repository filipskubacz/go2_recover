# Copyright (c) 2026, Filip Skubacz
# SPDX-License-Identifier: BSD-3-Clause

"""Lightweight USD rollout recorder for exporting IsaacLab animations to Blender."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt


def _convert_mdl_materials_to_preview_surface(stage: Usd.Stage) -> None:
    """De-instance meshes and add ``UsdPreviewSurface`` outputs for Blender USD import.

    IsaacLab robot USDs typically use instanceable meshes with NVIDIA OmniPBR MDL
    shaders (``outputs:mdl:surface`` and ``inputs:diffuse_color_constant``), which
    Blender's USD importer ignores. This converts them to standard
    ``UsdPreviewSurface`` shaders on ``outputs:surface`` and applies
    ``MaterialBindingAPI`` where needed.
    """
    for prim in list(stage.Traverse()):
        if prim.IsInstance():
            prim.SetInstanceable(False)

    for prim in stage.Traverse():
        if prim.GetTypeName() == "":
            UsdGeom.Xform.Define(stage, prim.GetPath())

        if prim.HasRelationship("material:binding") and not prim.HasAPI(
            UsdShade.MaterialBindingAPI
        ):
            UsdShade.MaterialBindingAPI.Apply(prim)

        if not prim.IsA(UsdShade.Material):
            continue

        mat = UsdShade.Material(prim)
        if mat.GetSurfaceOutput().HasConnectedSource():
            continue

        diffuse = None
        emissive = None
        roughness = 0.4
        metallic = 0.0
        for child in prim.GetChildren():
            if not child.IsA(UsdShade.Shader):
                continue
            sh = UsdShade.Shader(child)
            for name, target in (
                ("diffuse_color_constant", "diffuse"),
                ("emissive_color", "emissive"),
                ("reflection_roughness_constant", "roughness"),
                ("metallic_constant", "metallic"),
            ):
                inp = sh.GetInput(name)
                val = inp.Get() if inp else None
                if val is not None:
                    if target == "diffuse":
                        diffuse = val
                    elif target == "emissive":
                        emissive = val
                    elif target == "roughness":
                        roughness = float(val)
                    elif target == "metallic":
                        metallic = float(val)

        preview = UsdShade.Shader.Define(stage, f"{prim.GetPath()}/PreviewSurface")
        preview.CreateIdAttr("UsdPreviewSurface")
        if diffuse is not None:
            preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse)
        if emissive is not None:
            preview.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
                emissive
            )
        preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        preview.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        mat.CreateSurfaceOutput().ConnectToSource(preview.ConnectableAPI(), "surface")


def export_local_robot_usd(
    usd_path: str,
    dest_path: Path,
    hide_collisions: bool = True,
) -> Path:
    """Resolve ``usd_path`` and export a self-contained local USD for Blender import.

    Args:
        usd_path: Source USD path or URL (e.g. ``UNITREE_GO2_CFG.spawn.usd_path``).
        dest_path: Destination local ``.usdc`` / ``.usd`` path.
        hide_collisions: If True, mark ``collisions`` prims invisible so Blender only
            renders the visual meshes.

    Returns:
        The written ``dest_path``.
    """
    from isaaclab.utils.assets import retrieve_file_path

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    resolved = retrieve_file_path(usd_path)
    src_stage = Usd.Stage.Open(resolved)
    if src_stage is None:
        raise RuntimeError(f"Failed to open USD stage from '{resolved}'.")

    src_stage.Export(str(dest_path))

    out_stage = Usd.Stage.Open(str(dest_path))
    _convert_mdl_materials_to_preview_surface(out_stage)
    if hide_collisions:
        for prim in out_stage.Traverse():
            if prim.GetName() == "collisions":
                UsdGeom.Imageable(prim).MakeInvisible()
    out_stage.GetRootLayer().Save()
    return dest_path


class UsdRolloutRecorder:
    """Records per-step body poses of an IsaacLab articulation into an animated USD stage.

    The resulting ``.usda`` references a local self-contained robot USD via a relative path
    and stores ``xformOp:translate`` / ``xformOp:orient`` ``timeSamples`` for each body prim
    at ``1 / step_dt`` frames per second, ready for Blender's native USD importer.
    """

    def __init__(
        self,
        output_usda: Path,
        robot_usd_ref: Path,
        body_names: Sequence[str],
        step_dt: float,
        env_origin: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.output_usda = Path(output_usda)
        self.output_usda.parent.mkdir(parents=True, exist_ok=True)
        self.env_origin = np.asarray(env_origin, dtype=np.float64)
        self.fps = 1.0 / float(step_dt)
        self._num_frames = 0

        self.stage = Usd.Stage.CreateNew(str(self.output_usda))
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        self.stage.SetTimeCodesPerSecond(self.fps)
        self.stage.SetFramesPerSecond(self.fps)
        self.stage.SetStartTimeCode(0)

        robot_prim = UsdGeom.Xform.Define(self.stage, "/Robot").GetPrim()
        try:
            rel_ref = robot_usd_ref.relative_to(self.output_usda.parent)
            ref_str = f"./{rel_ref.as_posix()}"
        except ValueError:
            ref_str = str(robot_usd_ref.resolve())
        robot_prim.GetReferences().AddReference(ref_str)

        self._body_ops: list[tuple[UsdGeom.XformOp, UsdGeom.XformOp]] = []
        for name in body_names:
            body_prim = self.stage.GetPrimAtPath(f"/Robot/{name}")
            if not body_prim.IsValid():
                raise ValueError(
                    f"Body prim '/Robot/{name}' not found in '{ref_str}'. "
                    "Check that the USD defaultPrim children match robot.body_names."
                )
            xf = UsdGeom.Xformable(body_prim)
            t_op = None
            r_op = None
            for op in xf.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    t_op = op
                elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                    r_op = op
            if t_op is None:
                t_op = xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
            if r_op is None:
                r_op = xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
            self._body_ops.append((t_op, r_op))

    def add_static_mesh(
        self,
        prim_path: str,
        vertices: np.ndarray,
        triangles: np.ndarray,
    ) -> None:
        """Write a static triangle mesh (e.g. rough terrain) shifted by ``-env_origin``."""
        verts = np.asarray(vertices, dtype=np.float64) - self.env_origin[None, :]
        tris = np.asarray(triangles, dtype=np.int32)

        mesh = UsdGeom.Mesh.Define(self.stage, prim_path)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
        mesh.GetFaceVertexCountsAttr().Set(
            Vt.IntArray([3] * len(tris))
        )
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(tris.reshape(-1)))
        mesh.GetSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)

    def record_step(
        self,
        body_pos_w: np.ndarray,
        body_quat_w_xyzw: np.ndarray,
    ) -> None:
        """Record one simulation frame.

        Args:
            body_pos_w: Array of shape ``(num_bodies, 3)`` in world frame.
            body_quat_w_xyzw: Array of shape ``(num_bodies, 4)`` in ``(x, y, z, w)`` order.
        """
        t = Usd.TimeCode(self._num_frames)
        pos = np.asarray(body_pos_w, dtype=np.float64) - self.env_origin[None, :]
        quat = np.asarray(body_quat_w_xyzw, dtype=np.float64)

        for idx, (t_op, r_op) in enumerate(self._body_ops):
            px, py, pz = pos[idx]
            qx, qy, qz, qw = quat[idx]
            t_op.Set(Gf.Vec3d(float(px), float(py), float(pz)), time=t)
            r_op.Set(Gf.Quatd(float(qw), float(qx), float(qy), float(qz)), time=t)

        self._num_frames += 1

    def save(self) -> Path:
        """Finalize time range and save the USD stage."""
        end_frame = max(0, self._num_frames - 1)
        self.stage.SetEndTimeCode(end_frame)
        self.stage.GetRootLayer().Save()
        return self.output_usda
