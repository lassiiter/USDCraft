# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-view calibrated image optimization & 3D sensitivity diagnostics via ``idr``.

Bridges USDCraft ``model.py`` authoring scripts with IDR's ``nvdiffrast`` GPU continuous
parameter optimizer (``DirectFD`` / ``DesignVelocity`` / ``CMA-ES``) and NVIDIA Warp
3D volumetric sensitivity + rigid-body drop-test diagnostics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal


def _require_idr() -> Any:
    try:
        import idr.usdcraft as idr_uc
    except ImportError as exc:
        raise RuntimeError(
            "Multi-view GPU optimization requires the `idr` package (inverse-differentiable-renderer) "
            "installed in the active Python environment."
        ) from exc
    return idr_uc


def pack_multiview_evidence(
    source_mesh: Path,
    *,
    out_dir: Path,
    num_views: int = 6,
    resolution: int = 256,
    normalize_tabletop: bool = True,
    device: str = "cuda",
) -> dict[str, Any]:
    """Render calibrated multi-view RGB + masks from a source mesh into a mesh-free evidence folder."""
    idr_uc = _require_idr()
    manifest_path = idr_uc.pack_multiview_from_mesh(
        source_mesh,
        out_dir,
        resolution=resolution,
        num_views=num_views,
        normalize_tabletop=normalize_tabletop,
        device=device,
    )
    return {
        "ok": True,
        "manifest_path": str(manifest_path.resolve()),
        "evidence_dir": str(manifest_path.parent.resolve()),
        "target_sheet": str((manifest_path.parent / "target_sheet.png").resolve()),
        "num_views": int(num_views),
        "resolution": int(resolution),
    }


def optimize_model_multiview(
    model_path: Path,
    evidence_path: Path,
    *,
    out_dir: Path,
    backend: Literal["direct_fd", "design_velocity", "cmaes"] = "direct_fd",
    max_iters: int = 35,
    budget_s: float = 20.0,
    lambda_phys: float = 0.4,
    optimize_pose: bool = False,
    polish: bool = True,
    num_workers: int = 0,
    write_back: bool = False,
    run_check: bool = False,
    compile_out: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Continuously optimize ``PARAMS`` in ``model.py`` against calibrated multi-view images."""
    idr_uc = _require_idr()
    cfg = idr_uc.OptimizeConfig(
        backend=backend,
        max_iters=max_iters,
        wall_clock_budget_s=budget_s,
        lambda_phys=lambda_phys,
        optimize_pose=optimize_pose,
        polish=polish,
        num_workers=num_workers,
        write_back=write_back,
        run_usdcraft_check=run_check,
        compile_out_dir=compile_out,
        device=device,
    )
    outcome = idr_uc.optimize_usdcraft_model(
        model_path,
        evidence_path,
        out_dir,
        config=cfg,
    )
    return outcome.to_json_dict()
