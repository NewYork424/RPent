"""Dataclass schemas shared by the offline grounding benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


JsonDict = dict[str, Any]


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    distortion_model: str | None = None
    coeffs: list[float] = field(default_factory=list)

    @classmethod
    def from_mapping(cls, data: JsonDict) -> "CameraIntrinsics":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            ppx=float(data["ppx"]),
            ppy=float(data["ppy"]),
            distortion_model=data.get("distortion_model"),
            coeffs=[float(v) for v in data.get("coeffs", [])],
        )


@dataclass
class CameraExtrinsics:
    matrix: list[list[float]]
    convention: str = "T_robot_camera"
    robot_frame: str = "robot"
    camera_frame: str = "camera"
    source: str | None = None

    @classmethod
    def from_mapping(cls, data: JsonDict) -> "CameraExtrinsics":
        matrix = data.get("matrix") or data.get("T_robot_camera")
        if matrix is None:
            matrix = data.get("T_right_base_d455_camera")
        if matrix is None:
            raise ValueError("camera extrinsics need a 4x4 matrix")
        return cls(
            matrix=[[float(v) for v in row] for row in matrix],
            convention=str(data.get("convention") or "T_robot_camera"),
            robot_frame=str(data.get("robot_frame") or data.get("coordinate_frame") or "robot"),
            camera_frame=str(data.get("camera_frame") or data.get("camera") or "camera"),
            source=data.get("source"),
        )


@dataclass
class GroundTruth:
    target_object_mask: str | None = None
    valid_region_mask: str | None = None
    representative_points: list[list[int]] = field(default_factory=list)
    invalid_reason_regions: dict[str, str] = field(default_factory=dict)
    notes: str | None = None

    @classmethod
    def from_mapping(cls, data: JsonDict | None) -> "GroundTruth":
        data = data or {}
        return cls(
            target_object_mask=data.get("target_object_mask"),
            valid_region_mask=data.get("valid_region_mask"),
            representative_points=data.get("representative_points") or [],
            invalid_reason_regions=data.get("invalid_reason_regions") or {},
            notes=data.get("notes"),
        )


@dataclass
class GroundingSample:
    sample_id: str
    task_instruction: str
    target_object: str
    target_part: str
    selection_purpose: str
    rgb_path: str
    depth_path: str
    camera_intrinsics: CameraIntrinsics | None
    camera_extrinsics: CameraExtrinsics | None
    camera_name: str
    ground_truth: GroundTruth = field(default_factory=GroundTruth)
    metadata: JsonDict = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: JsonDict) -> "GroundingSample":
        intr = data.get("camera_intrinsics")
        extr = data.get("camera_extrinsics")
        return cls(
            sample_id=str(data["sample_id"]),
            task_instruction=str(data.get("task_instruction") or ""),
            target_object=str(data.get("target_object") or ""),
            target_part=str(data.get("target_part") or ""),
            selection_purpose=str(data.get("selection_purpose") or ""),
            rgb_path=str(data["rgb_path"]),
            depth_path=str(data["depth_path"]),
            camera_intrinsics=CameraIntrinsics.from_mapping(intr) if intr else None,
            camera_extrinsics=CameraExtrinsics.from_mapping(extr) if extr else None,
            camera_name=str(data.get("camera_name") or ""),
            ground_truth=GroundTruth.from_mapping(data.get("ground_truth")),
            metadata=data.get("metadata") or {},
        )

    def to_dict(self) -> JsonDict:
        return asdict(self)

    def resolve_paths(self, base_dir: Path) -> "GroundingSample":
        data = self.to_dict()
        for key in ("rgb_path", "depth_path"):
            path = Path(data[key])
            if not path.is_absolute():
                data[key] = str((base_dir / path).resolve())
        gt = data.get("ground_truth") or {}
        for key in ("target_object_mask", "valid_region_mask"):
            if gt.get(key):
                path = Path(gt[key])
                if not path.is_absolute():
                    gt[key] = str((base_dir / path).resolve())
        return GroundingSample.from_mapping(data)


@dataclass
class PixelCandidate:
    u: int
    v: int
    confidence: float = 0.0
    target_description: str | None = None
    brief_basis: str | None = None
    selected_instance_id: str | None = None
    status: str = "OK"
    revised_query: str | None = None
    raw: JsonDict = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, data: JsonDict) -> "PixelCandidate":
        return cls(
            u=int(data.get("u", data.get("x", 0))),
            v=int(data.get("v", data.get("y", 0))),
            confidence=float(data.get("confidence", 0.0)),
            target_description=data.get("target_description"),
            brief_basis=data.get("brief_basis"),
            selected_instance_id=data.get("selected_instance_id"),
            status=str(data.get("status") or "OK"),
            revised_query=data.get("revised_query"),
            raw=data,
        )

    def to_dict(self) -> JsonDict:
        return asdict(self)


@dataclass
class ValidationResult:
    ok: bool
    failure_code: str | None
    failure_detail: str | None
    raw_pixel: list[int]
    raw_center_depth: float | None
    depth_repaired: bool
    repaired_pixel: list[int] | None
    final_depth: float | None
    point_camera_xyz: list[float] | None
    point_robot_xyz: list[float] | None
    valid_region_hit: bool | None
    target_object_hit: bool | None
    depth_window: JsonDict

    def to_dict(self) -> JsonDict:
        return asdict(self)

