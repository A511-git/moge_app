#!/usr/bin/env python3
"""Write one point cloud for each perspective photo.

MoGe predicts the camera-space points of that photo. Photos are not fused
with each other, and a panorama is not split into faces.

Each photo always writes ``<stem>.npy`` (float32 Nx3). ``--ply`` also writes
``<stem>.ply`` with RGB. Passing a folder keeps that folder's name and every
subfolder::

    input:  /photos/img_1.jpg
            /photos/img_2.jpg
            /photos/folder/img.jpg
    output: /output/photos/img_1.npy
            /output/photos/img_2.npy
            /output/photos/folder/img.npy

Passing one image writes ``<output>/<stem>.npy``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_parent_dir = str(Path(__file__).resolve().parent.parent)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

import click
import cv2
import numpy as np
import torch

try:
    from standalone_moge.model import MoGeModel
    from standalone_moge.utils.download_weights import MODELS, download_single, normalize_model_name
    from standalone_moge.utils.moge_world_poses import voxel_downsample_points, write_rgb_ply
except ImportError:
    from .model import MoGeModel
    from .utils.download_weights import MODELS, download_single, normalize_model_name
    from .utils.moge_world_poses import voxel_downsample_points, write_rgb_ply


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def discover_images(input_path: Path) -> List[Path]:
    """Return the one given file, or every image under a directory."""
    if input_path.is_file():
        return [input_path]
    images = [
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(images)


def pointcloud_output_path(input_path: Path, image_path: Path, output_root: Path, suffix: str) -> Path:
    """Mirror ``image_path`` under ``output_root``, with ``suffix`` in place of the image extension.

    A directory input keeps its own folder name, then the relative path inside
    it. A file input keeps only the file stem.
    """
    input_resolved = input_path.resolve()
    image_resolved = image_path.resolve()
    if input_resolved.is_dir():
        relative = image_resolved.relative_to(input_resolved)
        return output_root / input_resolved.name / relative.with_suffix(suffix)
    return output_root / f"{image_resolved.stem}{suffix}"


def _load_rgb(image_path: Path, resize_to: Optional[int]) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unreadable image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    if resize_to is not None and max(height, width) > int(resize_to):
        scale = float(resize_to) / float(max(height, width))
        target_width = max(1, int(round(width * scale)))
        target_height = max(1, int(round(height * scale)))
        rgb = cv2.resize(rgb, (target_width, target_height), interpolation=cv2.INTER_AREA)
    return rgb


def _infer_perspective(
    model: MoGeModel,
    rgb: np.ndarray,
    device: torch.device,
    resolution_level: int,
    num_tokens: Optional[int],
    refine_steps: int,
    use_fp16: bool,
    fov_x: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    tensor = torch.tensor(rgb.astype(np.float32) / 255.0, device=device).permute(2, 0, 1)
    kwargs = {
        "resolution_level": resolution_level,
        "apply_mask": True,
        "refine_steps": refine_steps,
        "use_fp16": use_fp16,
    }
    if fov_x is not None:
        kwargs["fov_x"] = float(fov_x)
    if num_tokens is not None:
        kwargs["num_tokens"] = num_tokens
    with torch.inference_mode():
        output = model.infer(tensor, **kwargs)
    points = output["points"].detach().float().cpu().numpy()
    depth = output["depth"].detach().float().cpu().numpy()
    mask = output["mask"].detach().cpu().numpy()
    if points.ndim == 4:
        points = points[0]
    if depth.ndim == 3:
        depth = depth[0]
    if mask.ndim == 3:
        mask = mask[0]
    mask_bool = mask.astype(bool) if mask.dtype == np.bool_ else mask > 0.5
    return points, depth, mask_bool


def perspective_to_pointcloud(
    model: MoGeModel,
    rgb: np.ndarray,
    device: torch.device,
    resolution_level: int,
    num_tokens: Optional[int],
    refine_steps: int,
    use_fp16: bool,
    fov_x: Optional[float],
    min_depth: float,
    max_depth: Optional[float],
    voxel_size: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return camera-space points and colors for one perspective photo."""
    points, depth, mask = _infer_perspective(
        model,
        rgb,
        device,
        resolution_level,
        num_tokens,
        refine_steps,
        use_fp16,
        fov_x,
    )
    if points.shape[:2] != rgb.shape[:2] or depth.shape[:2] != rgb.shape[:2]:
        raise RuntimeError(
            f"MoGe maps {points.shape} / {depth.shape} do not match image {rgb.shape[0]}x{rgb.shape[1]}"
        )
    finite = np.isfinite(points).all(axis=-1) & np.isfinite(depth)
    valid = mask & finite & (depth >= min_depth)
    if max_depth is not None:
        valid &= depth <= max_depth
    cloud = np.asarray(points[valid], dtype=np.float32)
    colors = np.asarray(rgb[valid], dtype=np.uint8)
    if voxel_size > 0.0 and len(cloud):
        cloud, colors = voxel_downsample_points(cloud, colors, voxel_size)
    return cloud, colors


def _resolve_checkpoint(
    model_name: str,
    pretrained_model_name_or_path: Optional[str],
    checkpoint_dir: Optional[str],
) -> Tuple[str, str]:
    model_key = normalize_model_name(model_name)
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
    elif os.environ.get("CHECKPOINT_DIR"):
        ckpt_dir = Path(os.environ["CHECKPOINT_DIR"])
    elif Path("/checkpoints").is_dir():
        ckpt_dir = Path("/checkpoints")
    else:
        ckpt_dir = Path("checkpoints")
    if pretrained_model_name_or_path is None:
        pretrained_model_name_or_path = download_single(model_key, ckpt_dir)
    return model_key, pretrained_model_name_or_path


@click.command(help="Write one point cloud .npy per perspective photo. --ply also writes the RGB .ply.")
@click.option("--input", "-i", "input_path", required=True, type=click.Path(exists=True, path_type=Path), help="One perspective image, or a folder of them.")
@click.option("--output", "-o", "output_path", type=click.Path(path_type=Path), default="./output", show_default=True, help="Root folder. The input folder name is created inside it.")
@click.option("--model", "-m", "model_name", type=click.Choice(["vitl", "vitg", "moge-3-vitl", "moge-3-vitg"]), default="vitl", show_default=True)
@click.option("--pretrained", "pretrained_model_name_or_path", type=str, default=None, help="Checkpoint path or Hugging Face repo.")
@click.option("--checkpoint_dir", type=click.Path(), default=None, help="Directory for auto-downloaded MoGe-3 weights.")
@click.option("--device", "device_name", type=str, default="cuda", show_default=True)
@click.option("--fp16", "use_fp16", is_flag=True, help="Run inference in FP16 on CUDA.")
@click.option("--resize", "resize_to", type=int, default=None, help="Cap the long image side before inference.")
@click.option("--resolution_level", type=int, default=9, show_default=True)
@click.option("--num_tokens", type=int, default=None)
@click.option("--refine_steps", type=click.IntRange(min=0), default=3, show_default=True)
@click.option("--fov_x", type=float, default=None, help="Horizontal field of view in degrees. Default: MoGe estimates it.")
@click.option("--min_depth", type=float, default=0.1, show_default=True, help="Drop points closer than this, in meters.")
@click.option("--max_depth", type=float, default=None, help="Drop points farther than this, in meters. Default keeps every valid point.")
@click.option("--voxel_size", type=float, default=0.0, show_default=True, help="Voxel size in meters. 0 keeps every point.")
@click.option("--ply", "save_ply", is_flag=True, help="Also write <filename>.ply. Without this flag only <filename>.npy is saved.")
def main(
    input_path: Path,
    output_path: Path,
    model_name: str,
    pretrained_model_name_or_path: Optional[str],
    checkpoint_dir: Optional[str],
    device_name: str,
    use_fp16: bool,
    resize_to: Optional[int],
    resolution_level: int,
    num_tokens: Optional[int],
    refine_steps: int,
    fov_x: Optional[float],
    min_depth: float,
    max_depth: Optional[float],
    voxel_size: float,
    save_ply: bool,
) -> None:
    if not (0 <= resolution_level <= 9):
        raise click.BadParameter("resolution_level must be between 0 and 9")
    if fov_x is not None and not (0.0 < fov_x < 180.0):
        raise click.BadParameter("fov_x must be between 0 and 180 degrees")
    if min_depth < 0:
        raise click.BadParameter("min_depth must be >= 0")
    if max_depth is not None and max_depth <= min_depth:
        raise click.BadParameter("max_depth must be greater than min_depth")
    if voxel_size < 0:
        raise click.BadParameter("voxel_size must be >= 0")

    images = discover_images(input_path)
    if not images:
        raise click.ClickException(f"No images found at {input_path}")

    if device_name.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(device_name)
    else:
        device = torch.device("cpu")
    if use_fp16 and device.type != "cuda":
        use_fp16 = False
        print("[ply] FP16 needs CUDA. Running in FP32.")

    model_key, weights = _resolve_checkpoint(model_name, pretrained_model_name_or_path, checkpoint_dir)
    model_params = MODELS.get(model_key, (None, None, "unknown"))[2]
    print(f"[ply] Loading MoGe-3 ({model_key}, {model_params}) from '{weights}' on {device}")
    model = MoGeModel.from_pretrained(weights).to(device).eval()

    written: dict[Path, Path] = {}
    print(f"[ply] {len(images)} perspective image(s) -> {output_path}")
    for index, image_path in enumerate(images, start=1):
        npy_path = pointcloud_output_path(input_path, image_path, output_path, ".npy")
        ply_path = pointcloud_output_path(input_path, image_path, output_path, ".ply")
        if npy_path in written:
            raise click.ClickException(
                f"{image_path} and {written[npy_path]} both write {npy_path}"
            )
        print(f"[ply] ({index}/{len(images)}) {image_path}")
        rgb = _load_rgb(image_path, resize_to)
        points, colors = perspective_to_pointcloud(
            model,
            rgb,
            device,
            resolution_level,
            num_tokens,
            refine_steps,
            use_fp16,
            fov_x,
            min_depth,
            max_depth,
            voxel_size,
        )
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(npy_path, np.asarray(points, dtype=np.float32))
        written[npy_path] = image_path
        print(f"[ply] Wrote {npy_path} ({len(points)} points)")
        if save_ply:
            write_rgb_ply(ply_path, points, colors)
            print(f"[ply] Wrote {ply_path} ({len(points)} points)")

    print(f"[ply] Finished {len(written)} point cloud(s) in {output_path}")


if __name__ == "__main__":
    main()
