"""Validate a Polycam export before gsplat training.

Checks COLMAP or NeRF/transforms.json format, cross-references images
against metadata, and recommends --data_factor based on resolution.

Usage:
    python validate_data.py --data_dir /path/to/polycam_export

Importable:
    from validate_data import validate
    result = validate("/path/to/polycam_export")
"""

import argparse
import json
import struct
import sys
from pathlib import Path

from PIL import Image

# Handle import whether called as standalone script or as module
try:
    from src.utils import fmt_size
except ImportError:
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from utils import fmt_size

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ── COLMAP binary parsers ────────────────────────────────────────────────────
# COLMAP stores num_entries as the first uint64 in each .bin file.

def _parse_points3d_count(path: Path) -> int | None:
    """Read the sparse point count from the COLMAP points3D.bin header."""
    try:
        with open(path, "rb") as f:
            data = f.read(8)
            if len(data) < 8:
                return None
            return struct.unpack("<Q", data)[0]
    except OSError:
        return None


def _parse_image_names(path: Path) -> list[str]:
    """Extract image filenames from COLMAP images.bin.

    Binary layout per image:
      image_id      uint32
      qw,qx,qy,qz  float64 × 4
      tx,ty,tz      float64 × 3
      camera_id     uint32
      name          null-terminated string
      num_points2D  uint64
      points2D      (float64, float64, int64) × num_points2D
    """
    names: list[str] = []
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return names

    if len(data) < 8:
        return names

    num_images = struct.unpack("<Q", data[:8])[0]
    offset = 8

    for _ in range(num_images):
        # 4 (id) + 7×8 (quats+trans) + 4 (cam_id) = 64 bytes before name
        if offset + 64 > len(data):
            break
        offset += 4 + 7 * 8 + 4

        # name is null-terminated
        end = data.index(b"\x00", offset)
        name = data[offset:end].decode("utf-8", errors="replace")
        names.append(name)
        offset = end + 1

        # skip points2D block
        if offset + 8 > len(data):
            break
        num_pts2d = struct.unpack("<Q", data[offset : offset + 8])[0]
        offset += 8 + num_pts2d * 24  # each point2D is (f64, f64, i64)

    return names


# ── Format detection ─────────────────────────────────────────────────────────

def _detect_format(data_dir: Path) -> str | None:
    sparse = data_dir / "sparse" / "0"
    colmap_files = ["cameras.bin", "images.bin", "points3D.bin"]
    has_colmap = all((sparse / f).exists() for f in colmap_files)
    has_transforms = (data_dir / "transforms.json").exists()

    if has_colmap:
        return "COLMAP"
    if has_transforms:
        return "transforms.json"
    return None


# ── Resolution recommendation ───────────────────────────────────────────────

def _recommend_factor(images_dir: Path, image_files: list[Path]) -> tuple[int, tuple[int, int] | None]:
    """Sample the first image to determine resolution and recommend data_factor."""
    if not image_files:
        return 1, None

    try:
        with Image.open(image_files[0]) as img:
            w, h = img.size
    except Exception:
        return 1, None

    longest = max(w, h)
    if longest <= 1920:
        factor = 1
    elif longest <= 3024:
        factor = 2
    else:
        factor = 4
    return factor, (w, h)


# ── Main validation logic ───────────────────────────────────────────────────

def validate(data_dir: str | Path) -> dict:
    """Validate dataset and return structured results.

    Returns dict with keys:
        format, image_count, referenced_count, matched,
        cameras_ok, cameras_size, points3d_ok, points3d_size,
        point_count, warnings, errors, data_factor, resolution, status
    """
    data_dir = Path(data_dir)
    result: dict = {
        "format": None,
        "image_count": 0,
        "referenced_count": 0,
        "matched": False,
        "cameras_ok": None,
        "cameras_size": None,
        "points3d_ok": None,
        "points3d_size": None,
        "point_count": None,
        "warnings": [],
        "errors": [],
        "data_factor": 1,
        "resolution": None,
        "status": "FAIL",
    }

    # ── Basic existence checks ───────────────────────────────────────────
    if not data_dir.is_dir():
        result["errors"].append(f"Directory does not exist: {data_dir}")
        return result

    images_dir = data_dir / "images"
    if not images_dir.is_dir():
        result["errors"].append("Missing images/ directory")
        return result

    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    result["image_count"] = len(image_files)

    if len(image_files) == 0:
        result["errors"].append("No images found in images/")
        return result

    # ── Format detection ─────────────────────────────────────────────────
    fmt = _detect_format(data_dir)
    if fmt is None:
        result["errors"].append(
            "Cannot detect format: need sparse/0/*.bin (COLMAP) or transforms.json"
        )
        return result
    result["format"] = fmt

    image_names_on_disk = {p.name for p in image_files}

    # ── COLMAP validation ────────────────────────────────────────────────
    if fmt == "COLMAP":
        sparse = data_dir / "sparse" / "0"

        cameras_bin = sparse / "cameras.bin"
        images_bin = sparse / "images.bin"
        points3d_bin = sparse / "points3D.bin"

        # cameras.bin
        cam_size = cameras_bin.stat().st_size
        result["cameras_size"] = cam_size
        if cam_size == 0:
            result["errors"].append("cameras.bin is empty")
        else:
            result["cameras_ok"] = True

        # images.bin
        img_size = images_bin.stat().st_size
        if img_size == 0:
            result["errors"].append("images.bin is empty")

        # points3D.bin
        pts_size = points3d_bin.stat().st_size
        result["points3d_size"] = pts_size
        if pts_size == 0:
            result["errors"].append("points3D.bin is empty")
        else:
            result["points3d_ok"] = True
            count = _parse_points3d_count(points3d_bin)
            result["point_count"] = count

        # Cross-reference image names from images.bin against disk
        referenced_names = _parse_image_names(images_bin)
        result["referenced_count"] = len(referenced_names)

        missing = [n for n in referenced_names if n not in image_names_on_disk]
        if missing:
            result["errors"].append(
                f"{len(missing)} images referenced in images.bin not found on disk: "
                + ", ".join(missing[:5])
                + ("..." if len(missing) > 5 else "")
            )
        else:
            result["matched"] = True

    # ── transforms.json validation ───────────────────────────────────────
    elif fmt == "transforms.json":
        tf_path = data_dir / "transforms.json"
        try:
            tf = json.loads(tf_path.read_text())
        except (json.JSONDecodeError, OSError) as exc:
            result["errors"].append(f"Invalid transforms.json: {exc}")
            return result

        frames = tf.get("frames", [])
        result["referenced_count"] = len(frames)

        missing = []
        for frame in frames:
            fp = frame.get("file_path", "")
            # Paths in transforms.json are relative to data_dir
            resolved = data_dir / fp
            if not resolved.exists():
                missing.append(fp)

        if missing:
            result["errors"].append(
                f"{len(missing)} frame file_paths not found on disk: "
                + ", ".join(missing[:5])
                + ("..." if len(missing) > 5 else "")
            )
        else:
            result["matched"] = True

    # ── Warnings ─────────────────────────────────────────────────────────
    if result["image_count"] < 80:
        result["warnings"].append(
            f"Only {result['image_count']} images — 80+ recommended for good reconstruction"
        )
    if result["image_count"] > 300:
        result["warnings"].append(
            f"{result['image_count']} images is high — consider --data_factor 4 to speed up training"
        )

    # ── Resolution & data_factor ─────────────────────────────────────────
    factor, res = _recommend_factor(images_dir, image_files)
    result["data_factor"] = factor
    result["resolution"] = res

    # ── Final status ─────────────────────────────────────────────────────
    if not result["errors"]:
        result["status"] = "READY FOR TRAINING"

    return result


# ── Pretty-print summary ────────────────────────────────────────────────────

def _print_summary(r: dict) -> None:
    print()
    print("=== Data Validation ===")
    print(f"Format    : {r['format'] or 'UNKNOWN'}")

    match_mark = "✓" if r["matched"] else "✗"
    print(f"Images    : {r['image_count']} found, {r['referenced_count']} referenced in metadata {match_mark}")

    if r["format"] == "COLMAP":
        if r["cameras_ok"]:
            print(f"Cameras   : cameras.bin ({fmt_size(r['cameras_size'])}) ✓")
        else:
            print("Cameras   : cameras.bin ✗")

        if r["points3d_ok"]:
            pt_str = f"{r['point_count']:,} sparse points" if r["point_count"] is not None else "count unknown"
            print(f"Points3D  : points3D.bin ({fmt_size(r['points3d_size'])}) — {pt_str} ✓")
        else:
            print("Points3D  : points3D.bin ✗")

    warnings = r["warnings"]
    print(f"Warnings  : {'; '.join(warnings) if warnings else 'None'}")

    if r["resolution"]:
        w, h = r["resolution"]
        print(f"Recommendation: --data_factor {r['data_factor']} (images are {w}x{h})")
    else:
        print(f"Recommendation: --data_factor {r['data_factor']}")

    errors = r["errors"]
    if errors:
        for e in errors:
            print(f"ERROR     : {e}")

    status_mark = "✓" if r["status"] == "READY FOR TRAINING" else "✗"
    print(f"Status    : {r['status']} {status_mark}")
    print()


# ── CLI entry point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate Polycam export for gsplat training"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to the dataset directory (COLMAP or transforms.json)"
    )
    args = parser.parse_args()

    result = validate(args.data_dir)
    _print_summary(result)

    sys.exit(0 if result["status"] == "READY FOR TRAINING" else 1)


if __name__ == "__main__":
    main()
