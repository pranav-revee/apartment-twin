"""Post-training export utility — find best PLY checkpoint and prepare for upload."""

import argparse
import re
import shutil
import sys
from datetime import date
from pathlib import Path

try:
    from src.utils import fmt_size
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from utils import fmt_size


def _find_best_ply(result_dir: Path) -> Path | None:
    """Find the PLY checkpoint with the highest iteration number."""
    plys = list(result_dir.rglob("*.ply"))
    if not plys:
        return None

    def _iter_num(p: Path) -> int:
        # Extract numbers from path components (e.g. "ckpt_30000" or directory names)
        nums = re.findall(r"(\d+)", str(p))
        return max(int(n) for n in nums) if nums else 0

    return max(plys, key=_iter_num)


def _gaussian_count(ply_path: Path) -> int | None:
    try:
        from plyfile import PlyData
        data = PlyData.read(str(ply_path))
        return data["vertex"].count
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="Export best PLY checkpoint for SuperSplat")
    parser.add_argument("--result_dir", required=True, help="gsplat output directory")
    parser.add_argument("--output_dir", default=None, help="Export destination (default: same as result_dir)")
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    output_dir = Path(args.output_dir) if args.output_dir else result_dir

    if not result_dir.is_dir():
        print(f"ERROR: result_dir does not exist: {result_dir}")
        sys.exit(1)

    best = _find_best_ply(result_dir)
    if best is None:
        print("ERROR: No PLY files found in", result_dir)
        sys.exit(1)

    # Copy to clean name
    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = f"apartment_twin_{date.today().isoformat()}.ply"
    out_path = output_dir / out_name
    shutil.copy2(best, out_path)

    size = fmt_size(out_path.stat().st_size)
    gc = _gaussian_count(out_path)
    gc_str = f"{gc:,}" if gc else "unknown"

    print()
    print("=== Export Complete ===")
    print(f"Final PLY     : {out_path}")
    print(f"Size          : {size} (compress to ~{fmt_size(out_path.stat().st_size / 10)} with SuperSplat's SPZ export)")
    print(f"Gaussians     : {gc_str}")
    print()
    print("Upload steps:")
    print("1. Download the PLY from Google Drive to your laptop")
    print("2. Go to https://superspl.at/editor")
    print("3. Drag and drop the PLY file")
    print("4. Use the brush tool to remove any floating artifacts near windows")
    print("5. File → Create Flythrough → add 4-5 camera keyframes")
    print("6. File → Publish → copy the share URL")
    print('7. Paste URL into README.md under the "Live Demo" section')
    print()

    # Generate README snippet
    readme_snippet = f"""### Live Demo

[![3D Apartment Tour](assets/preview.png)](https://superspl.at/YOUR_SCENE_ID)

> {gc_str} gaussians · trained with gsplat MCMC · captured with Polycam
"""
    print("--- README.md snippet ---")
    print(readme_snippet)


if __name__ == "__main__":
    main()
