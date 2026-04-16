"""Wrapper around gsplat simple_trainer.py for apartment-twin training."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "indoor_mcmc.yaml"
TRAINER_SCRIPT = PROJECT_ROOT / "gsplat" / "examples" / "simple_trainer.py"


def _load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _check_prerequisites(cfg: dict, result_dir: str):
    # gsplat availability
    if not TRAINER_SCRIPT.exists():
        print("ERROR: gsplat trainer not found at", TRAINER_SCRIPT)
        print("Install with:")
        print("  cd", PROJECT_ROOT)
        print("  git clone https://github.com/nerfstudio-project/gsplat.git")
        print("  pip install -e gsplat/")
        sys.exit(1)

    # CUDA check
    try:
        import torch
        if not torch.cuda.is_available():
            print("WARNING: CUDA not available — training will be extremely slow.")
            print("If running in Colab, go to Runtime → Change runtime type → GPU (A100).")
    except ImportError:
        print("WARNING: torch not installed — cannot verify GPU availability.")

    # Drive mount check
    rd = Path(result_dir)
    if str(rd).startswith("/content/drive") and not Path("/content/drive").is_mount():
        print("WARNING: result_dir is on Google Drive but Drive is not mounted.")
        print("Run: from google.colab import drive; drive.mount('/content/drive')")


def _find_ply_checkpoints(result_dir: Path) -> list[Path]:
    """Find all PLY files under result_dir, sorted by iteration number."""
    plys = sorted(result_dir.rglob("*.ply"))
    return plys


def _gaussian_count(ply_path: Path) -> int | None:
    try:
        from plyfile import PlyData
        data = PlyData.read(str(ply_path))
        return data["vertex"].count
    except Exception:
        return None


def _print_summary(result_dir: Path, elapsed: float):
    try:
        from src.utils import fmt_size
    except ImportError:
        from utils import fmt_size

    plys = _find_ply_checkpoints(result_dir)

    print()
    print("=== Training Complete ===")
    if not plys:
        print("No PLY checkpoints found in", result_dir)
    else:
        for ply in plys:
            size = fmt_size(ply.stat().st_size)
            gc = _gaussian_count(ply)
            gc_str = f"{gc // 1000}k gaussians" if gc else "unknown"
            # Try to extract step label from path
            label = ply.parent.name if ply.parent != result_dir else ply.stem
            print(f"  {label:14s}: {ply} ({size}, {gc_str})")

    mins, secs = divmod(int(elapsed), 60)
    print(f"Training time  : {mins}m {secs:02d}s")
    print()
    print("Next step: Upload final PLY to https://superspl.at/editor")
    print()


def main():
    parser = argparse.ArgumentParser(description="Train gsplat on apartment scan")
    parser.add_argument("--data_dir", required=True, help="Path to dataset (COLMAP format)")
    parser.add_argument("--result_dir", required=True, help="Output directory for checkpoints")
    parser.add_argument("--config", type=str, default=None, help="Override config YAML path")
    parser.add_argument("--preview", action="store_true", help="Quick preview (7k steps instead of 30k)")
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    cfg = _load_config(config_path)
    train_cfg = cfg["training"]
    quality_cfg = cfg.get("quality", {})

    # Validate data first
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    try:
        from src.validate_data import validate
    except ImportError:
        from validate_data import validate
    result = validate(args.data_dir)
    if result["status"] != "READY FOR TRAINING":
        print("ERROR: Data validation failed. Fix errors above before training.")
        sys.exit(1)
    print("Data validation passed ✓")

    _check_prerequisites(cfg, args.result_dir)

    # Build subprocess command
    max_steps = 7000 if args.preview else train_cfg["max_steps"]

    cmd = [
        sys.executable, str(TRAINER_SCRIPT),
        "--strategy", "mcmc",
        "--data_dir", args.data_dir,
        "--result_dir", args.result_dir,
        "--data_factor", str(train_cfg["data_factor"]),
        "--disable_viewer",
        "--max_steps", str(max_steps),
        "--cap_max", str(train_cfg["cap_max"]),
        "--eval_steps", str(quality_cfg.get("eval_steps", -1)),
    ]

    if train_cfg.get("use_bilateral_grid"):
        cmd.append("--use_bilateral_grid")

    try:
        from src.utils import gpu_info, timer
    except ImportError:
        from utils import gpu_info, timer
    info = gpu_info()
    if info["gpu_name"]:
        print(f"GPU: {info['gpu_name']} ({info['vram_gb']} GB, CUDA {info['cuda_version']})")

    mode = "preview (7k steps)" if args.preview else f"full ({max_steps} steps)"
    print(f"Starting training — {mode}")
    print(f"Command: {' '.join(cmd)}")
    print()

    # Run training with real-time output
    start = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
    elapsed = time.time() - start

    if proc.returncode != 0:
        print(f"\nERROR: Training exited with code {proc.returncode}")
        sys.exit(proc.returncode)

    _print_summary(Path(args.result_dir), elapsed)


if __name__ == "__main__":
    main()
