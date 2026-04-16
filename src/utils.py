"""apartment-twin utilities — timer, GPU info, Drive paths, file sizes."""

import time
from contextlib import contextmanager
from pathlib import Path


# ── Timer context manager ────────────────────────────────────────────────────

@contextmanager
def timer(label=""):
    start = time.time()
    yield
    elapsed = time.time() - start
    tag = f" [{label}]" if label else ""
    print(f"⏱{tag} {elapsed:.1f}s")


# ── GPU info ─────────────────────────────────────────────────────────────────

def gpu_info():
    """Return dict with gpu_name, vram_gb, cuda_version. Returns None values if no GPU."""
    try:
        import torch
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        cuda = torch.version.cuda
        return {"gpu_name": name, "vram_gb": round(vram_gb, 1), "cuda_version": cuda}
    except Exception:
        return {"gpu_name": None, "vram_gb": None, "cuda_version": None}


# ── Drive path resolution ───────────────────────────────────────────────────

def drive_path(*parts):
    """Resolve a path under Google Drive (Colab mount point)."""
    base = Path("/content/drive/MyDrive")
    return base.joinpath(*parts)


# ── Format file sizes ───────────────────────────────────────────────────────

def fmt_size(nbytes):
    """Human-readable file size (e.g. '14.3 MB')."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024:
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.1f} PB"


# ── CLI quick-check ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    info = gpu_info()
    print(f"GPU:  {info['gpu_name'] or 'not available'}")
    print(f"VRAM: {info['vram_gb'] or 'n/a'} GB")
    print(f"CUDA: {info['cuda_version'] or 'n/a'}")
    print(f"Size demo: {fmt_size(15_000_000)}")
