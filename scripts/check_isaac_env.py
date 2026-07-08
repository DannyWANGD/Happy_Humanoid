"""Print local Isaac Lab runtime diagnostics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print local Isaac Lab runtime diagnostics.")
    parser.add_argument(
        "--strict-cuda",
        action="store_true",
        help="Return a non-zero exit code when torch.cuda.is_available() is false.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(f"python={sys.version.split()[0]}")
    print(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}")

    device_nodes = ["/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia-uvm"]
    for node in device_nodes:
        path = Path(node)
        print(f"{node}={'present' if path.exists() else 'missing'}")

    cuda_ok = False
    try:
        import torch

        print(f"torch={torch.__version__}")
        cuda_ok = bool(torch.cuda.is_available())
        print(f"torch.cuda.is_available={cuda_ok}")
        print(f"torch.cuda.device_count={torch.cuda.device_count()}")
        if cuda_ok:
            print(f"torch.cuda.device={torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch import failed: {exc}")

    try:
        import isaaclab  # noqa: F401

        print("import isaaclab=ok")
    except Exception as exc:
        print(f"import isaaclab=failed: {exc}")

    try:
        import isaacsim  # noqa: F401

        print("import isaacsim=ok")
    except Exception as exc:
        print(f"import isaacsim=failed: {exc}")

    try:
        result = subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True, timeout=10)
        first_line = result.stdout.splitlines()[0] if result.stdout else result.stderr.splitlines()[0]
        print(f"nvidia-smi exit={result.returncode} {first_line}")
    except Exception as exc:
        print(f"nvidia-smi failed: {exc}")

    try:
        modprobe = Path("/usr/bin/nvidia-modprobe")
        if modprobe.exists():
            stat = modprobe.stat()
            print(f"nvidia-modprobe mode={oct(stat.st_mode & 0o7777)} uid={stat.st_uid} gid={stat.st_gid}")
    except Exception as exc:
        print(f"nvidia-modprobe stat failed: {exc}")

    print("optional host checks if Isaac startup still fails:")
    print("  Run these only when normal terminal diagnostics also point to them.")
    print("  sudo nvidia-modprobe -u -c=0")
    print("  sudo sysctl fs.inotify.max_user_watches=1048576")
    print("  sudo sysctl fs.inotify.max_user_instances=1024")
    if cuda_ok:
        print("CUDA check=ok: real Isaac G1 mode may start.")
    else:
        print("CUDA check=failed in this Python environment.")
        print("If nvidia-smi works in your normal terminal, do not change the driver first.")
        print("Rerun from the project terminal/env_isaaclab path and check conda/LD_LIBRARY_PATH/Isaac startup.")
        print("Real Isaac scripts guarded by scripts/require_isaac_cuda.sh may refuse to start until this environment reports CUDA=true.")
    if args.strict_cuda and not cuda_ok:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
