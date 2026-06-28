"""Print local Isaac Lab runtime diagnostics."""

from __future__ import annotations

import os
import sys


def main() -> int:
    print(f"python={sys.version.split()[0]}")
    print(f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}")

    try:
        import torch

        print(f"torch={torch.__version__}")
        print(f"torch.cuda.is_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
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

    print("host fixes if Isaac startup still fails:")
    print("  sudo sysctl fs.inotify.max_user_watches=1048576")
    print("  sudo sysctl fs.inotify.max_user_instances=1024")
    print("CUDA must be true before real G1 locomotion is expected to work.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
