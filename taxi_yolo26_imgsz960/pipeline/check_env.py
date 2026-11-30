"""Import every native library the pipeline needs, one by one, and report which ones fail.

Exit codes: 0 = all OK, 2 = only cv2 blocked (try another opencv build), 1 = something else failed.
"""
import importlib
import sys

MODULES = ["numpy", "PIL", "yaml", "pandas", "matplotlib", "torch", "torchvision", "cv2", "polars", "ultralytics"]
failed = {}
for name in MODULES:
    try:
        m = importlib.import_module(name)
        print(f"OK   {name:12s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001 - report everything
        failed[name] = f"{type(e).__name__}: {e}"
        print(f"FAIL {name:12s} {failed[name]}")

if "torch" not in failed:
    import torch
    ok = torch.cuda.is_available()
    print(f"CUDA available: {ok}" + (f" ({torch.cuda.get_device_name(0)})" if ok else ""))
    if not ok:
        failed["cuda"] = "torch cannot see the GPU"

# ultralytics fails as a consequence of cv2; judge by the root causes
root = {k: v for k, v in failed.items() if not (k == "ultralytics" and "cv2" in failed)}
if not root:
    sys.exit(0)
sys.exit(2 if set(root) == {"cv2"} else 1)
