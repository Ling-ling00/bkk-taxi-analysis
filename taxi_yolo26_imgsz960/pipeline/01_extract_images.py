"""Step 1: extract every camera folder from the CCTV zip.

Re-runnable: files that already exist with the right size are skipped, writes are atomic
(tmp file + rename), and --max-seconds lets you stop and resume later.
"""
from __future__ import annotations

import time
import zipfile
from collections import Counter
from pathlib import Path

from common import get_args, load_config, nfc, setup_logging, write_json


def find_zip(cfg) -> Path:
    z = cfg["paths"]["zip"]
    if z and z.exists():
        return z
    here = Path(cfg["_config_path"]).parent
    for d in [here, *here.parents][:4]:
        hits = sorted(d.glob("*cctv_images*.zip"))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"zip not found: {z} (and no *cctv_images*.zip nearby)")


def member_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if not info.flag_bits & 0x800:  # no UTF-8 flag: zipfile decoded as cp437, try to recover UTF-8
        try:
            name = name.encode("cp437").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return nfc(name.replace("\\", "/"))


def main():
    args = get_args(__doc__, lambda p: (
        p.add_argument("--cameras", nargs="*", help="only these camera ids"),
        p.add_argument("--max-seconds", type=float, default=0, help="stop after N seconds (0 = no limit)"),
        p.add_argument("--force", action="store_true", help="overwrite existing files"),
    ))
    cfg = load_config(args.config)
    log = setup_logging(cfg, "01_extract")
    out_root = cfg["paths"]["images_dir"]
    zpath = find_zip(cfg)
    log.info("zip: %s -> %s", zpath, out_root)
    t0 = time.time()
    stats, per_cam, failed = Counter(), Counter(), []
    wanted = set(args.cameras or [])
    timed_out = False
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = [p for p in member_name(info).split("/") if p]
            if len(parts) < 2 or not parts[-2].isdigit() or not parts[-1].lower().endswith((".jpg", ".jpeg", ".png")):
                stats["ignored"] += 1
                continue
            cam, fname = parts[-2], parts[-1]
            if wanted and cam not in wanted:
                continue
            per_cam[cam] += 1
            dst = out_root / cam / fname
            if dst.exists() and dst.stat().st_size == info.file_size and not args.force:
                stats["skipped"] += 1
                continue
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                timed_out = True
                break
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".part")
            try:
                with zf.open(info) as src, open(tmp, "wb") as f:  # CRC is checked while reading
                    while chunk := src.read(1 << 20):
                        f.write(chunk)
                tmp.replace(dst)
                stats["written"] += 1
            except Exception as e:  # corrupt member: record and continue
                failed.append({"member": info.filename, "error": repr(e)})
                stats["failed"] += 1
                try:
                    tmp.unlink()
                except OSError:
                    pass
            if stats["written"] and stats["written"] % 2000 == 0:
                log.info("written %d (%.0fs)", stats["written"], time.time() - t0)

    on_disk = {c: sum(1 for p in (out_root / c).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
               for c in sorted(per_cam, key=int)}
    incomplete = {c: [on_disk[c], per_cam[c]] for c in on_disk if on_disk[c] < per_cam[c]}
    report = {
        "zip": str(zpath), "seconds": round(time.time() - t0, 1), "timed_out": timed_out,
        "stats": dict(stats), "cameras_in_zip": len(per_cam), "images_in_zip": sum(per_cam.values()),
        "images_on_disk": sum(on_disk.values()), "incomplete_cameras": incomplete, "failed": failed,
    }
    write_json(cfg["paths"]["reports"] / "extract_report.json", report)
    log.info("done: %s | cameras=%d on_disk=%d/%d%s", dict(stats), len(per_cam), report["images_on_disk"],
             report["images_in_zip"], " (TIMED OUT - run again to continue)" if timed_out else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
