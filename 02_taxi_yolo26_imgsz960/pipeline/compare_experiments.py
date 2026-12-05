"""Compare every experiment in train/: training settings, best epoch, val/test metrics,
per-camera test scores and prediction totals. Writes train/comparison.csv and .md."""
from __future__ import annotations

import pandas as pd

from common import get_args, load_config, read_json


def main():
    args = get_args(__doc__)
    cfg = load_config(args.config)
    root = cfg["paths"]["train_dir"]
    preds = cfg["paths"]["work_dir"] / "predictions"
    rows, cams = [], []
    for d in sorted(p for p in root.glob("*") if p.is_dir()):
        tr = read_json(d / "train_summary.json") or {}
        ev = read_json(d / "eval" / "metrics.json") or {}
        if not tr and not ev:
            continue
        tc = tr.get("train_config", {})
        row = {"experiment": d.name, "imgsz": ev.get("imgsz", tc.get("imgsz")), "batch": tc.get("batch"),
               "epochs": tc.get("epochs"), "best_epoch": tr.get("best_epoch"), "train_min": tr.get("minutes"),
               "extra": tc.get("extra") or ""}
        for split in ("val", "test"):
            for k, v in (ev.get(split) or {}).items():
                row[f"{split}_{k}"] = round(v, 4)
        at = ev.get("test_at_conf") or {}
        row.update({"conf": round(ev["conf"], 3) if "conf" in ev else None,
                    "test_F1@conf": round(at.get("f1", float("nan")), 4),
                    "test_countMAE": round(at.get("count_MAE_per_image", float("nan")), 4)})
        s = preds / d.name / "summary_per_camera.csv"
        if s.exists():
            sp = pd.read_csv(s)
            row.update({"pred_cameras": len(sp), "pred_taxis": int(sp.taxis.sum())})
        rows.append(row)
        pc = d / "eval" / "per_camera_test.csv"
        if pc.exists():
            c = pd.read_csv(pc, dtype={"camera": str})
            cams.append(c[["camera", "mAP50-95", "F1@conf"]].assign(experiment=d.name))
    if not rows:
        print("no finished experiments yet")
        return 0
    df = pd.DataFrame(rows).sort_values("test_mAP50-95", ascending=False, na_position="last")
    df.to_csv(root / "comparison.csv", index=False)
    md = ["# Experiment comparison (sorted by test mAP50-95)", "", "```", df.T.to_string(header=False), "```"]
    if cams:
        c = pd.concat(cams).pivot_table(index="camera", columns="experiment", values=["mAP50-95", "F1@conf"]).round(3)
        c.to_csv(root / "comparison_per_camera.csv")
        md += ["", "## Test per camera", "```", c.to_string(), "```"]
    (root / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
