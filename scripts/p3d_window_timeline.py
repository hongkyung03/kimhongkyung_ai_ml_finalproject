"""
p3d: 각도 분할 검증 영상의 창별 예측을 시간 순으로 그림 → '언제' 틀리는지

  python scripts/p3d_window_timeline.py --prefix exp1v_trim
  python scripts/p3d_window_timeline.py --prefix exp0v_baseline exp1v_trim   # 위아래 비교

입력: results/<prefix>_<view>/val_window_preds_last.npz (p3, 마지막 epoch)
      data/dataset_view_<view>[_trim]/videos.json (p2, 동작 구간)
출력: results/timeline_<prefix들>.png
  칸 하나 = 30프레임 창 (stride 15), 색 = 예측 클래스, 흐린 칸 = 정지 구간 창, × = 틀림
"""
from pathlib import Path
import argparse
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
VIEWS = ["front", "left", "right"]
CLASS_COLOR = {"pitch": "#257de0", "bat": "#f47230", "catch": "#00b894"}
ORDER = ["pitch", "bat", "catch"]


def dataset_dir(prefix, view):
    trim = ROOT / "data" / f"dataset_view_{view}_trim"
    plain = ROOT / "data" / f"dataset_view_{view}"
    # 창 경계·동작 구간은 val 쪽이므로 두 폴더가 같음. 있는 쪽 사용
    return trim if ("trim" in prefix and trim.exists()) else plain


def collect(prefix):
    rows = []
    for v in VIEWS:
        d = np.load(RESULT_DIR / f"{prefix}_{v}" / "val_window_preds_last.npz")
        names = json.loads((RESULT_DIR / f"{prefix}_{v}" / "labels.json").read_text(encoding="utf-8"))
        vids = {x["id"]: x for x in json.loads(
            (dataset_dir(prefix, v) / "videos.json").read_text(encoding="utf-8"))}
        for g in np.unique(d["g"]):
            m = d["g"] == g
            rows.append(dict(name=vids[g]["name"], cls=vids[g]["class"],
                             pred=[names[i] for i in d["probs"][m].argmax(1)],
                             conf=d["probs"][m].max(1), active=d["active"][m]))
    rows.sort(key=lambda r: (ORDER.index(r["cls"]), r["name"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", nargs="+", default=["exp0v_baseline", "exp1v_trim"])
    args = ap.parse_args()

    data = [collect(p) for p in args.prefix]
    n = len(data[0])
    W = max(len(r["pred"]) for rows in data for r in rows)
    fig, axes = plt.subplots(len(data), 1, figsize=(9, 0.38 * n * len(data) + 1.2), squeeze=False)
    for ax, p, rows in zip(axes[:, 0], args.prefix, data):
        for i, r in enumerate(rows):
            y = n - 1 - i
            for j, (pc, a) in enumerate(zip(r["pred"], r["active"])):
                ax.add_patch(Rectangle((j, y + 0.1), 0.92, 0.8, color=CLASS_COLOR[pc],
                                       alpha=1.0 if a else 0.35, lw=0))
                if pc != r["cls"]:
                    ax.text(j + 0.46, y + 0.5, "×", ha="center", va="center", fontsize=9,
                            color="#191919")
            acc = np.mean([pc == r["cls"] for pc in r["pred"]])
            ax.text(W + 0.3, y + 0.5, f"{acc:.0%}", va="center", fontsize=8, color="#666666")
        ax.set_yticks([n - 1 - i + 0.5 for i in range(n)],
                      [f"{r['name']} (true: {r['cls']})" for r in rows], fontsize=8)
        ax.set_xlim(0, W + 1.5)
        ax.set_ylim(0, n)
        ax.set_xlabel("window index (30 frames, stride 15 ≈ 0.5 s)", fontsize=8)
        ax.set_title(f"{p}: val predictions per window (last epoch, held-out view)", fontsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [Patch(color=CLASS_COLOR[c], label=f"pred {c}") for c in ORDER]
    handles += [Patch(color="#999999", alpha=0.35, label="idle-segment window (faded)"),
                Patch(color="white", label="× = wrong")]
    axes[0, 0].legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=5,
                      frameon=False, fontsize=8)
    fig.tight_layout()
    out = RESULT_DIR / f"timeline_{'_vs_'.join(args.prefix)}.png"
    fig.savefig(out, dpi=150)
    print("Saved →", out)


if __name__ == "__main__":
    main()
