"""
p3b: 각도 분할(leave-one-view-out) 3회 학습 결과를 합쳐서 요약

전제: 각 각도마다 p2 → p3 를 돌려 둠 (exp 이름 = <prefix>_<view>)
  python scripts/p2_create_dataset.py --val_view front
  python scripts/p3_train_mlp.py --exp exp0v_baseline_front --dataset dataset_view_front
  ... (left, right 동일)
  python scripts/p3b_view_split_summary.py --prefix exp0v_baseline

출력 results/<prefix>_summary/
  per_view.csv                각도(=val로 뺀 각도)별 창/영상 정확도, best·last epoch
  confusion_pooled_last.png   3개 fold의 val 혼동 행렬 합 (마지막 epoch, 창 단위)
  confusion_pooled_best.png   같은 것, val 기준 best epoch
  confusion_pooled_last_active.png  마지막 epoch, 동작 구간 창만 (p2가 a_val.npy를 만든 경우)
  → 9개 영상 모두가 정확히 한 번씩 '처음 보는 각도'로 평가된 결과
"""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
VIEWS = ["front", "left", "right"]


def load_cm(d, kind):
    return np.loadtxt(d / f"cm_val_{kind}.csv", delimiter=",", dtype=int, ndmin=2)


def acc(cm):
    return np.trace(cm) / cm.sum() if cm.sum() else float("nan")


def plot_cm(cm, names, title, path):
    rowpct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(rowpct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n({rowpct[i, j]:.0%})", ha="center", va="center",
                    fontsize=9, color="white" if rowpct[i, j] > 0.5 else "#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="exp0v_baseline")
    parser.add_argument("--folds", nargs="+", default=VIEWS,
                        help="fold 이름 = exp 이름 끝부분 (각도 분할: front left right, 세션 분할: session1 session2)")
    args = parser.parse_args()

    out = RESULT_DIR / f"{args.prefix}_summary"
    out.mkdir(parents=True, exist_ok=True)

    rows, pooled = [], {}
    names = None
    for v in args.folds:
        d = RESULT_DIR / f"{args.prefix}_{v}"
        if not d.exists():
            raise FileNotFoundError(f"{d} 없음 — 먼저 p2, p3 --exp {args.prefix}_{v}")
        names = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        row = {"val_view": v}
        sels = ["best", "last"] + (["last_active"] if (d / "cm_val_window_last_active.csv").exists()
                                   else [])
        for sel in sels:
            for unit in ["window", "video"]:
                cm = load_cm(d, f"{unit}_{sel}")
                row[f"{unit}_acc_{sel}"] = round(float(acc(cm)), 3)
                pooled[(unit, sel)] = pooled.get((unit, sel), 0) + cm
        # 클래스별 (마지막 epoch, 창 단위) 재현율: 어떤 클래스가 이 각도에서 무너지는지
        for sel in [s for s in sels if s.startswith("last")]:
            cm = load_cm(d, f"window_{sel}")
            for i, n in enumerate(names):
                row[f"recall_{n}_{sel}"] = round(float(cm[i, i] / max(cm[i].sum(), 1)), 3)
        rows.append(row)

    total = {"val_view": "ALL (pooled)"}
    for (unit, sel), cm in pooled.items():
        total[f"{unit}_acc_{sel}"] = round(float(acc(cm)), 3)
    for sel in sorted({s for _, s in pooled if s.startswith("last")}):
        cm = pooled[("window", sel)]
        for i, n in enumerate(names):
            total[f"recall_{n}_{sel}"] = round(float(cm[i, i] / max(cm[i].sum(), 1)), 3)
    rows.append(total)

    with open(out / "per_view.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for sel in sorted({s for _, s in pooled}):
        cm = pooled[("window", sel)]
        plot_cm(cm, names, f"{args.prefix}: leave-one-view-out, pooled\n"
                f"(val window, {sel} epoch)  acc {acc(cm):.2f}",
                out / f"confusion_pooled_{sel}.png")
        np.savetxt(out / f"cm_pooled_window_{sel}.csv", cm, fmt="%d", delimiter=",")

    keys = list(rows[0])
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(str(r.get(k, "")) for k in keys))
    print("Pooled confusion (window, last epoch) rows=true, cols=pred", names)
    print(pooled[("window", "last")])
    print("Saved →", out)


if __name__ == "__main__":
    main()
