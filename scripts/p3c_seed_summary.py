"""
p3c: 여러 시드로 돌린 각도 분할 결과를 실험끼리 비교 (평균 ± 표준편차)

영상이 적어 시드(초기값·셔플 순서)만 바꿔도 숫자가 흔들리므로,
'바꾼 것' 때문인 차이인지 시드 운인지 구분하려고 사용.

전제: p3b 요약이 results/<prefix>_summary (seed 42), results/<prefix>_s<k>_summary 로 있음
  python scripts/p3c_seed_summary.py --prefixes exp0v_baseline exp1v_trim --seeds 0 1 2 3 4

출력 results/seed_compare_<prefix들>/
  seeds_long.csv     실험 × 시드 × 각도(+ALL) 별 지표
  seeds_mean.csv     실험 × 각도 별 평균, 표준편차
  seeds_compare.png  주요 지표 시드별 점 + 평균
"""
from pathlib import Path
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT / "results"
METRICS = ["window_acc_last", "window_acc_last_active", "video_acc_last",
           "recall_bat_last", "recall_catch_last", "recall_pitch_last"]
COLORS = ["#8a8a8a", "#257de0", "#f47230", "#00b894"]   # 1번째(기준) 회색, 이후 범주색 순서


def read_summary(d):
    with open(d / "per_view.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", nargs="+", default=["exp0v_baseline", "exp1v_trim"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    out = RESULT_DIR / ("seed_compare_" + "_vs_".join(args.prefixes))
    out.mkdir(parents=True, exist_ok=True)

    long = []
    for p in args.prefixes:
        runs = [(42, RESULT_DIR / f"{p}_summary")] + \
               [(s, RESULT_DIR / f"{p}_s{s}_summary") for s in args.seeds]
        for seed, d in runs:
            if not d.exists():
                raise FileNotFoundError(d)
            for r in read_summary(d):
                long.append({"exp": p, "seed": seed, "val_view": r["val_view"],
                             **{m: float(r[m]) for m in METRICS if m in r and r[m] != ""}})

    with open(out / "seeds_long.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["exp", "seed", "val_view"] + METRICS)
        w.writeheader()
        w.writerows(long)

    views = list(dict.fromkeys(r["val_view"] for r in long))
    mean_rows = []
    for p in args.prefixes:
        for v in views:
            sel = [r for r in long if r["exp"] == p and r["val_view"] == v]
            row = {"exp": p, "val_view": v, "n_seeds": len(sel)}
            for m in METRICS:
                vals = np.array([r[m] for r in sel if m in r])
                row[f"{m}_mean"] = round(float(vals.mean()), 3)
                row[f"{m}_std"] = round(float(vals.std(ddof=1)), 3)
            mean_rows.append(row)
    with open(out / "seeds_mean.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mean_rows[0]))
        w.writeheader()
        w.writerows(mean_rows)

    # ---- 그림: 지표마다 패널, x = 실험, 점 = 시드, 가로선 = 평균 (pooled 'ALL' 행)
    fig, axes = plt.subplots(1, len(METRICS), figsize=(2.3 * len(METRICS), 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, METRICS):
        for i, p in enumerate(args.prefixes):
            vals = np.array([r[m] for r in long if r["exp"] == p and r["val_view"].startswith("ALL")])
            x = i + rng.uniform(-0.12, 0.12, len(vals))
            ax.scatter(x, vals, s=30, color=COLORS[i % len(COLORS)], edgecolors="white",
                       linewidths=1, zorder=3)
            ax.plot([i - 0.25, i + 0.25], [vals.mean()] * 2, color="#191919", lw=2, zorder=4)
            ax.text(i + 0.28, vals.mean(), f"{vals.mean():.2f}", va="center", fontsize=8,
                    color="#191919")
        ax.set_xticks(range(len(args.prefixes)), args.prefixes, rotation=20, fontsize=8)
        ax.set_xlim(-0.5, len(args.prefixes) - 0.2)
        ax.set_title(m.replace("_last", "").replace("_", " "), fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("leave-one-view-out, pooled\n(last epoch)")
    fig.suptitle(f"{len(args.seeds) + 1} seeds per experiment: dots = seeds, bar = mean",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "seeds_compare.png", dpi=150)
    plt.close(fig)

    hdr = ["exp", "val_view"] + [f"{m}" for m in METRICS]
    print(" | ".join(hdr))
    for r in mean_rows:
        print(" | ".join([r["exp"], r["val_view"]] +
                         [f"{r[m + '_mean']:.2f}±{r[m + '_std']:.2f}" for m in METRICS]))
    print("Saved →", out)


if __name__ == "__main__":
    main()
