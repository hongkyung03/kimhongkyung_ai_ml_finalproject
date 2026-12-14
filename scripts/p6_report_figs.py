"""
p6: 보고서용 그림 (results/report_figs/)

  python scripts/p6_report_figs.py

  r1_trim.png        정지 구간 자르기 규칙 (클래스별 정면 영상의 움직임 에너지 + 임계값 + 동작 구간)
  r2_progress.png    실험 단계별 성능 (각도 분할, 6 seeds, 점 = seed, 막대 = 평균)
  r3_cm_compare.png  E0 → E1 → E2b 혼동 행렬 (각도 분할, 3 fold 합, 창 단위, 마지막 epoch)
  r4_demo_*.png      데모 영상 캡처 (성공 / 실패 장면)
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trim_utils import active_range          # noqa: E402
from p2_create_dataset import load_raw_keypoints  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "report_figs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False,
})
CLS_COLOR = {"pitch": "#257de0", "bat": "#f47230", "catch": "#00b894"}
CLS_KO = {"pitch": "투구", "bat": "타격", "catch": "포구"}
INK, MUTED, GRID, ACCENT = "#191919", "#666666", "#e6e6e6", "#006CB8"


def fig_trim():
    vids = [("pitch", "pitcher_front"), ("bat", "batter_front"), ("catch", "catcher_front")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), sharey=False)
    for ax, (cls, stem) in zip(axes, vids):
        m = load_raw_keypoints(ROOT / "data" / "raw_keypoints" / cls / f"{stem}.npz")
        s, e, info = active_range(m)
        en, thr = info["energy"] * 100, info["thr"] * 100        # cm/frame
        t = np.arange(len(en)) / 30
        ax.axvspan(s / 30, e / 30, color=CLS_COLOR[cls], alpha=0.12, lw=0)
        ax.plot(t, en, color=CLS_COLOR[cls], lw=2)
        ax.axhline(thr, color=MUTED, lw=1, ls="--")
        ax.text(t[2], thr, "임계값", va="bottom", ha="left", color=MUTED, fontsize=10,
                bbox=dict(fc="white", ec="none", pad=1))
        ax.set_title(f"{CLS_KO[cls]} · {stem}", fontsize=12, color=INK)
        ax.set_xlabel("시간 (s)")
        ax.grid(axis="y", color=GRID)
        kept = (e - s) / len(en)
        ax.text(0.02, 0.95, f"남긴 구간 {kept:.0%}", transform=ax.transAxes,
                va="top", fontsize=10, color=INK)
    axes[0].set_ylabel("움직임 에너지 (cm/frame)")
    fig.tight_layout()
    fig.savefig(OUT / "r1_trim.png", dpi=200)
    plt.close(fig)


def fig_progress():
    df = pd.read_csv(next(RES.glob("seed_compare_exp0v_*")) / "seeds_long.csv")
    print(df.columns.tolist())
    df = df[df["val_view"].astype(str).str.startswith("ALL")]
    exps = ["exp0v_baseline", "exp1v_trim", "exp2a_yaw", "exp2b_inv", "exp3_augyaw"]
    names = ["E0\n기본", "E1\n자르기", "E2a\n방향정렬", "E2b\n불변특징", "E3\n회전증강"]
    metrics = [("window_acc_last", "창 정확도"), ("window_acc_last_active", "동작 구간 창 정확도"),
               ("video_acc_last", "영상 정확도")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (col, title) in zip(axes, metrics):
        for i, ex in enumerate(exps):
            v = df.loc[df["exp"] == ex, col].to_numpy(float)
            c = ACCENT if ex == "exp2b_inv" else "#9aa5b1"
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=c, zorder=3,
                       edgecolor="white", lw=0.8)
            ax.hlines(v.mean(), i - 0.28, i + 0.28, color=INK if ex != "exp2b_inv" else ACCENT, lw=2.5)
            ax.text(i, v.mean() + 0.045, f"{v.mean():.2f}", ha="center", fontsize=10,
                    color=ACCENT if ex == "exp2b_inv" else INK,
                    fontweight="bold" if ex == "exp2b_inv" else "normal")
        ax.set_xticks(range(len(exps)), names, fontsize=9.5)
        ax.set_title(title, fontsize=12, color=INK)
        ax.set_ylim(0.3, 1.08)
        ax.grid(axis="y", color=GRID)
    axes[0].set_ylabel("각도 분할 검증 (3 fold 합)")
    fig.tight_layout()
    fig.savefig(OUT / "r2_progress.png", dpi=200)
    plt.close(fig)


def fig_cm():
    runs = [("exp0v_baseline", "E0 기본 (창 0.53)"), ("exp1v_trim", "E1 자르기 (창 0.66)"),
            ("exp2b_inv", "E2b 불변 특징 (창 0.87)")]
    labels = ["bat", "catch", "pitch"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    for ax, (ex, title) in zip(axes, runs):
        cm = np.loadtxt(RES / f"{ex}_summary" / "cm_pooled_window_last.csv", delimiter=",")
        rec = cm / cm.sum(1, keepdims=True)
        ax.imshow(rec, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{int(cm[i, j])}\n{rec[i, j]:.0%}", ha="center", va="center",
                        fontsize=11, color="white" if rec[i, j] > 0.55 else INK)
        ko = [CLS_KO[c] for c in labels]
        ax.set_xticks(range(3), ko)
        ax.set_yticks(range(3), ko)
        ax.set_xlabel("예측")
        ax.set_title(title, fontsize=12, color=ACCENT if ex == "exp2b_inv" else INK)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("정답")
    fig.tight_layout()
    fig.savefig(OUT / "r3_cm_compare.png", dpi=200)
    plt.close(fig)


def fig_demo():
    path = ROOT / "data" / "output" / "demo_final_e2b.mp4"
    cap = cv2.VideoCapture(str(path))
    for name, sec in [("r4_demo_wrong", 28.0), ("r4_demo_card", 33.8), ("r4_demo_ok", 120.0)]:
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, frame = cap.read()
        if ok:
            cv2.imencode(".png", frame)[1].tofile(str(OUT / f"{name}.png"))   # imwrite는 한글 경로 실패
    cap.release()


if __name__ == "__main__":
    fig_trim()
    fig_progress()
    fig_cm()
    fig_demo()
    print("saved to", OUT)
