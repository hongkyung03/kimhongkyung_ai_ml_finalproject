"""
p4b: 테스트셋 평가 요약 — 여러 최종 모델 × 시드, 테스트 그룹별 (다른 장소 / 왼손)

  python scripts/p4b_test_summary.py --exps final_e0 final_e1 final_e2b final_e3 --main final_e2b

입력: checkpoints/<exp>[_s<k>].pth (p3 --ckpt last), data/test_keypoints/<class>/*.npz (p1)
      예측은 p4와 같은 방식: 30프레임 창(stride 15)마다 확률, 영상 결과 = 창 확률 평균
그룹: 파일명에 'lefthand' → test_lefty (학습에 없는 왼손 동작, 실패 예상), 그 외 → test_place

출력 results/test_summary/
  test_long.csv            모델 × 시드 × 그룹 지표 (영상 정확도, 창 정확도, 동작 구간 창 정확도, 클래스별 재현율)
  test_mean.csv            모델 × 그룹 평균 ± 표준편차
  test_compare.png         모델별 테스트 지표 (점 = 시드)
  confusion_<main>.png     최종 모델의 그룹별 혼동 행렬 (영상 단위, 시드 합산)
  timeline_<main>.png      최종 모델(seed 42)의 테스트 영상별 창 예측 + 확신도
  predictions_<main>.csv   최종 모델(seed 42)의 영상별 예측·확신도
"""
from pathlib import Path
from importlib import import_module
import argparse
import csv
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
p4 = import_module("p4_predict")
from trim_utils import active_range   # noqa: E402

OUT = ROOT / "results" / "test_summary"
GROUPS = ["test_place", "test_lefty"]
GROUP_LABEL = {"test_place": "test · other place", "test_lefty": "test · left-handed"}
CLASS_COLOR = {"pitch": "#257de0", "bat": "#f47230", "catch": "#00b894"}
EXP_COLORS = ["#8a8a8a", "#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def group_of(stem):
    return "test_lefty" if "lefthand" in stem.lower() else "test_place"


def ckpt_name(exp, seed):
    return exp if seed == 42 else f"{exp}_s{seed}"


def run_model(name, device):
    model, ckpt, names = p4.load_model(name, device)
    vids = []
    for cls, path in p4.test_files():
        r = p4.predict_file(path, model, ckpt, device)
        if r is None:
            continue
        s, e, _ = active_range(r["motion"])
        centers = np.array(r["starts"]) + ckpt["seq_len"] // 2
        vids.append(dict(name=path.stem, cls=cls, group=group_of(path.stem), probs=r["probs"],
                         clip=r["clip_prob"], active=(centers >= s) & (centers < e)))
    return vids, names


def metrics(vids, names):
    out = {}
    for g in GROUPS:
        vs = [v for v in vids if v["group"] == g]
        t_vid = np.array([names.index(v["cls"]) for v in vs])
        p_vid = np.array([int(v["clip"].argmax()) for v in vs])
        t_win = np.concatenate([[names.index(v["cls"])] * len(v["probs"]) for v in vs])
        p_win = np.concatenate([v["probs"].argmax(1) for v in vs])
        act = np.concatenate([v["active"] for v in vs])
        m = {"video_acc": float((t_vid == p_vid).mean()), "window_acc": float((t_win == p_win).mean()),
             "window_acc_active": float((t_win[act] == p_win[act]).mean())}
        for i, n in enumerate(names):
            k = t_win == i
            m[f"recall_{n}"] = float((p_win[k] == i).mean())
        m["_cm_video"] = p4.p3.confusion(t_vid, p_vid, len(names))
        m["_cm_window"] = p4.p3.confusion(t_win, p_win, len(names))
        out[g] = m
    return out


def plot_compare(long, exps, out):
    keys = ["video_acc", "window_acc", "window_acc_active"]
    fig, axes = plt.subplots(1, len(GROUPS) * len(keys), figsize=(2.2 * len(GROUPS) * len(keys), 3.6),
                             sharey=True)
    rng = np.random.default_rng(0)
    for gi, g in enumerate(GROUPS):
        for ki, k in enumerate(keys):
            ax = axes[gi * len(keys) + ki]
            for i, e in enumerate(exps):
                vals = np.array([r[k] for r in long if r["exp"] == e and r["group"] == g])
                ax.scatter(i + rng.uniform(-0.12, 0.12, len(vals)), vals, s=26,
                           color=EXP_COLORS[i % len(EXP_COLORS)], edgecolors="white", lw=1, zorder=3)
                ax.plot([i - 0.25, i + 0.25], [vals.mean()] * 2, color=TEXT, lw=2, zorder=4)
                ax.text(i, vals.mean() + 0.035, f"{vals.mean():.2f}", ha="center", fontsize=7.5, color=TEXT)
            ax.set_xticks(range(len(exps)), [e.replace("final_", "") for e in exps], fontsize=8)
            ax.set_xlim(-0.6, len(exps) - 0.4)
            ax.set_title(f"{GROUP_LABEL[g]}\n{k.replace('_', ' ')}", fontsize=8.5,
                         color="#ec4647" if g == "test_lefty" else TEXT)
            ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("test accuracy")
    fig.suptitle("Test set (never used for training or model selection): dots = seeds, bar = mean",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusions(cms, names, title, out):
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(4.4 * len(GROUPS), 4))
    for ax, g in zip(axes, GROUPS):
        cm = cms[g]
        rp = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(rp, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)), names)
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{GROUP_LABEL[g]}  (acc {acc:.2f})", fontsize=9,
                     color="#ec4647" if g == "test_lefty" else TEXT)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cm[i, j]}\n({rp[i, j]:.0%})", ha="center", va="center", fontsize=9,
                        color="white" if rp[i, j] > 0.5 else TEXT)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_timeline(vids, names, exp, out):
    order = ["pitch", "bat", "catch"]
    vids = sorted(vids, key=lambda v: (GROUPS.index(v["group"]), order.index(v["cls"]), v["name"]))
    n = len(vids)
    W = max(len(v["probs"]) for v in vids)
    fig, ax = plt.subplots(figsize=(10, 0.45 * n + 1.4))
    for i, v in enumerate(vids):
        y = n - 1 - i
        for j, (pr, a) in enumerate(zip(v["probs"], v["active"])):
            k = int(pr.argmax())
            ax.add_patch(Rectangle((j, y + 0.08), 0.92, 0.84, color="#f2f2f2", lw=0))
            ax.add_patch(Rectangle((j, y + 0.08), 0.92, 0.84 * pr[k], color=CLASS_COLOR[names[k]],
                                   alpha=1.0 if a else 0.35, lw=0))      # 막대 높이 = 확신도
            if names[k] != v["cls"]:
                ax.text(j + 0.46, y + 0.5, "×", ha="center", va="center", fontsize=9, color=TEXT)
        p = int(v["clip"].argmax())
        ok = names[p] == v["cls"]
        ax.text(W + 0.3, y + 0.5, f"→ {names[p]} {v['clip'][p]:.0%}", va="center", fontsize=8.5,
                color=TEXT if ok else "#ec4647", fontweight="normal" if ok else "bold")
    ax.set_yticks([n - 1 - i + 0.5 for i in range(n)],
                  [f"{v['name']}  (true: {v['cls']})" for v in vids], fontsize=8)
    for lab in ax.get_yticklabels():
        if "lefthand" in lab.get_text():
            lab.set_color("#ec4647")
    nb = sum(v["group"] == "test_lefty" for v in vids)
    ax.axhline(nb, color=TEXT2, lw=0.8, ls="--")
    ax.set_xlim(0, W + 3.2)
    ax.set_ylim(0, n)
    ax.set_xlabel("window index (30 frames, stride 15 ≈ 0.5 s)   ·   bar height = confidence of the "
                  "predicted class   ·   right: video-level result", fontsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(color=CLASS_COLOR[c], label=f"pred {c}") for c in order]
    handles += [Patch(color="#999999", alpha=0.35, label="idle-segment window (faded)"),
                Patch(color="white", label="× = wrong window")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False,
              fontsize=8)
    ax.set_title(f"{exp} on the TEST set (seed 42): upper = other place, lower = left-handed (red)",
                 fontsize=10, pad=26)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", default=["final_e0", "final_e1", "final_e2b", "final_e3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1, 2, 3, 4])
    ap.add_argument("--main", default="final_e2b", help="혼동 행렬·타임라인을 그릴 최종 모델")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    long, cms_main, main_vids, names = [], None, None, None
    for e in args.exps:
        for s in args.seeds:
            vids, names = run_model(ckpt_name(e, s), device)
            ms = metrics(vids, names)
            for g, m in ms.items():
                long.append({"exp": e, "seed": s, "group": g,
                             **{k: round(v, 3) for k, v in m.items() if not k.startswith("_")}})
            if e == args.main:
                cms_main = {g: (cms_main[g] if cms_main else 0) + ms[g]["_cm_video"] for g in GROUPS}
                if s == 42:
                    main_vids = vids

    keys = [k for k in long[0] if k not in ("exp", "seed", "group")]
    with open(OUT / "test_long.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["exp", "seed", "group"] + keys)
        w.writeheader()
        w.writerows(long)
    mean_rows = []
    for e in args.exps:
        for g in GROUPS:
            rs = [r for r in long if r["exp"] == e and r["group"] == g]
            row = {"exp": e, "group": g}
            for k in keys:
                v = np.array([r[k] for r in rs])
                row[k] = f"{v.mean():.2f}±{v.std(ddof=1):.2f}"
            mean_rows.append(row)
    with open(OUT / "test_mean.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["exp", "group"] + keys)
        w.writeheader()
        w.writerows(mean_rows)

    plot_compare(long, args.exps, OUT / "test_compare.png")
    if main_vids is not None:
        plot_confusions(cms_main, names, f"{args.main}: TEST confusion, video level "
                        f"(summed over {len(args.seeds)} seeds)", OUT / f"confusion_{args.main}.png")
        plot_timeline(main_vids, names, args.main, OUT / f"timeline_{args.main}.png")
        with open(OUT / f"predictions_{args.main}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["video", "group", "true", "pred", "confidence", "correct", "window_acc"]
                       + [f"p_{n}" for n in names])
            for v in main_vids:
                p = int(v["clip"].argmax())
                w.writerow([v["name"], v["group"], v["cls"], names[p], f"{v['clip'][p]:.3f}",
                            "O" if names[p] == v["cls"] else "X",
                            f"{(v['probs'].argmax(1) == names.index(v['cls'])).mean():.2f}"]
                           + [f"{x:.3f}" for x in v["clip"]])

    print("exp | group | " + " | ".join(keys))
    for r in mean_rows:
        print(" | ".join([r["exp"], r["group"]] + [r[k] for k in keys]))
    print("Saved →", OUT)


if __name__ == "__main__":
    main()
