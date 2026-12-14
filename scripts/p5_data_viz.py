"""
p5: 데이터셋 분석 시각화 (모델 없이 데이터만으로)

  python scripts/p5_data_viz.py            # 그림 5장 → results/data_viz/
  python scripts/p5_data_viz.py --no-video # 원본 영상 없이 (V1 제외)

영상 그룹 (파일명으로 판단)
  train_day    : 학습·검증 세션 1 (낮)     예) pitcher_front
  train_night  : 학습·검증 세션 2 (밤)     예) pitcher_front2
  test_place   : 테스트, 다른 장소         예) pitcher_front_otherplace
  test_lefty   : 테스트, 왼손 (실패 예상)  예) pitcher_front_lefthand

V1 v1_contact_sheet.png   클래스 × 그룹·각도: 가장 빠른 순간의 프레임 + 스켈레톤 (데이터셋 전체를 한눈에)
V2 v2_body_direction.png  영상별 몸 방향(처음 0.5초 골반 선의 수평 각도) 극좌표: 각도는 세션이 바뀌어도
                          재현되는가? 왼손은 어디에 있는가?
V3 v3_wrist_signature.png 동작 구간을 0~100%로 맞춘 오른손목/왼손목 높이: 클래스별 '동작 지문'과
                          왼손 영상이 어떻게 어긋나는가
V4 v4_embedding.png       창(30프레임) PCA: 학습 분포 위에 테스트(다른 장소)·왼손·좌우반전 왼손을 투영,
                          k-NN 일치율로 정량화
V5 v5_quality.png         영상별 평균 가시성·정지 떨림: 밤 촬영이 키포인트 품질을 떨어뜨렸는가
"""
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p2_create_dataset import load_raw_keypoints, view_of   # noqa: E402
from trim_utils import active_range, motion_energy          # noqa: E402
from view_utils import yaw_angle                            # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "results" / "data_viz"
CLASSES = ["pitch", "bat", "catch"]
VIEWS = ["front", "left", "right"]
GROUPS = ["train_day", "train_night", "test_place", "test_lefty"]
GROUP_LABEL = {"train_day": "train · session 1 (day)", "train_night": "train · session 2 (night)",
               "test_place": "test · other place", "test_lefty": "test · left-handed"}
CLASS_COLOR = {"pitch": "#257de0", "bat": "#f47230", "catch": "#00b894"}
VIEW_MARKER = {"front": "o", "left": "^", "right": "s"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 15, 16, 23, 24
MIRROR = list(range(33))
for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
             (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
    MIRROR[a], MIRROR[b] = b, a
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32)]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 160, "savefig.bbox": "tight",
})


# ---------------------------------------------------------------- 데이터
def group_of(stem):
    s = stem.lower()
    if "lefthand" in s:
        return "test_lefty"
    if "otherplace" in s:
        return "test_place"
    view_tok = next((p for p in s.split("_") if any(p.startswith(v) for v in VIEWS)), "")
    return "train_night" if view_tok[-1:].isdigit() else "train_day"


def load_all():
    vids = []
    for split, kp in [("train", "raw_keypoints"), ("test", "test_keypoints")]:
        for cls in CLASSES:
            for p in sorted((DATA / kp / cls).glob("*.npz")):
                z = np.load(p)
                motion = load_raw_keypoints(p)
                s, e, info = active_range(motion)
                vids.append(dict(name=p.stem, cls=cls, view=view_of(p), group=group_of(p.stem),
                                 split=split, motion=motion, image=z["image"], frames=z["frames"],
                                 vis=z["data"].reshape(-1, 33, 6)[:, :, 5], act=(s, e),
                                 energy=info["energy"], path=p))
    return vids


def body_norm(m):
    """골반 중심 원점, 몸통 길이 = 1 (y 위쪽 +)."""
    hip = (m[:, L_HIP] + m[:, R_HIP]) / 2
    sh = (m[:, L_SH] + m[:, R_SH]) / 2
    torso = np.linalg.norm(sh - hip, axis=1)[:, None, None] + 1e-6
    return (m - hip[:, None]) / torso


def mirror(m):
    """좌우 반전: x 부호 반전 + 왼쪽/오른쪽 관절 번호 교환 → 왼손 동작을 오른손 동작처럼."""
    out = m[:, MIRROR].copy()
    out[..., 0] *= -1
    return out


def video_path(v):
    folder = "raw_videos" if v["split"] == "train" else "test_videos"
    for ext in (".mov", ".MOV", ".mp4", ".MP4"):
        p = DATA / folder / v["cls"] / (v["name"] + ext)
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------- V1
def peak_index(v):
    m = body_norm(v["motion"])
    sp = np.maximum(np.linalg.norm(np.diff(m[:, L_WR], axis=0), axis=1),
                    np.linalg.norm(np.diff(m[:, R_WR], axis=0), axis=1))
    sp = np.convolve(sp, np.ones(5) / 5, mode="same")
    return int(np.argmax(sp)) + 1


def thumb(v, size=(150, 220)):
    i = peak_index(v)
    p = video_path(v)
    pts = v["image"][i]
    frame = None
    if p is not None:
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(v["frames"][i]))
        ok, frame = cap.read()
        cap.release()
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
    if frame is None:
        return None
    H, W = frame.shape[:2]
    xs, ys = pts[11:, 0] * W, pts[11:, 1] * H
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    h = (ys.max() - ys.min()) * 1.35
    w = h * size[0] / size[1]
    x0, y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    x1, y1 = int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
    crop = frame[y0:y1, x0:x1].copy()
    col = tuple(int(CLASS_COLOR[v["cls"]][k:k + 2], 16) for k in (1, 3, 5))
    sc = 3   # 확대 후 그려야 선이 매끄러움
    crop = cv2.resize(crop, None, fx=sc, fy=sc)
    for a, b in BONES:
        pa = (int((pts[a, 0] * W - x0) * sc), int((pts[a, 1] * H - y0) * sc))
        pb = (int((pts[b, 0] * W - x0) * sc), int((pts[b, 1] * H - y0) * sc))
        cv2.line(crop, pa, pb, col, max(2, int(crop.shape[0] / 120)), cv2.LINE_AA)
    return cv2.resize(crop, size), i


def v1_contact_sheet(vids, out):
    cols = [("train_day", "front"), ("train_day", "left"), ("train_day", "right"),
            ("train_night", "front"), ("train_night", "left"), ("train_night", "right"),
            ("test_place", "front"), ("test_place", "right"),
            ("test_lefty", "front"), ("test_lefty", "right")]
    fig, axes = plt.subplots(3, len(cols), figsize=(1.45 * len(cols), 7.4))
    for r, c in enumerate(CLASSES):
        for k, (g, vw) in enumerate(cols):
            ax = axes[r, k]
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            v = next((x for x in vids if x["cls"] == c and x["group"] == g and x["view"] == vw), None)
            if v is None:
                continue
            res = thumb(v)
            if res is None:
                continue
            img, i = res
            ax.imshow(img)
            if g.startswith("test"):
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_color("#191919" if g == "test_place" else "#ec4647")
                    s.set_linewidth(1.5)
            ax.set_title(vw, fontsize=8, color=TEXT2, pad=2)
            if k == 0:
                ax.set_ylabel(c, fontsize=11, color=CLASS_COLOR[c], fontweight="bold")
    # 그룹 머리글
    spans = [("train_day", 0, 3), ("train_night", 3, 6), ("test_place", 6, 8), ("test_lefty", 8, 10)]
    for g, a, b in spans:
        x0 = axes[0, a].get_position().x0
        x1 = axes[0, b - 1].get_position().x1
        fig.text((x0 + x1) / 2, 0.955, GROUP_LABEL[g], ha="center", fontsize=9,
                 color="#ec4647" if g == "test_lefty" else TEXT, fontweight="bold")
        fig.lines.append(Line2D([x0 + 0.005, x1 - 0.005], [0.945, 0.945], transform=fig.transFigure,
                                color=TEXT2, lw=0.8))
    fig.suptitle("Dataset at a glance: peak-motion frame of every video (skeleton = MediaPipe)",
                 y=1.0, fontsize=11)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- V2
def v2_body_direction(vids, out):
    style = {"train_day": dict(fill=True, r=1.0), "train_night": dict(fill=True, r=0.82),
             "test_place": dict(fill=False, r=0.64), "test_lefty": dict(fill=None, r=0.46)}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), subplot_kw={"projection": "polar"})
    for ax, c in zip(axes, CLASSES):
        for v in [x for x in vids if x["cls"] == c]:
            a = yaw_angle(v["motion"])
            st = style[v["group"]]
            if st["fill"] is None:        # 왼손
                ax.scatter(a, st["r"], marker="x", s=70, color="#ec4647", linewidths=2, zorder=4)
                dr = -0.16 if v["view"] == "front" else 0.16   # 두 점이 겹쳐도 글자는 안 겹치게
                ax.text(a, st["r"] + dr, v["view"], color="#ec4647", fontsize=7, ha="center",
                        va="center")
            else:
                ax.scatter(a, st["r"], marker=VIEW_MARKER[v["view"]], s=70,
                           facecolors=CLASS_COLOR[c] if st["fill"] else "white",
                           edgecolors=CLASS_COLOR[c], linewidths=1.6, zorder=3)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([1.0, 0.82, 0.64, 0.46], [])
        ax.set_title(c, color=CLASS_COLOR[c], fontsize=11, fontweight="bold", pad=12)
        ax.grid(color=GRID)
    h = [Line2D([], [], marker=VIEW_MARKER[v], color=TEXT2, ls="", ms=7, label=v) for v in VIEWS]
    h += [Line2D([], [], marker="o", color=TEXT2, ls="", ms=7, label="outer ring: train session 1"),
          Line2D([], [], marker="o", color=TEXT2, ls="", ms=6, label="2nd ring: train session 2"),
          Line2D([], [], marker="o", mfc="white", color=TEXT2, ls="", ms=6,
                 label="3rd ring: test other place (hollow)"),
          Line2D([], [], marker="x", color="#ec4647", ls="", ms=7, mew=2,
                 label="inner ring: test left-handed")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Body direction per video (hip line in the first 0.5 s, angle on the horizontal plane)\n"
                 "Same view → same direction across sessions; left-handed videos face the opposite way",
                 fontsize=10)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- V3
def resample_active(v, n=100):
    s, e = v["act"]
    m = body_norm(v["motion"])[s:e]
    t = np.linspace(0, len(m) - 1, n)
    return np.stack([np.interp(t, np.arange(len(m)), m[:, j, 1]) for j in (R_WR, L_WR)])  # (2, n)


def v3_wrist_signature(vids, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharex=True, sharey=True)
    x = np.linspace(0, 100, 100)
    for k, c in enumerate(CLASSES):
        tr = np.stack([resample_active(v) for v in vids if v["cls"] == c and v["split"] == "train"])
        for r, lab in enumerate(["right wrist", "left wrist"]):
            ax = axes[r, k]
            lo, hi = np.percentile(tr[:, r], 10, axis=0), np.percentile(tr[:, r], 90, axis=0)
            ax.fill_between(x, lo, hi, color=CLASS_COLOR[c], alpha=0.18, lw=0)
            ax.plot(x, np.median(tr[:, r], axis=0), color=CLASS_COLOR[c], lw=2.2)
            for v in vids:
                if v["cls"] != c or v["split"] != "test":
                    continue
                y = resample_active(v)[r]
                if v["group"] == "test_place":
                    ax.plot(x, y, color=TEXT, lw=1, ls="--")
                else:
                    ax.plot(x, y, color="#ec4647", lw=1.4, ls=":")
            ax.grid(axis="y", color=GRID, lw=0.8)
            if r == 0:
                ax.set_title(c, color=CLASS_COLOR[c], fontsize=11, fontweight="bold")
            if k == 0:
                ax.set_ylabel(f"{lab} height\n(torso lengths above hip)")
            if r == 1:
                ax.set_xlabel("progress through active segment (%)")
    h = [Line2D([], [], color=TEXT2, lw=2.2, label="train median (6 videos)"),
         Line2D([], [], color=TEXT2, lw=8, alpha=0.25, label="train 10–90% band"),
         Line2D([], [], color=TEXT, lw=1, ls="--", label="test · other place"),
         Line2D([], [], color="#ec4647", lw=1.4, ls=":", label="test · left-handed")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Motion signature: wrist height through the action. Right-handed throws/swings drive the "
                 "RIGHT wrist;\nleft-handed videos swap which wrist carries the signature",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- V4
def windows(m, s=0, e=None, L=30, stride=15):
    m = m[s:e]
    return np.stack([m[i:i + L].reshape(-1) for i in range(0, len(m) - L + 1, stride)]) \
        if len(m) >= L else np.zeros((0, L * 99))


def v4_embedding(vids, out, k=5):
    def feats(v, mir=False, active=True):
        m = body_norm(mirror(v["motion"]) if mir else v["motion"])
        s, e = v["act"] if active else (0, None)
        return windows(m, s, e)

    tr = [(feats(v), v) for v in vids if v["split"] == "train"]
    Xtr = np.concatenate([f for f, _ in tr])
    ytr = np.concatenate([[v["cls"]] * len(f) for f, v in tr])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Vt[:10].T
    proj = lambda X: ((X - mu) / sd) @ P   # noqa: E731
    Ztr = proj(Xtr)

    def knn_acc(X, y):
        Q = proj(X)
        d = ((Q[:, None] - Ztr[None]) ** 2).sum(-1)
        nn = np.argsort(d, axis=1)[:, :k]
        votes = ytr[nn]
        pred = np.array([max(set(r), key=list(r).count) for r in votes])
        return (pred == y).mean(), Q

    sets = {}
    for name, sel, mir in [("test · other place", "test_place", False),
                           ("test · left-handed", "test_lefty", False),
                           ("test · left-handed, mirrored", "test_lefty", True)]:
        fs = [(feats(v, mir), v) for v in vids if v["group"] == sel]
        X = np.concatenate([f for f, _ in fs])
        y = np.concatenate([[v["cls"]] * len(f) for f, v in fs])
        acc, Q = knn_acc(X, y)
        sets[name] = (Q, y, acc)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    for ax, (name, (Q, y, acc)) in zip(axes, sets.items()):
        for c in CLASSES:
            m = ytr == c
            ax.scatter(Ztr[m, 0], Ztr[m, 1], s=12, color=CLASS_COLOR[c], alpha=0.25, lw=0)
        mk = "o" if "place" in name else ("x" if "mirrored" not in name else "P")
        for c in CLASSES:
            m = y == c
            if mk == "o":
                ax.scatter(Q[m, 0], Q[m, 1], s=40, facecolors="white", edgecolors=CLASS_COLOR[c],
                           linewidths=1.6, zorder=3)
            else:
                ax.scatter(Q[m, 0], Q[m, 1], s=46, marker=mk, color=CLASS_COLOR[c], linewidths=2,
                           edgecolors="white" if mk == "P" else None, zorder=3)
        ax.set_title(f"{name}\n{k}-NN to train windows agrees with true class: {acc:.0%}", fontsize=9)
        ax.set_xlabel("PC1")
        ax.grid(color=GRID, lw=0.6)
    axes[0].set_ylabel("PC2")
    h = [Line2D([], [], marker="o", color=CLASS_COLOR[c], ls="", ms=7, label=c) for c in CLASSES]
    h += [Line2D([], [], marker="o", color=TEXT2, alpha=0.3, ls="", ms=6, label="train windows (faded)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Where do test windows land in the training distribution? (PCA fit on train, "
                 "body-normalized 30-frame windows, active segments)", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out)
    plt.close(fig)
    return {n: a for n, (_, _, a) in sets.items()}


# ---------------------------------------------------------------- V5
def v5_quality(vids, out):
    order = sorted(vids, key=lambda v: (GROUPS.index(v["group"]), CLASSES.index(v["cls"]), v["name"]))
    vis = [v["vis"].mean() for v in order]
    jit = [np.percentile(v["energy"], 10) * 1000 for v in order]   # 정지 때 떨림 mm/frame
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.22 * len(order) + 1.2), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, vals, lab in [(axes[0], vis, "mean landmark visibility (higher = better)"),
                          (axes[1], jit, "keypoint jitter when still, mm/frame (lower = better)")]:
        for yi, v, val in zip(y, order, vals):
            ax.plot([0, val], [yi, yi], color=GRID, lw=1.5, zorder=1)
            ax.scatter(val, yi, s=36, color=CLASS_COLOR[v["cls"]], zorder=3,
                       marker="X" if v["group"] == "test_lefty" else "o")
        for g in GROUPS:
            gy = [yi for yi, v in zip(y, order) if v["group"] == g]
            gv = [val for val, v in zip(vals, order) if v["group"] == g]
            ax.plot([np.median(gv)] * 2, [min(gy) - 0.4, max(gy) + 0.4], color=TEXT, lw=1.2, ls="--")
        ax.set_xlabel(lab)
        ax.grid(axis="x", color=GRID, lw=0.8)
    axes[0].set_yticks(y, [v["name"] for v in order], fontsize=7)
    for g in GROUPS:
        gy = [yi for yi, v in zip(y, order) if v["group"] == g]
        axes[1].text(axes[1].get_xlim()[1], np.mean(gy), " " + GROUP_LABEL[g], va="center", fontsize=8,
                     color=TEXT2)
    fig.suptitle("Keypoint quality per video (dashed = group median): did night filming hurt MediaPipe?",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {g: (np.median([vv for vv, v in zip(vis, order) if v["group"] == g]),
                np.median([jj for jj, v in zip(jit, order) if v["group"] == g])) for g in GROUPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    vids = load_all()
    print(f"videos: {len(vids)}  " + ", ".join(
        f"{g}={sum(v['group'] == g for v in vids)}" for g in GROUPS))
    if not args.no_video:
        v1_contact_sheet(vids, OUT / "v1_contact_sheet.png")
    v2_body_direction(vids, OUT / "v2_body_direction.png")
    v3_wrist_signature(vids, OUT / "v3_wrist_signature.png")
    accs = v4_embedding(vids, OUT / "v4_embedding.png")
    q = v5_quality(vids, OUT / "v5_quality.png")
    print("V4 k-NN agreement:", {k: round(float(a), 3) for k, a in accs.items()})
    print("V5 median visibility / jitter(mm/f):",
          {g: (round(float(a), 3), round(float(b), 1)) for g, (a, b) in q.items()})
    print("Saved →", OUT)


if __name__ == "__main__":
    main()
