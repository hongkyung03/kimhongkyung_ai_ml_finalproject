"""
p4: 테스트 영상 평가 + 데모 영상 생성

1) 테스트셋 평가 (학습·검증에 쓰지 않은 data/test_keypoints/<class>/*.npz)
   python scripts/p4_predict.py --exp exp2_gru
   → results/test_<exp>/predictions.csv     영상별 정답·예측·확신도 (실패 분석용)
   → results/test_<exp>/confusion_test.png  테스트 혼동 행렬
   → results/test_<exp>/timeline/*.png      영상별 시간에 따른 클래스 확률

2) 데모 영상 (원본 영상 data/test_videos/ 필요, 결과는 GitHub에 올리지 않음)
   python scripts/p4_predict.py --exp exp2_gru --demo
   → data/output/demo_<exp>.mp4

3) 파일 하나만 예측 (+ Unity CSV)
   python scripts/p4_predict.py --exp exp2_gru --input data/test_keypoints/pitch/xxx.npz --unity

예측 단위: 30프레임 창마다 확률을 내고, 영상(=동작 1회) 단위 결과는 창 확률의 평균.
"""

from pathlib import Path
from importlib import import_module
import argparse
import csv
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

p3 = import_module("p3_train_mlp")

TEST_KP_DIR = ROOT / "data" / "test_keypoints"
TEST_VIDEO_DIR = ROOT / "data" / "test_videos"
OUTPUT_DIR = ROOT / "data" / "output"
RESULT_DIR = ROOT / "results"

STRIDE = 15
CLASS_ORDER = ["pitch", "bat", "catch"]
DISPLAY = {"pitch": "PITCH", "bat": "BAT", "catch": "CATCH"}

POSE_EDGES = [
    (11, 12), (12, 14), (14, 16), (11, 13), (13, 15),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32),
]

GREEN, RED, WHITE, GRAY = (80, 200, 80), (60, 60, 230), (255, 255, 255), (150, 150, 150)


# ------------------------------------------------------------------
# 데이터·모델
# ------------------------------------------------------------------
def load_npz(path):
    """return motion (T,33,3), frames (T,) 원본 프레임 번호, image (T,33,3) or None"""
    z = np.load(path, allow_pickle=True)
    data = np.asarray(z["data"], dtype=np.float64).reshape(-1, 33, 6)
    motion = data[:, :, 2:5].astype(np.float32)
    frames = z["frames"] if "frames" in z.files else data[:, 0, 0].astype(np.int64)
    image = z["image"] if "image" in z.files else None
    step = int(z["step"]) if "step" in z.files else 1
    return motion, frames, image, step


def make_windows(motion, seq_len):
    starts = list(range(0, len(motion) - seq_len + 1, STRIDE))
    if not starts:
        return np.zeros((0, seq_len, 99), np.float32), []
    X = np.stack([motion[s:s + seq_len].reshape(seq_len, 99) for s in starts])
    return X.astype(np.float32), starts


def load_model(exp, device):
    ckpt = torch.load(ROOT / "checkpoints" / f"{exp}.pth", map_location=device, weights_only=False)
    labels = ckpt["labels"]
    model = p3.build_model(ckpt["model"], ckpt["seq_len"], ckpt["feat_dim"], len(labels)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    return model, ckpt, names


def predict_file(path, model, ckpt, device):
    motion, frames, image, step = load_npz(path)
    X, starts = make_windows(motion, ckpt["seq_len"])
    if len(X) == 0:
        return None
    probs = p3.predict_proba(model, p3.make_features(X, ckpt["feature"]), device)
    return dict(motion=motion, frames=frames, image=image, step=step,
                starts=starts, probs=probs, clip_prob=probs.mean(0))


def per_detected_frame_probs(n_frames, starts, probs, seq_len):
    """각 감지 프레임을 덮는 창들의 확률 평균 (창이 없는 꼬리 구간은 마지막 창 사용)."""
    out = np.zeros((n_frames, probs.shape[1]), np.float32)
    cnt = np.zeros(n_frames)
    for s, p in zip(starts, probs):
        out[s:s + seq_len] += p
        cnt[s:s + seq_len] += 1
    last = starts[-1] + seq_len
    out[last:] = probs[-1]
    cnt[last:] = 1
    return out / np.maximum(cnt, 1)[:, None]


def test_files():
    files = []
    for cls in CLASS_ORDER:
        files += [(cls, p) for p in sorted((TEST_KP_DIR / cls).glob("*.npz"))]
    return files


# ------------------------------------------------------------------
# 1) 테스트 평가
# ------------------------------------------------------------------
def evaluate(exp, model, ckpt, names, device):
    out_dir = RESULT_DIR / f"test_{exp}"
    (out_dir / "timeline").mkdir(parents=True, exist_ok=True)
    rows, y_true, y_pred = [], [], []

    for cls, path in test_files():
        r = predict_file(path, model, ckpt, device)
        if r is None:
            print(f"  skip (too short): {path.name}")
            continue
        t = names.index(cls)
        p = int(r["clip_prob"].argmax())
        y_true.append(t)
        y_pred.append(p)
        win_acc = float((r["probs"].argmax(1) == t).mean())
        rows.append([path.stem, cls, names[p], f"{r['clip_prob'][p]:.3f}",
                     "O" if p == t else "X", len(r["starts"]), f"{win_acc:.2f}"]
                    + [f"{v:.3f}" for v in r["clip_prob"]])

        # 시간에 따른 확률 그래프 (어느 구간에서 틀렸는지)
        fig, ax = plt.subplots(figsize=(6, 2.5))
        centers = np.array(r["starts"]) + ckpt["seq_len"] / 2
        for i, n in enumerate(names):
            ax.plot(centers, r["probs"][:, i], marker="o", label=n, lw=2 if i == t else 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("frame (window center)")
        ax.set_ylabel("prob")
        ax.set_title(f"{path.stem} | true={cls} pred={names[p]}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "timeline" / f"{cls}_{path.stem}.png", dpi=120)
        plt.close(fig)

    if not rows:
        print("No test keypoints found in", TEST_KP_DIR)
        return

    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["video", "true", "pred", "confidence", "correct", "windows", "window_acc"]
                   + [f"p_{n}" for n in names])
        w.writerows(rows)

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    cm = p3.confusion(y_true, y_pred, len(names))
    p3.plot_confusion(cm, names, f"{exp} (TEST, video)", out_dir / "confusion_test.png")
    acc = float((y_true == y_pred).mean())
    print(f"\n[TEST] {exp}: video accuracy {acc:.3f} ({(y_true == y_pred).sum()}/{len(y_true)})")
    print("Confusion rows=true, cols=pred", names)
    print(cm)
    for r in rows:
        if r[4] == "X":
            print(f"  WRONG: {r[0]}  true={r[1]} pred={r[2]} conf={r[3]}")
    print(f"Saved → {out_dir}")


# ------------------------------------------------------------------
# 2) 데모 영상
# ------------------------------------------------------------------
W, H, PANEL = 1280, 720, 420


def find_video(cls, stem):
    for ext in (".mp4", ".MP4", ".mov", ".MOV"):
        p = TEST_VIDEO_DIR / cls / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def fit(img, w, h):
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    img = cv2.resize(img, (int(iw * s), int(ih * s)))
    canvas = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return canvas


def draw_skeleton(frame, pts, color):
    h, w = frame.shape[:2]
    xy = [(int(x * w), int(y * h), v) for x, y, v in pts]
    th = max(2, w // 300)
    for a, b in POSE_EDGES:
        if xy[a][2] > 0.3 and xy[b][2] > 0.3:
            cv2.line(frame, xy[a][:2], xy[b][:2], color, th, cv2.LINE_AA)
    for x, y, v in xy[11:]:
        if v > 0.3:
            cv2.circle(frame, (x, y), th + 2, WHITE, -1, cv2.LINE_AA)


def text(img, s, org, scale=0.8, color=WHITE, th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_panel(canvas, names, gt, prob, clip_idx, n_clips, final=None, tag=""):
    x0 = W - PANEL
    cv2.rectangle(canvas, (x0, 0), (W, H), (30, 30, 30), -1)
    text(canvas, f"Test clip {clip_idx}/{n_clips}  {tag}", (x0 + 20, 40), 0.7, GRAY)
    text(canvas, f"TRUE : {DISPLAY.get(gt, gt)}", (x0 + 20, 95), 1.0)

    if prob is None:
        text(canvas, "PRED : ...", (x0 + 20, 150), 1.0, GRAY)
    else:
        p = int(prob.argmax())
        c = GREEN if names[p] == gt else RED
        text(canvas, f"PRED : {DISPLAY.get(names[p], names[p])}", (x0 + 20, 150), 1.0, c)
        text(canvas, f"confidence {prob[p]:.2f}", (x0 + 20, 190), 0.7, c)
        for i, n in enumerate(names):
            y = 250 + i * 60
            text(canvas, DISPLAY.get(n, n), (x0 + 20, y + 22), 0.7)
            cv2.rectangle(canvas, (x0 + 140, y), (x0 + 390, y + 30), (70, 70, 70), -1)
            bc = (GREEN if n == gt else RED) if i == p else (180, 180, 180)
            cv2.rectangle(canvas, (x0 + 140, y), (x0 + 140 + int(250 * prob[i]), y + 30), bc, -1)
            text(canvas, f"{prob[i]:.2f}", (x0 + 330, y + 22), 0.6)

    if final is not None:
        name, conf, ok = final
        c = GREEN if ok else RED
        cv2.rectangle(canvas, (x0 + 10, 480), (W - 10, 640), c, 3)
        text(canvas, "CLIP RESULT", (x0 + 25, 515), 0.7, GRAY)
        text(canvas, f"{DISPLAY.get(name, name)}  {conf:.2f}", (x0 + 25, 565), 1.1, c, 3)
        text(canvas, "CORRECT" if ok else f"WRONG (true: {DISPLAY.get(gt, gt)})",
             (x0 + 25, 615), 0.8, c)


def clip_tag(stem):
    """테스트 그룹 표시 (파일명 기준)."""
    s = stem.lower()
    return "| left-handed" if "lefthand" in s else ("| other place" if "otherplace" in s else "")


def title_card(names, seconds, fps):
    card = np.zeros((H, W, 3), np.uint8)
    text(card, "Baseball Action Classification", (250, 260), 1.6, WHITE, 3)
    text(card, "  /  ".join(DISPLAY.get(n, n) for n in CLASS_ORDER if n in names),
         (380, 360), 1.3, (120, 200, 255), 3)
    text(card, "Unseen test videos: other place  +  left-handed", (330, 440), 0.8, GRAY)
    return [card] * int(seconds * fps)


def render_demo(exp, model, ckpt, names, device, speed, hold, fps=30):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUTPUT_DIR / f"demo_{exp}_raw.mp4"
    out_path = OUTPUT_DIR / f"demo_{exp}.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n_written = 0
    for f in title_card(names, 3, fps):
        writer.write(f)
        n_written += 1

    clips = [(c, p) for c, p in test_files() if find_video(c, p.stem)]
    repeat = max(1, int(round(1 / speed)))
    seq_len = ckpt["seq_len"]

    for k, (cls, kp_path) in enumerate(clips, 1):
        r = predict_file(kp_path, model, ckpt, device)
        if r is None:
            continue
        frame_probs = per_detected_frame_probs(len(r["frames"]), r["starts"], r["probs"], seq_len)
        frames = np.asarray(r["frames"])
        p = int(r["clip_prob"].argmax())
        final = (names[p], float(r["clip_prob"][p]), names[p] == cls)

        cap = cv2.VideoCapture(str(find_video(cls, kp_path.stem)))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # 세로 영상 회전 적용 (p1과 동일)
        fidx, last = 0, None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if fidx % r["step"] == 0:
                i = np.searchsorted(frames, fidx, side="right") - 1   # 직전 감지 프레임
                prob = frame_probs[i] if i >= 0 else None
                if i >= 0 and r["image"] is not None and fidx - frames[i] <= r["step"]:
                    ok = names[int(prob.argmax())] == cls
                    draw_skeleton(frame, r["image"][i], GREEN if ok else RED)
                canvas = np.zeros((H, W, 3), np.uint8)
                canvas[:, :W - PANEL] = fit(frame, W - PANEL, H)
                draw_panel(canvas, names, cls, prob, k, len(clips), tag=clip_tag(kp_path.stem))
                for _ in range(repeat):
                    writer.write(canvas)
                    n_written += 1
                last = (canvas, prob)
            fidx += 1
        cap.release()

        if last is not None:  # 클립 끝: 최종 판정을 잠시 보여 줌
            canvas = last[0].copy()
            draw_panel(canvas, names, cls, r["clip_prob"], k, len(clips), final, tag=clip_tag(kp_path.stem))
            for _ in range(int(hold * fps)):
                writer.write(canvas)
                n_written += 1
        print(f"  [{k}/{len(clips)}] {kp_path.stem}: true={cls} pred={final[0]} "
              f"({final[1]:.2f}) {'O' if final[2] else 'X'}")

    writer.release()
    print(f"\nDemo length: {n_written / fps:.1f} s (1~3분이어야 함 → --speed, --hold로 조절)")

    # E-class/브라우저 재생을 위해 H.264로 재인코딩 (imageio-ffmpeg 사용)
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(raw_path),
                        "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(out_path)], check=True)
        raw_path.unlink()
    except Exception as e:
        print("H.264 재인코딩 실패 → mp4v 원본 사용:", e)
        shutil.move(str(raw_path), str(out_path))
    print(f"Saved demo → {out_path}")


# ------------------------------------------------------------------
# 3) 단일 파일 + Unity CSV
# ------------------------------------------------------------------
def export_unity_csv(motion, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "landmark", "x", "y", "z", "visibility"])
        for t in range(len(motion)):
            for b in range(motion.shape[1]):
                w.writerow([t, b, *map(float, motion[t, b]), 1.0])
    print(f"Unity CSV saved: {output_path}")


def predict_single(path, model, ckpt, names, device, unity):
    r = predict_file(path, model, ckpt, device)
    if r is None:
        raise ValueError("Video is shorter than one window of detected frames.")
    p = int(r["clip_prob"].argmax())
    print(f"\nInput: {path.name} | frames {len(r['motion'])} | windows {len(r['starts'])}")
    for i, n in enumerate(names):
        print(f"  {n}: {r['clip_prob'][i]:.4f}")
    print(f"Predicted action: {names[p]}")
    if unity:
        export_unity_csv(r["motion"], OUTPUT_DIR / f"{path.stem}_{names[p]}.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="exp0_baseline_mlp", help="checkpoints/<exp>.pth")
    parser.add_argument("--demo", action="store_true", help="데모 MP4 생성")
    parser.add_argument("--speed", type=float, default=0.5, help="재생 속도 (0.5 = 2배 느리게)")
    parser.add_argument("--hold", type=float, default=2.0, help="클립 끝 결과 표시 시간(초)")
    parser.add_argument("--input", type=str, default=None, help="npz 하나만 예측")
    parser.add_argument("--unity", action="store_true", help="--input 결과를 Unity CSV로 저장")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt, names = load_model(args.exp, device)
    print(f"Model {args.exp}: {ckpt['model']} / feature {ckpt['feature']} / classes {names}")

    if args.input:
        predict_single(Path(args.input), model, ckpt, names, device, args.unity)
        return
    evaluate(args.exp, model, ckpt, names, device)
    if args.demo:
        render_demo(args.exp, model, ckpt, names, device, args.speed, args.hold)


if __name__ == "__main__":
    main()
