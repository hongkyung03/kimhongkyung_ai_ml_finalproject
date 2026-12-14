# scripts/p1_create_raw_keypoints.py
"""
직접 촬영한 야구 동작 영상에서 MediaPipe BlazePose 3D 키포인트를 추출한다.

입력 (영상은 GitHub에 올리지 않음)
  data/raw_videos/<class>/*.mp4    학습·검증용 (본인 촬영)
  data/test_videos/<class>/*.mp4   테스트용 (다른 사람·장소·세션)

출력 (GitHub에 올림)
  data/raw_keypoints/<class>/<name>.npz
  data/test_keypoints/<class>/<name>.npz

npz 내용
  data   : (n_detected_frames*33, 6) [frame, landmark, x, -y, z, visibility]  ← 베이스라인과 동일 형식
  frames : (n_detected_frames,)      원본 영상의 프레임 번호 (데모 오버레이 정렬용)
  image  : (n_detected_frames, 33, 3) 정규화 이미지 좌표 x, y, visibility (데모 스켈레톤용)
  fps    : 원본 영상 fps
  step   : 프레임 샘플링 간격

사용법
  python scripts/p1_create_raw_keypoints.py            # train + test 모두
  python scripts/p1_create_raw_keypoints.py --overwrite
"""

import os
import argparse
from glob import glob

import cv2
import numpy as np
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# (입력 영상 폴더, 출력 키포인트 폴더)
SPLITS = {
    "train": (os.path.join(DATA, "raw_videos"), os.path.join(DATA, "raw_keypoints")),
    "test": (os.path.join(DATA, "test_videos"), os.path.join(DATA, "test_keypoints")),
}

CLASSES = ["pitch", "bat", "catch"]          # 투구, 타격, 포구
VIDEO_EXTS = (".mp4", ".mov")
TARGET_FPS = 30                              # 60fps 영상은 2프레임마다 1장 → 약 30fps로 통일

mp_pose = mp.solutions.pose


def list_videos(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(VIDEO_EXTS))


def extract_3d_keypoints(video_path, out_path):
    cap = cv2.VideoCapture(video_path)
    # 아이폰 세로 영상은 회전 메타데이터(90°)로 저장됨. OpenCV 4.11은 기본으로 적용하지 않아
    # 사람이 옆으로 누운 프레임이 나옴 → 반드시 자동 회전을 켬
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        print(f"  [ERROR] Cannot open: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or TARGET_FPS
    step = max(1, int(round(fps / TARGET_FPS)))

    rows, frames, image_pts = [], [], []
    n_read = 0

    # 영상마다 새 Pose 객체 → 이전 영상의 추적 상태가 섞이지 않음
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step == 0:
                n_read += 1
                res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if res.pose_world_landmarks and res.pose_landmarks:
                    for i, lm in enumerate(res.pose_world_landmarks.landmark):
                        rows.append([frame_idx, i, lm.x, -lm.y, lm.z, lm.visibility])
                    frames.append(frame_idx)
                    image_pts.append([[lm.x, lm.y, lm.visibility]
                                      for lm in res.pose_landmarks.landmark])
            frame_idx += 1
    cap.release()

    if not frames:
        print(f"  [ERROR] No person detected: {os.path.basename(video_path)}")
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(
        out_path,
        data=np.asarray(rows, dtype=np.float64),
        frames=np.asarray(frames, dtype=np.int64),
        image=np.asarray(image_pts, dtype=np.float32),
        fps=fps,
        step=step,
    )
    rate = len(frames) / max(n_read, 1) * 100
    warn = "  [WARN] 30프레임 미만 → p2에서 제외됨" if len(frames) < 30 else ""
    print(f"  [OK] {os.path.basename(out_path)} | fps {fps:.0f}, step {step} | "
          f"detected {len(frames)}/{n_read} ({rate:.0f}%){warn}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    splits = ["train", "test"] if args.split == "all" else [args.split]
    for split in splits:
        video_root, kp_root = SPLITS[split]
        print(f"\n===== {split}: {video_root}")
        for cls in CLASSES:
            videos = list_videos(os.path.join(video_root, cls))
            print(f"[{cls}] {len(videos)} videos")
            for vp in videos:
                name = os.path.splitext(os.path.basename(vp))[0]
                out_path = os.path.join(kp_root, cls, f"{name}.npz")
                if os.path.exists(out_path) and not args.overwrite:
                    print(f"  [SKIP] skip (exists) {name}")
                    continue
                extract_3d_keypoints(vp, out_path)


if __name__ == "__main__":
    main()
