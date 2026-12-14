"""
p2: 키포인트 → 30프레임 창 데이터셋, 영상 단위 train/val 분할

  python scripts/p2_create_dataset.py                    # 기본: 클래스마다 영상 20%를 랜덤으로 val
  python scripts/p2_create_dataset.py --val_view left    # 각도 분할: 파일명이 *_left 인 영상 전부를 val
                                                         #   → data/dataset_view_left/
  python scripts/p2_create_dataset.py --val_view left --trim
                                                         # 학습 영상 앞뒤 정지 구간 제거 → dataset_view_left_trim/
  python scripts/p2_create_dataset.py --val_view left --trim --yaw
                                                         # + 영상별 몸 방향 정렬 → dataset_view_left_trim_yaw/
val은 --trim과 상관없이 항상 전체 창을 쓰고, a_val.npy(창이 동작 구간 안인지)를 함께 저장.
각도는 파일명 끝 '_front' / '_left' / '_right' 로 판단 (예: pitcher_left.npz, pitcher_left_02.npz)
"""
from pathlib import Path
import argparse
import json
import pandas as pd
import numpy as np

from trim_utils import active_range
from view_utils import yaw_align

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42
VIEWS = ["front", "left", "right"]


def view_of(path):
    """'pitcher_left' / 'pitcher_left2' / 'pitcher_front_otherplace' -> 각도 (없으면 None)."""
    parts = path.stem.lower().split("_")
    return next((v for p in parts for v in VIEWS if p.startswith(v)), None)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def create_sequences(motion):
    """
    motion: (T, 33, 3)
    return: (N, SEQ_LENGTH, 99)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []

    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def split_video_paths(paths, rng):
    """
    Split by video, not by individual sequence.
    """
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def split_by_view(paths, val_view):
    """각도 분할: val_view 각도의 영상은 전부 val, 나머지는 전부 train."""
    paths = list(paths)
    val = [p for p in paths if view_of(p) == val_view]
    train = [p for p in paths if view_of(p) != val_view]
    if not val or not train:
        raise ValueError(f"'{val_view}' 분할 불가: train {len(train)}, val {len(val)} "
                         f"({[p.name for p in paths]})")
    return train, val


def session_of(path):
    """촬영 세션: 각도 표시 뒤에 숫자가 붙으면 2 (예: pitcher_front2 → 밤 세션), 아니면 1."""
    tok = next((p for p in path.stem.lower().split("_") if any(p.startswith(v) for v in VIEWS)), "")
    return 2 if tok[-1:].isdigit() else 1


def split_by_session(paths, val_session):
    """세션 분할: val_session 세션 영상 전부를 val (각도는 학습에서 모두 봄, 세션·조명만 처음)."""
    paths = list(paths)
    val = [p for p in paths if session_of(p) == val_session]
    train = [p for p in paths if session_of(p) != val_session]
    if not val or not train:
        raise ValueError(f"session {val_session} 분할 불가: train {len(train)}, val {len(val)}")
    return train, val


def build_dataset(val_view=None, trim=False, yaw=False, val_session=None):
    if val_view is not None and val_session is not None:
        raise ValueError("--val_view 와 --val_session 은 하나만")
    name = ("dataset" if val_view is None else f"dataset_view_{val_view}") if val_session is None \
        else f"dataset_session{val_session}"
    out_dir = ROOT / "data" / (name + ("_trim" if trim else "") + ("_yaw" if yaw else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    X_train, y_train = [], []
    X_val, y_val = [], []
    g_train, g_val = [], []   # 각 창(window)이 나온 영상 id → 영상 단위 평가용
    a_val = []                # val 창이 동작 구간 안인지 (True/False)
    videos = []               # 분할 기록 (보고서·재현성용)

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        # paths = sorted(class_dir.glob("*.npy"))
        paths = sorted(list(class_dir.glob("*.npz")) +
    list(class_dir.glob("*.npy")))

        if val_session is not None:
            train_paths, val_paths = split_by_session(paths, val_session)
        elif val_view is None:
            train_paths, val_paths = split_video_paths(paths, rng)
        else:
            train_paths, val_paths = split_by_view(paths, val_view)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                motion = load_raw_keypoints(path)
                if yaw:   # train·val 모두 (전처리) — 영상별 몸 방향 정렬, view_utils 참고
                    motion = yaw_align(motion)
                
                # TODO (Optional):
                # 1. Design custom input features from motion data
                #    (e.g., joint angles, distances, or velocities).
                #
                # 2. Generate labels directly from motion data
                #    instead of using folder names.
                
                # 동작 구간 [s, e): 정지 구간 판별 (trim_utils 참고)
                s, e, _ = active_range(motion)

                if split == "train" and trim:
                    # 학습 데이터만 앞뒤 정지 구간을 잘라서 창을 만듦
                    sequences = create_sequences(motion[s:e])
                    centers = [s + st + SEQ_LENGTH // 2 for st in
                               range(0, e - s - SEQ_LENGTH + 1, STRIDE)]
                else:
                    # val은 항상 전체 창 유지 → '전체 창' / '동작 구간 창'으로 나눠 평가
                    sequences = create_sequences(motion)
                    centers = [st + SEQ_LENGTH // 2 for st in
                               range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]
                active = [s <= c < e for c in centers]   # 창 가운데 프레임이 동작 구간 안

                if not sequences:
                    print(f"  Skipped (too short): {path.name}")
                    continue

                vid = len(videos)
                videos.append({
                    "id": vid, "class": class_dir.name, "split": split,
                    "name": path.stem, "view": view_of(path), "session": session_of(path), "frames": int(len(motion)),
                    "active_start": s, "active_end": e,
                    "windows": len(sequences), "active_windows": int(sum(active)),
                })

                if split == "train":
                    X_train.extend(sequences)
                    y_train.extend([label] * len(sequences))
                    g_train.extend([vid] * len(sequences))
                else:
                    X_val.extend(sequences)
                    y_val.extend([label] * len(sequences))
                    g_val.extend([vid] * len(sequences))
                    a_val.extend(active)

    if not X_train or not X_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    np.save(out_dir / "X_train.npy", X_train)
    np.save(out_dir / "y_train.npy", y_train)
    np.save(out_dir / "X_val.npy", X_val)
    np.save(out_dir / "y_val.npy", y_val)
    np.save(out_dir / "g_train.npy", np.asarray(g_train, dtype=np.int64))
    np.save(out_dir / "g_val.npy", np.asarray(g_val, dtype=np.int64))
    np.save(out_dir / "a_val.npy", np.asarray(a_val, dtype=bool))

    with open(out_dir / "videos.json", "w", encoding="utf-8") as f:
        json.dump(videos, f, indent=2, ensure_ascii=False)

    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val:  ", X_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)
    print("Saved →", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_view", choices=VIEWS, default=None,
                        help="이 각도의 영상 전부를 val로 (각도 일반화 평가)")
    parser.add_argument("--yaw", action="store_true",
                        help="영상마다 처음 골반 방향을 +x로 회전 (카메라 각도 정규화) → *_yaw/")
    parser.add_argument("--trim", action="store_true",
                        help="학습 영상의 앞뒤 정지 구간을 잘라냄 (val은 전체 유지) → *_trim/")
    parser.add_argument("--val_session", type=int, choices=[1, 2], default=None,
                        help="이 촬영 세션 영상 전부를 val (1=낮, 2=밤; 파일명 front2 등은 세션 2)")
    args = parser.parse_args()
    build_dataset(args.val_view, args.trim, args.yaw, args.val_session)
