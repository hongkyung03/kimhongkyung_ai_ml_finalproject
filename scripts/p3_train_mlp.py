"""
p3: 행동 분류기 학습 + 실험 기록

실험 0 (베이스라인, 수업 제공 MLP 그대로):
  python scripts/p3_train_mlp.py --exp exp0_baseline_mlp

실험 예시 (한 번에 한 가지만 바꾸기):
  python scripts/p3_train_mlp.py --exp exp1_vel  --feature vel
  python scripts/p3_train_mlp.py --exp exp2_gru  --feature vel --model gru

출력
  checkpoints/<exp>.pth             모델 + 설정 (p4가 읽음)
  results/<exp>/history.csv         epoch별 loss/acc
  results/<exp>/curve.png           학습 곡선
  results/<exp>/confusion_val.png   검증 혼동 행렬 (영상 단위)
  results/experiments.csv           모든 실험 요약 한 줄씩 (보고서 실험 표)
"""

from pathlib import Path
import argparse
import csv
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


# ------------------------------------------------------------------
# 모델
# ------------------------------------------------------------------
class ActionMLP(nn.Module):
    """수업 제공 베이스라인 (구조 변경 없음)."""
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionGRU(nn.Module):
    """시간 순서를 따라 읽는 GRU: (B, T, F) → 마지막 hidden → 클래스."""
    def __init__(self, feat_dim, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, num_classes))

    def forward(self, x):
        _, h = self.gru(x)          # h: (1, B, hidden)
        return self.head(h[-1])


class ActionCNN(nn.Module):
    """시간축 1D-CNN: 짧은 구간의 움직임 패턴을 찾음."""
    def __init__(self, feat_dim, num_classes, ch=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(feat_dim, ch, kernel_size=5, padding=2), nn.ReLU(),
            nn.Conv1d(ch, ch, kernel_size=5, padding=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(ch, num_classes),
        )

    def forward(self, x):
        return self.net(x.transpose(1, 2))  # (B, F, T)


def build_model(model_name, seq_len, feat_dim, num_classes):
    if model_name == "mlp":
        return ActionMLP(input_size=seq_len * feat_dim, num_classes=num_classes)
    if model_name == "gru":
        return ActionGRU(feat_dim, num_classes)
    if model_name == "cnn":
        return ActionCNN(feat_dim, num_classes)
    raise ValueError(model_name)


# ------------------------------------------------------------------
# 입력 특징 (p4도 같은 함수를 사용)
# ------------------------------------------------------------------
def make_features(X, feature):
    """
    X: (N, T, 99) 3D world 좌표 (엉덩이 중심, 미터 단위)
    pos : 좌표 그대로                          → (N, T, 99)
    vel : 좌표 + 프레임 간 변화량(속도) 이어붙임 → (N, T, 198)
          팔이 '어느 방향으로' 움직이는지(위→아래 / 수평 / 아래→위)를 직접 입력
    inv : 수직축 회전 불변 특징                   → (N, T, 66)
          관절마다 [높이 y, 골반 중심에서의 수평 거리 sqrt(x²+z²)]
          카메라가 몸 주위를 돌아가도(정면/좌/우) 값이 그대로 → 몸 방향 추정이 필요 없음
          (좌우 반전에도 불변. 대신 '어느 쪽으로' 뻗었는지 방향 정보는 잃음)
    """
    X = X.astype(np.float32)
    if feature == "pos":
        return X
    if feature == "inv":
        P = X.reshape(X.shape[0], X.shape[1], 33, 3)
        P = P - (P[:, :, 23:24] + P[:, :, 24:25]) / 2          # 골반 중심 원점
        height = P[..., 1]                                      # y = 위쪽 (p1에서 -y 저장)
        horiz = np.sqrt(P[..., 0] ** 2 + P[..., 2] ** 2)
        return np.concatenate([height, horiz], axis=2).astype(np.float32)
    if feature == "vel":
        vel = np.diff(X, axis=1, prepend=X[:, :1])
        return np.concatenate([X, vel * 10.0], axis=2)  # 속도는 값이 작아 스케일 맞춤
    raise ValueError(feature)


def random_yaw(X, gen):
    """학습 배치 증강: 창마다 무작위 각도(-180~180°)로 수직축(y) 회전.
    X: (B, T, F) torch, F = 3의 배수 (pos/vel: 관절별 x, y, z 묶음). 골반이 원점이라 그대로 회전.
    몸 방향을 '추정'하지 않고 모델이 모든 방향을 보게 만들어 각도에 둔감하게 함."""
    B, T, F = X.shape
    a = (torch.rand(B, generator=gen) * 2 - 1) * np.pi
    c, s = torch.cos(a).to(X), torch.sin(a).to(X)
    P = X.reshape(B, T, F // 3, 3)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    c, s = c[:, None, None], s[:, None, None]
    return torch.stack([c * x + s * z, y, -s * x + c * z], dim=-1).reshape(B, T, F)


# ------------------------------------------------------------------
# 평가 유틸
# ------------------------------------------------------------------
def predict_proba(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X).to(device)), dim=1).cpu().numpy()


def video_level(probs, y, groups):
    """창 확률을 영상별로 평균 → 영상 하나당 예측 하나."""
    vids = np.unique(groups)
    y_true = np.array([y[groups == v][0] for v in vids])
    y_pred = np.array([probs[groups == v].mean(0).argmax() for v in vids])
    return y_true, y_pred


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion(cm, names, title, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="exp0_baseline_mlp", help="실험 이름")
    parser.add_argument("--model", choices=["mlp", "gru", "cnn"], default="mlp")
    parser.add_argument("--feature", choices=["pos", "vel", "inv"], default="pos")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--note", default="", help="진단/바꾼 것 메모 (experiments.csv에 기록)")
    parser.add_argument("--seed", type=int, default=SEED, help="초기화·셔플 시드 (안정성 확인용)")
    parser.add_argument("--dataset", default="dataset",
                        help="data/ 아래 p2 출력 폴더 (예: dataset_view_left)")
    parser.add_argument("--aug_yaw", action="store_true",
                        help="학습 배치를 무작위 수직축 회전으로 증강 (pos/vel 특징만)")
    parser.add_argument("--ckpt", choices=["best", "last"], default="best",
                        help="checkpoints/<exp>.pth 로 남길 가중치 (p4가 사용). 기본 best = val 최고 epoch, "
                             "last = 마지막 epoch (실험 비교와 같은 기준)")
    args = parser.parse_args()
    if args.aug_yaw and args.feature not in ("pos", "vel"):
        parser.error("--aug_yaw는 pos/vel 특징에서만 의미가 있음")
    data_dir = ROOT / "data" / args.dataset

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    with open(data_dir / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    num_classes = len(labels)

    X_train = make_features(np.load(data_dir / "X_train.npy"), args.feature)
    y_train = np.load(data_dir / "y_train.npy")
    X_val = make_features(np.load(data_dir / "X_val.npy"), args.feature)
    y_val = np.load(data_dir / "y_val.npy")
    g_val = np.load(data_dir / "g_val.npy")

    seq_len, feat_dim = X_train.shape[1], X_train.shape[2]
    print(f"Input tensor: (B, {seq_len}, {feat_dim}) | train windows {len(X_train)}, "
          f"val windows {len(X_val)}, val videos {len(np.unique(g_val))}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    model = build_model(args.model, seq_len, feat_dim, num_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(model, f"\nParams: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = RESULT_DIR / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODEL_DIR / f"{args.exp}.pth"

    history = []
    best = {"val_acc": -1.0}
    aug_gen = torch.Generator().manual_seed(args.seed + 1)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss, tr_correct = 0.0, 0
        for X, y in train_loader:
            if args.aug_yaw:
                X = random_yaw(X, aug_gen)
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * len(y)
            tr_correct += (logits.argmax(1) == y).sum().item()

        model.eval()
        with torch.no_grad():
            logits = model(X_val_t)
            va_loss = criterion(logits, y_val_t).item()
            va_acc = (logits.argmax(1) == y_val_t).float().mean().item()

        tr_loss /= len(X_train)
        tr_acc = tr_correct / len(X_train)
        history.append([epoch, tr_loss, tr_acc, va_loss, va_acc])
        print(f"Epoch {epoch:02d}/{args.epochs} | Train Loss {tr_loss:.4f} Acc {tr_acc:.3f} | "
              f"Val Loss {va_loss:.4f} Acc {va_acc:.3f}")

        if va_acc > best["val_acc"]:
            best = {"val_acc": va_acc, "epoch": epoch, "train_acc": tr_acc, "val_loss": va_loss}
            torch.save({
                "state_dict": model.state_dict(),
                "model": args.model, "feature": args.feature,
                "seq_len": seq_len, "feat_dim": feat_dim, "labels": labels,
            }, ckpt_path)

    # ---- 마지막 epoch 모델로 검증 평가
    # 'best'는 val 점수로 epoch를 고르므로 val 정보가 선택에 쓰임.
    # val이 '처음 보는 각도'인 실험에서는 고르지 않은 마지막 epoch 값이 더 공정한 추정.
    probs_last = predict_proba(model, X_val, device)
    yt_l, yp_l = video_level(probs_last, y_val, g_val)
    last_win_acc = float((probs_last.argmax(1) == y_val).mean())
    last_video_acc = float((yt_l == yp_l).mean())
    cm_win_last = confusion(y_val, probs_last.argmax(1), num_classes)
    cm_vid_last = confusion(yt_l, yp_l, num_classes)
    np.savetxt(out_dir / "cm_val_window_last.csv", cm_win_last, fmt="%d", delimiter=",")
    np.savetxt(out_dir / "cm_val_video_last.csv", cm_vid_last, fmt="%d", delimiter=",")
    plot_confusion(cm_win_last, names, f"{args.exp} (val, window, last ep)",
                   out_dir / "confusion_val_window_last.png")

    # ---- 같은 모델을 '동작 구간 창'만으로도 평가 (p2가 a_val.npy를 만든 경우)
    # 학습 데이터 자르기 효과가 '모델이 나아짐'인지 '쉬운 평가'인지 나눠 보려는 용도
    last_win_acc_act = last_video_acc_act = float("nan")
    a_path = data_dir / "a_val.npy"
    if a_path.exists():
        a_val = np.load(a_path)
        pa, ya, ga = probs_last[a_val], y_val[a_val], g_val[a_val]
        yt_a, yp_a = video_level(pa, ya, ga)
        last_win_acc_act = float((pa.argmax(1) == ya).mean())
        last_video_acc_act = float((yt_a == yp_a).mean())
        np.savetxt(out_dir / "cm_val_window_last_active.csv",
                   confusion(ya, pa.argmax(1), num_classes), fmt="%d", delimiter=",")
        np.savetxt(out_dir / "cm_val_video_last_active.csv",
                   confusion(yt_a, yp_a, num_classes), fmt="%d", delimiter=",")
        # 영상별 창 예측 (시간 순) → 어느 구간에서 틀리는지 분석용
        np.savez(out_dir / "val_window_preds_last.npz", probs=probs_last, y=y_val,
                 g=g_val, active=a_val)

    last_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # ---- 최고 모델로 검증 평가 (창 단위 + 영상 단위)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    probs = predict_proba(model, X_val, device)
    yt_v, yp_v = video_level(probs, y_val, g_val)
    video_acc = float((yt_v == yp_v).mean())
    cm_win = confusion(y_val, probs.argmax(1), num_classes)
    cm_vid = confusion(yt_v, yp_v, num_classes)
    plot_confusion(cm_vid, names, f"{args.exp} (val, video)", out_dir / "confusion_val.png")
    plot_confusion(cm_win, names, f"{args.exp} (val, window)", out_dir / "confusion_val_window.png")
    np.savetxt(out_dir / "cm_val_window_best.csv", cm_win, fmt="%d", delimiter=",")
    np.savetxt(out_dir / "cm_val_video_best.csv", cm_vid, fmt="%d", delimiter=",")
    with open(out_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(names, f)

    # ---- 학습 곡선
    with open(out_dir / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        w.writerows(history)
    h = np.array(history)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].plot(h[:, 0], h[:, 1], label="train")
    axes[0].plot(h[:, 0], h[:, 3], label="val")
    axes[0].set_title("Loss")
    axes[1].plot(h[:, 0], h[:, 2], label="train")
    axes[1].plot(h[:, 0], h[:, 4], label="val")
    axes[1].set_title("Accuracy (window)")
    for a in axes:
        a.set_xlabel("epoch")
        a.legend()
    fig.suptitle(args.exp)
    fig.tight_layout()
    fig.savefig(out_dir / "curve.png", dpi=150)
    plt.close(fig)

    # ---- 실험 표에 한 줄 추가
    summary_path = RESULT_DIR / "experiments.csv"
    header = ["exp", "dataset", "model", "feature", "input_shape", "params", "epochs", "lr",
              "best_epoch", "train_acc", "val_window_acc", "val_video_acc",
              "last_val_window_acc", "last_val_video_acc",
              "last_val_window_acc_active", "last_val_video_acc_active", "note"]
    row = dict(zip(header, [args.exp, args.dataset, args.model, args.feature,
                            f"(B,{seq_len},{feat_dim})", n_params, args.epochs, args.lr,
                            best["epoch"], f"{best['train_acc']:.3f}", f"{best['val_acc']:.3f}",
                            f"{video_acc:.3f}", f"{last_win_acc:.3f}", f"{last_video_acc:.3f}",
                            f"{last_win_acc_act:.3f}", f"{last_video_acc_act:.3f}",
                            args.note]))
    old_rows = []
    if summary_path.exists():   # 이전 형식(열이 적은) 파일도 새 열 이름으로 다시 씀
        with open(summary_path, newline="", encoding="utf-8-sig") as f:
            old_rows = list(csv.DictReader(f))
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in header} for r in old_rows)
        w.writerow(row)

    print("\nTraining completed.")
    print(f"Best epoch {best['epoch']} | val window acc {best['val_acc']:.3f} | "
          f"val video acc {video_acc:.3f}")
    print(f"Last epoch {args.epochs} | val window acc {last_win_acc:.3f} | "
          f"val video acc {last_video_acc:.3f}")
    print(f"Last epoch, active windows only | val window acc {last_win_acc_act:.3f} | "
          f"val video acc {last_video_acc_act:.3f}")
    print("Confusion (val, window) rows=true, cols=pred", names)
    print(cm_win)

    if args.ckpt == "last":   # p4가 읽을 가중치를 마지막 epoch로 교체
        ckpt["state_dict"] = last_state
        ckpt["epoch"] = args.epochs
        torch.save(ckpt, ckpt_path)
    print(f"Saved → {ckpt_path} ({args.ckpt} epoch weights), {out_dir}")


if __name__ == "__main__":
    main()
