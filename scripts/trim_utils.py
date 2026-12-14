"""
정지 구간 판별 (p2 학습 데이터 자르기, 분석 그림에서 공용)

움직임 에너지 = 양 손목 + 양 발목(15, 16, 27, 28)의 프레임 간 이동 거리 평균 (m/frame), 9프레임 이동평균
영상마다 자기 기준으로 임계값을 정함 (영상마다 잡음 수준·동작 세기가 달라서 고정값은 안 맞음):
    floor = 하위 10% 값 (가만히 있을 때의 떨림)
    peak  = 상위 1% 값 (가장 큰 움직임)
    thr   = floor + RATIO * (peak - floor)
thr를 처음 넘는 프레임 ~ 마지막으로 넘는 프레임을 '동작 구간'으로 보고 앞뒤 PAD 프레임 여유를 둠.
중간의 잠깐 멈춘 부분은 자르지 않음 (앞뒤 정지 구간만 제거).

RATIO = 0.25 는 9개 영상의 에너지 곡선을 눈으로 보고 정함 (검증 정확도로 고르지 않음).
  0.35 에서는 batter_front 의 스윙 준비 동작이 잘려 나감.
"""
import numpy as np

ENERGY_JOINTS = [15, 16, 27, 28]   # L/R wrist, L/R ankle
SMOOTH = 9
RATIO = 0.25
PAD = 15                            # 0.5 s @ 30 fps
MIN_LEN = 30                        # 창 하나(SEQ_LENGTH) 이상은 남김


def motion_energy(motion):
    """motion (T, 33, 3) → (T,) m/frame"""
    sp = np.linalg.norm(np.diff(motion[:, ENERGY_JOINTS], axis=0), axis=2).mean(1)
    sp = np.r_[sp[0], sp]
    return np.convolve(sp, np.ones(SMOOTH) / SMOOTH, mode="same")


def active_range(motion, ratio=RATIO, pad=PAD, min_len=MIN_LEN):
    """동작 구간 [start, end) 와 판단에 쓴 값들 반환."""
    e = motion_energy(motion)
    lo, hi = np.percentile(e, 10), np.percentile(e, 99)
    thr = lo + ratio * (hi - lo)
    act = np.where(e > thr)[0]
    T = len(motion)
    if len(act) == 0:
        return 0, T, dict(energy=e, thr=thr)
    s, t = max(0, act[0] - pad), min(T, act[-1] + 1 + pad)
    if t - s < min_len:                         # 너무 짧으면 가운데 기준으로 늘림
        c = (s + t) // 2
        s = max(0, min(c - min_len // 2, T - min_len))
        t = min(T, s + min_len)
    return int(s), int(t), dict(energy=e, thr=thr)
