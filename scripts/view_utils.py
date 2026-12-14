"""
카메라 각도 정규화: 영상마다 몸 방향(yaw)을 같은 방향으로 돌림 (p2, p4 공용)

문제: MediaPipe world 좌표는 엉덩이가 원점이지만 축 방향은 카메라 기준.
      → 같은 동작도 정면/좌/우에서 찍으면 몸 전체가 수직축으로 돌아간 좌표가 됨.
처리: 영상 처음 REF_FRAMES 프레임의 골반 선(왼쪽→오른쪽 엉덩이)을 수평면(x-z)에서 구해
      그 방향이 +x 축이 되도록 영상 전체를 수직축(y, 위쪽) 기준으로 한 번 회전.
      - 영상당 각도 1개: 매 프레임 돌리면 타격·투구의 몸통 회전 자체가 지워짐
      - 처음 프레임만 사용: 실시간 데모에서도 시작 0.5초만 보면 계산 가능
입력 좌표: p2 load_raw_keypoints 출력 (T, 33, 3) = [x, -y(위쪽 +), z]
"""
import numpy as np

L_HIP, R_HIP = 23, 24
REF_FRAMES = 15   # 0.5 s @ 30 fps


def yaw_angle(motion, ref_frames=REF_FRAMES):
    v = (motion[:ref_frames, R_HIP] - motion[:ref_frames, L_HIP]).mean(0)
    return float(np.arctan2(v[2], v[0]))


def yaw_align(motion, ref_frames=REF_FRAMES):
    """(T, 33, 3) → 같은 모양, 처음 골반 선이 +x를 향하도록 y축 회전."""
    a = yaw_angle(motion, ref_frames)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=motion.dtype)  # (cos a, ·, sin a) → +x
    return motion @ R.T
