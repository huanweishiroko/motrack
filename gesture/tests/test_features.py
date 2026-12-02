# -*- coding: utf-8 -*-
"""特征归一化的不变量测试。

只测「数学性质」，不测准确率——准确率随数据变，不变量不该变。
    python -m pytest gesture/tests -q
    python -m unittest discover -s gesture/tests -v
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gesture_features import extract, decide_mirror   # noqa: E402

W, H = 640, 480
MIN_PX = 80.0


def make_hand():
    """造一只形状固定、掌长 96px 的手（归一化坐标）。"""
    pts = np.zeros((21, 3), np.float32)
    pts[0] = (0.50, 0.70, 0)                       # 腕
    for i, p in enumerate([(0.44, 0.66), (0.40, 0.63), (0.37, 0.60), (0.35, 0.58)], 1):
        pts[i] = (*p, 0)                           # 拇指 1-4
    chain = [(0.47, 0.53), (0.47, 0.46), (0.47, 0.40), (0.47, 0.35),   # 食指
             (0.50, 0.50), (0.50, 0.42), (0.50, 0.35), (0.50, 0.29),   # 中指
             (0.53, 0.52), (0.53, 0.45), (0.53, 0.39), (0.53, 0.34),   # 无名指
             (0.56, 0.55), (0.56, 0.49), (0.56, 0.44), (0.56, 0.40)]   # 小指
    for i, (x, y) in enumerate(chain, start=5):
        pts[i] = (x, y, 0)
    return pts


class TestExtract(unittest.TestCase):
    def test_dim(self):
        feat = extract(make_hand(), W, H, min_hand_px=MIN_PX)
        self.assertIsNotNone(feat)
        self.assertEqual(feat.shape, (42,))
        self.assertEqual(feat.dtype, np.float32)

    def test_translation_invariance(self):
        """整只手在画面里平移，特征必须不变。"""
        a = extract(make_hand(), W, H, min_hand_px=MIN_PX)
        shifted = make_hand()
        shifted[:, 0] += 0.08
        shifted[:, 1] -= 0.06
        b = extract(shifted, W, H, min_hand_px=MIN_PX)
        self.assertLess(float(np.abs(a - b).max()), 1e-4)

    def test_scale_invariance(self):
        """手离远一点（掌长 96 -> 86px），特征必须不变。"""
        a = extract(make_hand(), W, H, min_hand_px=MIN_PX)
        hand = make_hand()
        hand[:, :2] = wrist_scale(hand[:, :2], 0.9)
        b = extract(hand, W, H, min_hand_px=MIN_PX)
        self.assertLess(float(np.abs(a - b).max()), 1e-4)

    def test_gate_rejects_far_hand(self):
        """掌长 38px < 80px 门控：返回 None，而不是给出一个尺度爆炸的向量。"""
        hand = make_hand()
        hand[:, :2] = wrist_scale(hand[:, :2], 0.4)
        self.assertIsNone(extract(hand, W, H, min_hand_px=MIN_PX))

    def test_mirror_matches_feature_flip(self):
        """extract(mirror=True) 等价于「先算特征、再把 x 分量取反」。"""
        a = extract(make_hand(), W, H, min_hand_px=MIN_PX, mirror=True)
        b = extract(make_hand(), W, H, min_hand_px=MIN_PX)
        b = b.reshape(-1, 2)
        b[:, 0] *= -1
        self.assertLess(float(np.abs(a - b.reshape(-1)).max()), 1e-5)


class TestDecideMirror(unittest.TestCase):
    def test_other_hand_is_mirrored(self):
        self.assertEqual(decide_mirror("Right", 0.95, train_side="left"), (True, True))

    def test_same_hand_not_mirrored(self):
        self.assertEqual(decide_mirror("left", 0.95, train_side="left"), (False, True))

    def test_low_confidence_does_not_guess(self):
        """判不准时不许猜方向——翻反了会把类别整体翻错。"""
        self.assertEqual(decide_mirror("Right", 0.55, train_side="left"), (False, False))


class TestMirrorFeatures(unittest.TestCase):
    def test_train_mirror_negates_x(self):
        train = _import_train()
        X = np.arange(8, dtype=np.float32).reshape(2, 4)
        Y = train.mirror_features(X)
        np.testing.assert_allclose(Y[:, 0::2], -X[:, 0::2])
        np.testing.assert_allclose(Y[:, 1::2], X[:, 1::2])


def wrist_scale(xy, k):
    wrist = xy[0].copy()
    return (xy - wrist) * k + wrist


def _import_train():
    import train
    return train


if __name__ == "__main__":
    unittest.main(verbosity=2)
