# -*- coding: utf-8 -*-
"""康复评分与计数引擎的测试。

    python -m pytest gesture/tests -q
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rehab_engine as RE          # noqa: E402
import rehab_profile as RP         # noqa: E402
import train as T                  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
PROFILE = None


def setUpModule():
    global PROFILE
    PROFILE = RP.build()


def _rows(label, n=8):
    X, y, _ = T.load(str(HERE / "data" / "gesture_data.csv"))
    X = T.align_rows(X)
    return X[np.where(y == label)[0]][:n]


def _best_row(label):
    """取该类里最像自己（worst 最高）的一帧，避免测试依赖随机样本。"""
    X, y, _ = T.load(str(HERE / "data" / "gesture_data.csv"))
    X = T.align_rows(X)
    rows = X[np.where(y == label)[0]][:20]
    action = {"张开": "全张开", "握拳": "握拳"}[label]
    info = PROFILE["actions"][action]
    tpl = np.array(info["template"], np.float32)
    sg = np.array(info["sigma"], np.float32)
    return max(rows, key=lambda f: RP.score_detail(f, tpl, sg)["worst"])


class TestEvaluate(unittest.TestCase):
    def test_right_action_passes(self):
        row = _best_row("张开")
        r = RE.evaluate(row, "全张开", PROFILE)
        self.assertTrue(r["passed"], f"全张开样本被判未达标：{r}")

    def test_wrong_action_fails(self):
        row = _best_row("握拳")
        r = RE.evaluate(row, "全张开", PROFILE)
        self.assertFalse(r["passed"], f"握拳被当成全张开通过：{r}")

    def test_hint_names_worst_finger(self):
        row = _best_row("握拳")
        r = RE.evaluate(row, "全张开", PROFILE)
        self.assertIn(r["worst_finger"], RE.hint(r))


class TestRepCounter(unittest.TestCase):
    def test_counts_after_hold(self):
        c = RE.RepCounter()
        ts = 0
        for _ in range(10):                 # 达标 600ms > hold 500ms
            ts += 60
            c.feed(ts, True)
        self.assertEqual(c.count, 1)

    def test_no_count_when_short_hold(self):
        c = RE.RepCounter()
        ts = 0
        for _ in range(3):                  # 只有 180ms
            ts += 60
            c.feed(ts, True)
        self.assertEqual(c.count, 0)

    def test_continuous_hold_counts_once(self):
        c = RE.RepCounter()
        ts = 0
        for _ in range(40):                 # 一直达标，不该反复计数
            ts += 60
            c.feed(ts, True)
        self.assertEqual(c.count, 1)

    def test_requires_release_before_next_rep(self):
        c = RE.RepCounter()
        ts = 0
        for _ in range(10):
            ts += 60
            c.feed(ts, True)
        for _ in range(20):                 # 冷却过后也没松开：不再计数
            ts += 60
            c.feed(ts, True)
        self.assertEqual(c.count, 1)


class TestCycleCounter(unittest.TestCase):
    def test_counts_open_fist_open(self):
        c = RE.CycleCounter(confirm_frames=2)
        seq = (["open"] * 2 + ["fist"] * 2) * 2 + ["open"] * 2
        for state in seq:
            c.feed(state == "open", state == "fist")
        self.assertEqual(c.count, 2)        # fist->open 发生了两次

    def test_single_state_never_counts(self):
        c = RE.CycleCounter(confirm_frames=2)
        for _ in range(10):
            c.feed(True, False)
        self.assertEqual(c.count, 0)

    def test_hysteresis_ignores_single_frame_noise(self):
        c = RE.CycleCounter(confirm_frames=3)
        seq = ["open"] * 3 + ["fist"] * 1 + ["open"] * 3
        for state in seq:
            c.feed(state == "open", state == "fist")
        self.assertEqual(c.count, 0)        # 单帧抖动不足以切换状态


if __name__ == "__main__":
    unittest.main(verbosity=2)
