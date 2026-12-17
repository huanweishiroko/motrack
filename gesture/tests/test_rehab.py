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

    def test_release_on_hand_switch_counts_next_rep(self):
        """左右手快切：右手刚计完，换左手（release）后保持 500ms 就该计上。"""
        c = RE.RepCounter()
        ts = 0
        for _ in range(10):                 # 右手保持 600ms → 第 1 次
            ts += 60
            c.feed(ts, True)
        self.assertEqual(c.count, 1)
        c.release()                         # 换手：检测到手变了
        for _ in range(10):                 # 左手从第 1 个达标帧起保持满 500ms → 第 2 次
            ts += 60
            c.feed(ts, True)
        self.assertEqual(c.count, 2)

    def test_release_keeps_count(self):
        c = RE.RepCounter()
        c.count = 4
        c.state = "WAIT_RELEASE"
        c.release()
        self.assertEqual(c.count, 4)
        self.assertEqual(c.state, "IDLE")

    def test_short_flicker_does_not_reset_hold(self):
        """保持中途一帧抖动（≤ grace）不把累计清零。"""
        c = RE.RepCounter()
        ts = 0
        for ok in [True] * 5 + [False] + [True] * 10:
            ts += 60
            c.feed(ts, ok)
        self.assertEqual(c.count, 1)

    def test_long_drop_resets_hold(self):
        """不达标持续超过 grace：本次保持作废，重新计时。"""
        c = RE.RepCounter()
        ts = 0
        for _ in range(5):
            ts += 60
            c.feed(ts, True)                 # 累计 240ms
        for _ in range(5):
            ts += 60
            c.feed(ts, False)                # 持续 300ms > grace → 作废
        self.assertEqual(c.state, "IDLE")
        for _ in range(8):
            ts += 60
            c.feed(ts, True)                 # 重新累计 420ms < 500ms
        self.assertEqual(c.count, 0)

    def test_pass_min_single_source(self):
        """阈值只有在 rehab_profile 定义一份，引擎引用它。"""
        self.assertIs(RE.PASS_MIN, RP.PASS_MIN)
        self.assertIs(RE.RELEASE_MIN, RP.RELEASE_MIN)

    def test_oscillation_around_pass_line_does_not_recount(self):
        """分数在 85 上下抖（掉到 84 又回到 95）不该算成新的一次。"""
        c = RE.RepCounter()
        ts = 0
        for _ in range(10):                       # 达标 600ms → 第 1 次
            ts += 60
            c.feed(ts, True, 96.0)
        self.assertEqual(c.count, 1)
        for _ in range(40):                       # 84~96 之间来回抖 2.4 秒
            ts += 60
            sc = 96.0 if (ts // 60) % 2 else 84.0
            c.feed(ts, sc >= 85.0, sc)
        self.assertEqual(c.count, 1)

    def test_below_release_line_then_pass_counts_again(self):
        """真的松开（掉到 70 以下）再达标 → 计第 2 次。"""
        c = RE.RepCounter()
        ts = 0
        for _ in range(10):
            ts += 60
            c.feed(ts, True, 96.0)
        self.assertEqual(c.count, 1)
        for _ in range(3):                        # 松手：分数掉到 40
            ts += 60
            c.feed(ts, False, 40.0)
        for _ in range(12):                       # 重新达标（含冷却后的 500ms 保持）
            ts += 60
            c.feed(ts, True, 96.0)
        self.assertEqual(c.count, 2)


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
