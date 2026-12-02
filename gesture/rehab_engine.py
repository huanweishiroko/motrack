# -*- coding: utf-8 -*-
"""康复训练的评分与计数引擎（纯函数 + 两个状态机，不碰摄像头）。

职责：
  1. evaluate()      一帧特征 -> 分数、逐指得分、是否达标
  2. RepCounter      单个动作的重复计数（保持 + 冷却，防抖防重复）
  3. CycleCounter    张握循环计数（开 -> 握 -> 开 记 1 次）

为什么不用「几何伸展度」：
  实测 21 点算出的 reach/chain 比值在「张开」和「握拳」两类的分布重叠严重
  （握拳样本 95 分位仍可达 2.1），单靠比值判手指伸直不可靠。
  改用「相对模板的逐维偏离」按手指聚合成 0–100 分——同一个量既能判达标，
  也能直接生成提示文本（"中指偏 18 分"）。

自检：
    python rehab_engine.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import rehab_profile as RP

HERE = os.path.dirname(os.path.abspath(__file__))
PROFILE = os.path.join(HERE, "data", "rehab_profile.json")

PASS_MIN = 65.0      # 最差手指得分下限（与 rehab_profile 保持一致）
HOLD_MS = 500        # 连续达标多久算完成一次
COOLDOWN_MS = 800    # 计数后多久内不重复计数


# ---------------------------------------------------------------- 评分
def load_profile(path: str = PROFILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate(feat: np.ndarray, action: str, profile: dict) -> dict:
    """一帧 42 维特征 -> 评分结果。

    返回 {action, score, fingers, worst, worst_finger, passed}
    """
    info = profile["actions"][action]
    template = np.asarray(info["template"], np.float32)
    sigma = np.asarray(info["sigma"], np.float32)
    detail = RP.score_detail(feat, template, sigma)
    detail.update(action=action, passed=detail["worst"] >= PASS_MIN)
    return detail


def hint(result: dict) -> str:
    """给用户的一句话提示：只说最差的那根手指。"""
    if result["passed"]:
        return "保持住"
    f, s = result["worst_finger"], result["worst"]
    return f"{f}再伸直一点" if s < 50 else f"{f}还差一点"


# ---------------------------------------------------------------- 计数：单动作
class RepCounter:
    """单动作重复计数。

    状态流转：
        IDLE     --达标--> HOLDING
        HOLDING  --持续 hold_ms--> 记一次，进 COOLDOWN
        HOLDING  --不达标--> IDLE（保持时间清零）
        COOLDOWN --冷却结束且已松开--> IDLE

    为什么要有 COOLDOWN：手在阈值附近抖动会反复"达标"，冷却能把抖动滤掉。
    为什么必须"松开"才回到 IDLE：否则一直保持达标状态会被连续计数。
    """

    def __init__(self, hold_ms: int = HOLD_MS, cooldown_ms: int = COOLDOWN_MS):
        self.hold_ms = hold_ms
        self.cooldown_ms = cooldown_ms
        self.state = "IDLE"
        self.hold_start = 0
        self.cooldown_start = 0
        self.count = 0

    def reset(self):
        """换动作时清空状态（计数归零、状态回 IDLE）。"""
        self.state = "IDLE"
        self.hold_start = 0
        self.cooldown_start = 0
        self.count = 0

    def feed(self, ts_ms: int, passed: bool) -> bool:
        """喂一帧，返回这一帧是否触发了一次计数。"""
        if self.state == "IDLE":
            if passed:
                self.state, self.hold_start = "HOLDING", ts_ms
        elif self.state == "HOLDING":
            if not passed:
                self.state = "IDLE"
            elif ts_ms - self.hold_start >= self.hold_ms:
                self.count += 1
                self.state, self.cooldown_start = "WAIT_RELEASE", ts_ms
                return True
        else:  # WAIT_RELEASE：必须「已松开」且「冷却结束」才接受下一次达标
            if not passed and ts_ms - self.cooldown_start >= self.cooldown_ms:
                self.state = "IDLE"
        return False


# ---------------------------------------------------------------- 计数：张握
class CycleCounter:
    """张握循环计数：开 -> 握 -> 开 = 1 次。

    用两态 + 迟滞：必须连续 n 帧都判为同一态才切换，避免中间态来回跳。
    """

    def __init__(self, confirm_frames: int = 3):
        self.confirm = confirm_frames
        self.state = None          # "open" / "fist"
        self.votes = {"open": 0, "fist": 0}
        self.count = 0

    def feed(self, is_open: bool, is_fist: bool) -> bool:
        cur = "open" if is_open else ("fist" if is_fist else None)
        if cur is None:
            self.votes = {"open": 0, "fist": 0}
            return False

        self.votes[cur] += 1
        self.votes["fist" if cur == "open" else "open"] = 0
        if self.votes[cur] < self.confirm or cur == self.state:
            return False

        prev = self.state
        self.state = cur
        self.votes = {"open": 0, "fist": 0}
        if prev == "fist" and cur == "open":     # 握完张开 = 一次完整循环
            self.count += 1
            return True
        return False


# ---------------------------------------------------------------- 自检
def _demo():
    """用已采集的静态样本拼出时序，验证两个计数器。"""
    import train as T

    X, y, _ = T.load(os.path.join(HERE, "data", "gesture_data.csv"))
    X = T.align_rows(X)
    profile = load_profile()

    open_rows = X[np.where(y == "张开")[0]][:12]
    fist_rows = X[np.where(y == "握拳")[0]][:12]

    print(f"用例数据：张开 {len(open_rows)} 帧、握拳 {len(fist_rows)} 帧")

    # ---- 用例 1：做「全张开」，保持计数 ----
    counter = RepCounter()
    ts = 0
    events = []
    # 12 帧达标（约 700ms）-> 应计 1 次；然后 3 帧不达标松开；再 12 帧 -> 第 2 次
    for group in range(2):
        for row in open_rows:
            r = evaluate(row, "全张开", profile)
            ts += 60
            if counter.feed(ts, r["passed"]):
                events.append((ts, counter.count))
        for _ in range(15):                     # 松开约 900ms：超过冷却 800ms
            ts += 60
            counter.feed(ts, False)
    print(f"\n[用例1] 全张开 ×2 轮 => 计数 {counter.count}（期望 2），事件 {events}")

    # ---- 用例 2：做错了不给分（拿握拳当全张开）----
    counter = RepCounter()
    ts = 0
    for row in fist_rows:
        ts += 60
        counter.feed(ts, evaluate(row, "全张开", profile)["passed"])
    print(f"[用例2] 握拳冒充全张开 => 计数 {counter.count}（期望 0）")

    # ---- 用例 3：张握循环 ----
    cyc = CycleCounter()
    ts = 0
    got = 0
    for _ in range(3):                          # 3 个循环：开3帧 -> 握3帧 -> 开3帧 ... 结尾再多开一次
        for row in open_rows[:3]:
            got += cyc.feed(evaluate(row, "全张开", profile)["passed"],
                            evaluate(row, "握拳", profile)["passed"])
        for row in fist_rows[:3]:
            got += cyc.feed(evaluate(row, "全张开", profile)["passed"],
                            evaluate(row, "握拳", profile)["passed"])
    for row in open_rows[:3]:
        got += cyc.feed(evaluate(row, "全张开", profile)["passed"],
                        evaluate(row, "握拳", profile)["passed"])
    print(f"[用例3] 开-握 交替 3 轮 + 末次张开 => 循环 {cyc.count}（期望 3）")

    # ---- 用例 4：抖动不该重复计数 ----
    counter = RepCounter()
    ts = 0
    r = evaluate(open_rows[0], "全张开", profile)
    for i in range(40):                         # 连续 40 帧都达标，不该反复计数
        ts += 60
        counter.feed(ts, r["passed"])
    print(f"[用例4] 持续达标 40 帧 => 计数 {counter.count}（期望 1）")


if __name__ == "__main__":
    _demo()
