# -*- coding: utf-8 -*-
"""从已采集样本算出「标准姿态模板 + 逐维容差」，供康复评分使用。

思路：每类 400 条样本本身就是这个动作的分布。
      均值 = 标准姿态，标准差 = 这个动作允许的抖动。
      评分时看「偏离了多少个 σ」，而不是「分类对不对」。

产物：data/rehab_profile.json
    {
      "feature": "v2-42", "align": true,
      "actions": {
        "张开": {"template": [42 floats], "tolerance": [42 floats], "n": 400},
        ...
      }
    }

自检（同时输出可读性矩阵，看模板是否真的分得开）：
    python rehab_profile.py
"""
from __future__ import annotations

import json
import os

import numpy as np

import train as T

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "gesture_data.csv")
OUT = os.path.join(HERE, "data", "rehab_profile.json")

# 康复动作 -> 现有类别。只挑临床常见、且我们判得准的 5 个。
ACTIONS = {
    "全张开": "张开",
    "握拳": "握拳",
    "捏合": "OK",
    "单指伸": "食指",
    "比耶": "比耶",
}

TOL_SIGMA = 1.5      # 容差 = 1.5σ：用来判「这根手指是否在范围内」（提示用）
DEAD_SIGMA = 1.0     # 1σ 内算自然抖动，不扣分
PENALTY_SPAN = 3.0   # 超过 1σ 后按 3σ 线性扣到 0（4σ 归零）
TOL_FLOOR = 0.02     # σ 下限：某些维方差极小，过窄会让正常人也被判错
PASS_MIN = 85.0      # 最差手指得分低于它 → 本次动作不算完成
RELEASE_MIN = 70.0   # 低于它才算「真的松开」；两次计数之间必须掉到这个分数以下

# 每根手指占的点索引（不含腕 0）
FINGERS = {
    "拇指": [1, 2, 3, 4],
    "食指": [5, 6, 7, 8],
    "中指": [9, 10, 11, 12],
    "无名指": [13, 14, 15, 16],
    "小指": [17, 18, 19, 20],
}


def score_detail(feat: np.ndarray, template: np.ndarray, sigma: np.ndarray) -> dict:
    """0–100 的逐维得分，再按手指聚合。

    扣分规则（校准后）：
        dev = |x - μ| / σ
        dev ≤ 1   → 不扣分（属于这个动作的自然抖动，标准动作也该有 1σ 的偏差）
        dev > 1   → 按 (dev - 1) / 3 线性扣分，4σ 处归零
    这样「自己采的标准动作」平均约 94 分——分数才有区分度，
    不会出现「动作标准却只有 77 分」的困惑。

    **为什么要有 worst**：均值会把单指错误稀释掉。握拳（四指屈）拿去和单指伸模板比，
    四根手指都"对"，均值仍有 80 分——但食指明显没伸直。
    所以「是否完成」看最差的那根手指，而不是平均分。
    """
    dev = np.abs(feat - template) / sigma
    penalty = np.clip((dev - DEAD_SIGMA) / PENALTY_SPAN, 0.0, 1.0)
    per_dim = (1.0 - penalty) * 100
    fingers = {}
    for name, pts in FINGERS.items():
        idx = [2 * p + k for p in pts for k in (0, 1)]
        fingers[name] = round(float(per_dim[idx].mean()), 1)
    worst = min(fingers, key=fingers.get)
    return {
        "score": round(float(per_dim.mean()), 1),
        "fingers": fingers,
        "worst_finger": worst,
        "worst": fingers[worst],
    }


def score_one(feat: np.ndarray, template: np.ndarray, sigma: np.ndarray) -> float:
    """只要总分时的快捷方式。"""
    return score_detail(feat, template, sigma)["score"]


def build() -> dict:
    X, y, _ = T.load(DATA)
    X = T.align_rows(X)                      # 与推理端一致：旋转归一化
    actions = {}
    for action, label in ACTIONS.items():
        idx = np.where(y == label)[0]
        if len(idx) < 50:
            print(f"[skip] {action}({label}) 样本太少：{len(idx)}")
            continue
        Xc = X[idx]
        template = Xc.mean(axis=0)
        sigma = np.maximum(Xc.std(axis=0), TOL_FLOOR)
        actions[action] = {
            "label": label,
            "template": [round(float(v), 5) for v in template],
            "sigma": [round(float(v), 5) for v in sigma],
            "tolerance": [round(float(v) * TOL_SIGMA, 5) for v in sigma],
            "n": int(len(idx)),
        }
    return {
        "feature": "v2-42",
        "align": True,
        "tolerance_sigma": TOL_SIGMA,
        "tolerance_floor": TOL_FLOOR,
        "actions": actions,
    }


def self_check(profile: dict) -> str:
    """行 = 某个动作的样本，列 = 某个动作的模板。

    对角线（自己的模板打自己的样本）应该最高；非对角线说明两个动作有多像。
    """
    X, y, _ = T.load(DATA)
    X = T.align_rows(X)
    names = list(profile["actions"])
    templates = [np.array(profile["actions"][n]["template"], np.float32) for n in names]
    sigmas = [np.array(profile["actions"][n]["sigma"], np.float32) for n in names]

    matrix = np.zeros((len(names), len(names)))
    passes = np.zeros((len(names), len(names)))
    for i, name in enumerate(names):
        Xc = X[np.where(y == profile["actions"][name]["label"])[0]][:200]
        for j in range(len(names)):
            details = [score_detail(f, templates[j], sigmas[j]) for f in Xc]
            matrix[i, j] = np.mean([d["score"] for d in details])
            passes[i, j] = np.mean([d["worst"] >= PASS_MIN for d in details]) * 100

    lines = ["行=样本所属动作，列=评分用的模板", ""]
    lines.append("【平均分】（对角线应最高）")
    lines.append(" " * 10 + "".join(f"{n:<9}" for n in names))
    for i, name in enumerate(names):
        lines.append(f"{name:<9} " + "".join(f"{matrix[i, j]:<9.1f}" for j in range(len(names))))

    lines.append("")
    lines.append(f"【判定通过率 %】（最差手指 ≥ {PASS_MIN:g} 才算完成；对角线应接近 100）")
    lines.append(" " * 10 + "".join(f"{n:<9}" for n in names))
    for i, name in enumerate(names):
        lines.append(f"{name:<9} " + "".join(f"{passes[i, j]:<9.0f}" for j in range(len(names))))

    diag_pass = np.diag(passes)
    off = passes.copy()
    np.fill_diagonal(off, -1)
    lines.append("")
    lines.append(f"对角线通过率均值 {diag_pass.mean():.0f}%｜最强误通过 {off.max():.0f}%"
                 f"（{names[int(np.unravel_index(off.argmax(), off.shape)[0])]} 被当成 "
                 f"{names[int(np.unravel_index(off.argmax(), off.shape)[1])]}）")
    return "\n".join(lines)


def main():
    profile = build()
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)
    n = len(profile["actions"])
    print(f"已写出 {OUT}：{n} 个动作")
    for action, info in profile["actions"].items():
        print(f"  {action:<6} ← 类别 {info['label']:<4} n={info['n']}")
    print()
    print(self_check(profile))


if __name__ == "__main__":
    main()
