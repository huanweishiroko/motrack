# -*- coding: utf-8 -*-
"""康复训练的数据落盘：SQLite。

三件事：
  1. 一次训练 = 一个 session（开始 / 结束）
  2. 每完成一次动作 = 一条 rep
  3. 训练结束出报告；报告能导出 CSV 给治疗师

全部本地，不上传。视频不落盘，只存几何量（分数、逐指得分、次数）。
"""
from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
DB_PATH = os.path.join(DATA_DIR, "rehab.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at   TEXT NOT NULL,
    ended_at     TEXT,
    hand         TEXT,              -- left / right / None(自动)
    affected     TEXT,              -- 患侧：left / right / None
    plan_json    TEXT NOT NULL      -- {"actions": [...], "target_reps": 10}
);

CREATE TABLE IF NOT EXISTS reps (
    rep_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(session_id),
    action       TEXT NOT NULL,
    hand         TEXT,             -- left / right：这一下用的是哪只手
    score        REAL NOT NULL,
    worst_finger TEXT,
    worst        REAL,
    fingers_json TEXT,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rep_session ON reps(session_id, action);
"""


def connect(path: str = DB_PATH) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    # 老库迁移：reps 表没有 hand 列就补上（已有记录 hand 为 NULL）
    cols = {r[1] for r in conn.execute("PRAGMA table_info(reps)")}
    if "hand" not in cols:
        conn.execute("ALTER TABLE reps ADD COLUMN hand TEXT")
        conn.commit()
    return conn


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------------------------------------------------------------- 写入
def create_session(actions: list[str], target_reps: int = 10,
                   hand: str | None = None, affected: str | None = None) -> int:
    conn = connect()
    try:
        cur = conn.execute(
            "INSERT INTO sessions (started_at, hand, affected, plan_json) VALUES (?,?,?,?)",
            (_now(), hand, affected,
             json.dumps({"actions": actions, "target_reps": target_reps}, ensure_ascii=False)))
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def add_rep(session_id: int, action: str, score: float, worst_finger: str,
            worst: float, fingers: dict, hand: str | None = None) -> None:
    conn = connect()
    try:
        conn.execute(
            "INSERT INTO reps (session_id, action, hand, score, worst_finger, worst, "
            "fingers_json, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (session_id, action, hand, round(float(score), 1), worst_finger,
             round(float(worst), 1), json.dumps(fingers, ensure_ascii=False), _now()))
        conn.commit()
    finally:
        conn.close()


def finish_session(session_id: int) -> None:
    conn = connect()
    try:
        conn.execute("UPDATE sessions SET ended_at = ? WHERE session_id = ? AND ended_at IS NULL",
                     (_now(), session_id))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- 读取
def report(session_id: int) -> dict:
    """按动作聚合：次数、平均分、最差动作、疲劳指数。"""
    conn = connect()
    try:
        s = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if s is None:
            return {"error": f"没有 session {session_id}"}
        rows = conn.execute(
            "SELECT action, hand, score, worst, created_at FROM reps "
            "WHERE session_id = ? ORDER BY rep_id", (session_id,)).fetchall()
    finally:
        conn.close()

    plan = json.loads(s["plan_json"])
    by_action: dict[str, list[dict]] = {}
    for r in rows:
        by_action.setdefault(r["action"], []).append(dict(r))

    actions = []
    for name, items in by_action.items():
        scores = [i["score"] for i in items]
        head = scores[: max(1, len(scores) // 3)]
        tail = scores[-max(1, len(scores) // 3):]
        actions.append({
            "action": name,
            "reps": len(items),
            "avg_score": round(sum(scores) / len(scores), 1),
            "min_score": min(scores),
            "fatigue": round(sum(tail) / len(tail) - sum(head) / len(head), 1),
        })
    actions.sort(key=lambda a: a["avg_score"])

    total = len(rows)
    target_total = plan.get("target_reps", 10) * max(1, len(plan.get("actions", [])))
    # 按手统计：交替训练时用来看左右手差异（双侧对比的基础）
    hands: dict[str, list[float]] = {}
    for r in rows:
        hands.setdefault(r["hand"] or "unknown", []).append(r["score"])
    hand_stat = {k: {"reps": len(v), "avg_score": round(sum(v) / len(v), 1)}
                 for k, v in hands.items()}

    # 双侧对称度：只在左右手都有数据时才算
    symmetry = {"available": False, "gap_pct": None, "affected": s["affected"]}
    L, R = hand_stat.get("left"), hand_stat.get("right")
    if L and R and R["avg_score"] and L["avg_score"]:
        affected = s["affected"] if s["affected"] in ("left", "right") else None
        # 有患侧：以健侧为基准；没有：以较高的一侧为基准
        if affected == "left":
            base, cur = R["avg_score"], L["avg_score"]
        elif affected == "right":
            base, cur = L["avg_score"], R["avg_score"]
        else:
            base, cur = max(L["avg_score"], R["avg_score"]), min(L["avg_score"], R["avg_score"])
        symmetry = {
            "available": True,
            "left_avg": L["avg_score"],
            "right_avg": R["avg_score"],
            "affected": affected,
            "gap_pct": round(abs(cur - base) / base * 100, 1),
        }

    return {
        "session_id": session_id,
        "started_at": s["started_at"],
        "ended_at": s["ended_at"],
        "hand": s["hand"],
        "affected": s["affected"],
        "plan": plan,
        "total_reps": total,
        "target_reps": target_total,
        "completion": round(100 * total / target_total, 1) if target_total else 0,
        # 只有一个动作时「最弱动作」没有意义，留空显示「—」
        "weakest_action": actions[0]["action"] if len(actions) > 1 else None,
        "actions": actions,
        "hands": hand_stat,
        "symmetry": symmetry,
    }


def export_csv(session_id: int) -> str:
    """逐次记录导出，治疗师丢进 Excel 就能画趋势。"""
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT session_id, action, hand, score, worst_finger, worst, created_at "
            "FROM reps WHERE session_id = ? ORDER BY rep_id", (session_id,)).fetchall()
    finally:
        conn.close()

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["session_id", "action", "hand", "rep_index", "score",
                "worst_finger", "worst_score", "created_at"])
    for i, r in enumerate(rows, 1):
        w.writerow([r["session_id"], r["action"], r["hand"] or "", i, r["score"],
                    r["worst_finger"], r["worst"], r["created_at"]])
    # 开头的 BOM 让 Excel 按 UTF-8 打开，否则中文会显示成乱码（GBK 误读）
    return "\ufeff" + buf.getvalue()


if __name__ == "__main__":
    sid = create_session(["全张开", "握拳"], target_reps=5, hand="right", affected="right")
    for a, s in (("全张开", 82.0), ("全张开", 79.5), ("握拳", 71.0), ("握拳", 65.5)):
        add_rep(sid, a, s, "中指", 55.0, {"拇指": 80, "食指": 78, "中指": 55})
    finish_session(sid)
    print(json.dumps(report(sid), ensure_ascii=False, indent=2))
    print()
    print(export_csv(sid))
