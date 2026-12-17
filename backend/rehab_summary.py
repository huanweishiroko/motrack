# -*- coding: utf-8 -*-
"""把所有训练会话汇总成一张 Markdown 表，供 W4 验收/README 用。

    python rehab_summary.py          # 打印全部会话
    python rehab_summary.py --last 3 # 只看最后 3 个

每行一个会话：次数、均分、标准差（一致率）、最低分、最常见最差手指、左右手均分、对称度。
"""
from __future__ import annotations

import argparse
import os
import sqlite3
from collections import Counter

import rehab_store as RS

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(HERE, "data", "rehab.db")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--last", type=int, default=0, help="只看最后 N 个会话")
    ap.add_argument("--db", default=DB)
    args = ap.parse_args()

    if not os.path.exists(args.db):
        print("没有数据库：", args.db)
        return
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    sids = [r[0] for r in conn.execute(
        "SELECT session_id FROM sessions ORDER BY session_id")]
    if args.last:
        sids = sids[-args.last:]
    conn.close()

    if not sids:
        print("还没有任何会话")
        return

    print("| session | 动作 | 次数 | 均分 | 标准差 | 最低 | 最差手指(次数) | 左/右均分 | 对称度 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for sid in sids:
        rep = RS.report(sid)
        if "error" in rep:
            continue
        conn = sqlite3.connect(args.db)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT score, worst_finger FROM reps WHERE session_id=?", (sid,)).fetchall()
        conn.close()
        if not rows:
            print(f"| {sid} | {','.join(rep['plan']['actions'])} | 0 | — | — | — | — | — | — |")
            continue
        scores = [r["score"] for r in rows]
        mean = sum(scores) / len(scores)
        sd = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
        wf = Counter(r["worst_finger"] for r in rows).most_common(1)[0]
        h = rep["hands"]
        lr = (f"{h.get('left', {}).get('avg_score', '—')} / "
              f"{h.get('right', {}).get('avg_score', '—')}")
        sym = rep["symmetry"]
        sym_txt = f"{sym['gap_pct']}%" if sym["available"] else "—"
        acts = ",".join(rep["plan"]["actions"])
        print(f"| {sid} | {acts} | {len(rows)} | {mean:.1f} | {sd:.1f} | "
              f"{min(scores):.1f} | {wf[0]}({wf[1]}) | {lr} | {sym_txt} |")


if __name__ == "__main__":
    main()
