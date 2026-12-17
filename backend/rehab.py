# -*- coding: utf-8 -*-
"""康复训练通道：/ws/rehab

与 /ws/gesture 的区别：
  · 不做 14 类分类，而是「对某个指定动作打分 + 数次数」
  · 返回逐指得分、最差手指、组内已完成次数，直接给前端渲染
  · 支持切换动作（文本消息 {"action": "握拳"}），支持指定评分的手（side）

协议
----
上行  二进制帧 = 原始 JPEG 字节（和 /ws/gesture 一样，不套 JSON）
      文本帧   = {"action": "全张开|握拳|捏合|单指伸|比耶"} 或 "ping"

下行  {"type":"rep", "detected":true, "action":"全张开", "score":78.3,
       "fingers":{"拇指":82.1,...}, "worst_finger":"中指", "worst":41.0,
       "passed":true, "count":3, "hint":"保持住", "ts":1764...}

      {"type":"state", "detected":false, "feedback":"没有检测到手", "count":3}
      {"type":"pong"}
      {"type":"error", "code":"decode_failed", "msg":"无法解码图像"}
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import cv2
import numpy
from fastapi import APIRouter, WebSocket
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

import main
import rehab_store as RS
from anyio import to_thread

_HERE = os.path.dirname(os.path.abspath(__file__))
_GESTURE = os.path.join(_HERE, "..", "gesture")
if _GESTURE not in sys.path:
    sys.path.insert(0, _GESTURE)

from gesture_features import decide_mirror, extract   # noqa: E402
import rehab_engine as RE                             # noqa: E402

router = APIRouter()

ACTIONS = ["全张开", "握拳", "捏合", "单指伸", "比耶"]
MAX_DETECTORS = 2          # 康复场景通常单人，给两个够了；超了退回共享检测器
_slots = asyncio.Semaphore(MAX_DETECTORS)


def _profile():
    """模板文件缺失就现场重算一次（需要 gesture/data/gesture_data.csv）。"""
    try:
        return RE.load_profile()
    except FileNotFoundError:
        import rehab_profile as RP
        print("[rehab] 找不到 rehab_profile.json，正在重算…")
        p = RP.build()
        import json
        with open(RE.PROFILE, "w", encoding="utf-8") as f:
            json.dump(p, f, ensure_ascii=False, indent=2)
        return p


PROFILE = _profile()


@router.get("/api/rehab/actions")
def rehab_actions():
    """前端画「目标姿态」用的模板点。

    模板在「旋转对齐 + 按掌长归一化 + 减手掌质心」的空间里，
    21 个点各取 (x, y)；前端按用户自己的掌长与手的角度还原到屏幕上。
    """
    actions = {}
    for name, info in PROFILE["actions"].items():
        t = info["template"]
        actions[name] = {
            "label": info["label"],
            "points": [[round(t[2 * i], 4), round(t[2 * i + 1], 4)] for i in range(21)],
            "n": info["n"],
        }
    return {
        "pass_min": RE.PASS_MIN,
        "hold_ms": RE.HOLD_MS,
        "cooldown_ms": RE.COOLDOWN_MS,
        "actions": actions,
    }


# ---------------------------------------------------------------- 训练记录
class SessionIn(BaseModel):
    actions: list[str] | None = None
    target_reps: int = 10
    hand: str | None = None          # 评分用哪只手；None = 取置信度最高的
    affected: str | None = None      # 患侧，留给双侧对比用


@router.post("/api/rehab/sessions")
def create_session(body: SessionIn):
    acts = [a for a in (body.actions or ["全张开"]) if a in PROFILE["actions"]] or ["全张开"]
    sid = RS.create_session(acts, body.target_reps, body.hand, body.affected)
    return {"session_id": sid, "actions": acts, "target_reps": body.target_reps}


class SetIn(BaseModel):
    actions: list[str] | None = None
    target_reps: int | None = None
    hand: str | None = None
    affected: str | None = None


@router.post("/api/rehab/trainings")
def new_training():
    """开始一次训练（一次训练 = 若干组）。"""
    return {"training_id": RS.create_training()}


@router.post("/api/rehab/trainings/{tid}/sets")
def new_set(tid: int, body: SetIn | None = None):
    """在训练里开下一组；actions / target_reps 省略则沿用上一组。"""
    body = body or SetIn()
    acts = None
    if body.actions:
        acts = [a for a in body.actions if a in PROFILE["actions"]] or None
    return RS.create_set(tid, acts, body.target_reps, body.hand, body.affected)


@router.post("/api/rehab/trainings/{tid}/finish")
def finish_training(tid: int):
    RS.end_training(tid)
    return {"ok": True, "report": RS.training_report(tid)}


@router.get("/api/rehab/trainings")
def all_trainings(limit: int = 30):
    return {"trainings": RS.list_trainings(limit)}


@router.get("/api/rehab/trainings/{tid}")
def training_detail(tid: int):
    return RS.training_report(tid)


@router.get("/api/rehab/trainings/{tid}/export.csv", response_class=PlainTextResponse)
def training_export(tid: int):
    return PlainTextResponse(
        RS.export_training_csv(tid), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="rehab-training-{tid}.csv"'})


@router.post("/api/rehab/sessions/{sid}/finish")
def finish_session(sid: int):
    RS.finish_session(sid)
    return {"ok": True, "report": RS.report(sid)}


@router.get("/api/rehab/sessions/{sid}/report")
def session_report(sid: int):
    return RS.report(sid)


@router.get("/api/rehab/sessions/{sid}/export.csv", response_class=PlainTextResponse)
def session_export(sid: int):
    return PlainTextResponse(
        RS.export_csv(sid), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="rehab-{sid}.csv"'})


class Detector:
    """每连接一个 VIDEO 检测器；时间戳必须严格递增。"""

    def __init__(self, det):
        self.det = det
        self._ts = 0

    def detect(self, frame):
        self._ts = max(int(time.time() * 1000), self._ts + 1)
        return self.det.detect_for_video(main.to_mp_image(frame), self._ts)

    def close(self):
        try:
            self.det.close()
        except Exception:
            pass


async def _make_detector():
    if _slots.locked() and _slots._value <= 0:
        return None
    await _slots.acquire()
    try:
        det = await to_thread.run_sync(
            main.make_detector, main.ensure_model(main.DEFAULT_MODEL), 2, True)
    except Exception as e:
        print(f"[rehab] 检测器创建失败，退回共享实例：{e}")
        _slots.release()
        return None
    return Detector(det)


def _score_frame(frame, action: str, counters: dict, side: str | None, det):
    """线程池里跑：检测 → 逐只手评分 → 各自计数。返回要下发的 dict。

    每只手一个 RepCounter（按检测到的 left/right 分开）：
    左右手交替时互不干扰，也不会因为「这一帧挑中哪只手」来回抖导致漏计。
    """
    result = det.detect(frame)
    now = int(time.time() * 1000)
    h, w = frame.shape[:2]
    hands = result.hand_landmarks or []
    labels = result.handedness or []
    evaluated = {}
    too_far = False

    for i, landmarks in enumerate(hands):
        cat = labels[i][0] if i < len(labels) and labels[i] else None
        label = getattr(cat, "category_name", "").lower() or f"hand{i}"
        if side and label != side:
            continue
        if label in evaluated:              # 同名（极少）只取第一只
            continue
        conf = float(getattr(cat, "score", 0.0))
        counter = counters.get(label)
        if counter is None:
            counter = counters[label] = RE.RepCounter()
        mirror, sure = decide_mirror(label, conf, main.TRAIN_SIDE, main.MIN_SIDE_CONF)
        pts = numpy.array([[lm.x, lm.y, lm.z] for lm in landmarks], numpy.float32)
        feat = extract(pts, w, h, align=main.CLF_ALIGN,
                       min_hand_px=main.MIN_HAND_PX, mirror=mirror)
        if feat is None:
            counter.release()               # 太远/太小：当作松开
            too_far = True
            continue
        res = RE.evaluate(feat, action, PROFILE)
        counted = counter.feed(now, res["passed"], res["score"])
        evaluated[label] = {"landmarks": landmarks, "res": res, "counted": counted,
                            "sure": sure, "count": counter.count}

    # 这一帧没出现的手：视为离开画面 → 松开（保留 count）
    for label, counter in counters.items():
        if label not in evaluated:
            counter.release()

    total = sum(c.count for c in counters.values())
    if not evaluated:
        return {"type": "state", "detected": False, "count": total,
                "feedback": "手离镜头太远，靠近一点" if too_far else "没有检测到手，把手放到画面中间"}

    # 画面里显示哪只手：取「最差手指分」更高的那只（正在做动作的那只）
    focus_label = max(evaluated, key=lambda k: evaluated[k]["res"]["worst"])
    focus = evaluated[focus_label]
    res = focus["res"]
    keypoints = {f"{focus_label}_{name}": [round(lm.x, 4), round(lm.y, 4), round(lm.z, 4)]
                 for name, lm in zip(main.HAND_KEYS, focus["landmarks"])}
    counted_items = [
        {"hand": label, "score": e["res"]["score"], "worst_finger": e["res"]["worst_finger"],
         "worst": e["res"]["worst"], "fingers": e["res"]["fingers"]}
        for label, e in evaluated.items() if e["counted"]
    ]
    return {
        "type": "rep",
        "detected": True,
        "action": action,
        "score": res["score"],
        "fingers": res["fingers"],
        "worst_finger": res["worst_finger"],
        "worst": res["worst"],
        "passed": res["passed"],
        "count": total,
        "just_counted": bool(counted_items),
        "counted": counted_items,
        "hint": RE.hint(res),
        "hand": focus_label,
        "side_sure": focus["sure"],
        "keypoints": keypoints,
        "hands": {label: {"score": e["res"]["score"], "worst": e["res"]["worst"],
                           "passed": e["res"]["passed"], "count": e["count"]}
                  for label, e in evaluated.items()},
        "ts": now,
    }


@router.websocket("/ws/rehab")
async def ws_rehab(ws: WebSocket, action: str = "全张开", side: str | None = None,
                   session: int | None = None):
    await ws.accept()
    if action not in ACTIONS:
        action = "全张开"

    counters: dict = {}                      # 每只手一个计数器
    slot = {"blob": None}
    stop = asyncio.Event()
    det = None
    det_tried = False

    async def receiver():
        nonlocal action, session
        try:
            while not stop.is_set():
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    stop.set()
                    return
                text = msg.get("text")
                if text is not None:
                    if "ping" in text:
                        await ws.send_json({"type": "pong"})
                        continue
                    try:
                        cmd = json.loads(text)
                        if isinstance(cmd.get("session"), int):
                            session = cmd["session"]          # 开下一组：换会话，计数清零
                            for c in counters.values():
                                c.reset()
                            await ws.send_json({"type": "ack", "session": session})
                            continue
                        if cmd.get("action") in ACTIONS:
                            action = cmd["action"]
                            for c in counters.values():
                                c.reset()                   # 换动作即重新计数
                            await ws.send_json({"type": "ack", "action": action})
                    except Exception:
                        pass
                    continue
                blob = msg.get("bytes")
                if blob:
                    slot["blob"] = blob
        except (WebSocketDisconnect, RuntimeError):
            stop.set()

    recv_task = asyncio.create_task(receiver())
    try:
        while not stop.is_set():
            blob = slot["blob"]
            if blob is None:
                await asyncio.sleep(0.005)
                continue
            slot["blob"] = None

            try:
                arr = numpy.frombuffer(blob, numpy.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR_RGB)
            except Exception:
                frame = None
            if frame is None:
                await ws.send_json({"type": "error", "code": "decode_failed",
                                    "msg": "无法解码图像"})
                continue

            if det is None and not det_tried:
                det_tried = True
                det = await _make_detector()
            use = det or _shared()
            payload = await to_thread.run_sync(
                _score_frame, frame, action, counters, side, use)

            # 只在「刚完成一次」时落盘，避免每帧写库
            if session and payload.get("counted"):
                for item in payload["counted"]:
                    try:
                        RS.add_rep(session, payload["action"], item["score"],
                                   item["worst_finger"], item["worst"], item["fingers"],
                                   hand=item["hand"])
                    except Exception as e:
                        print(f"[rehab] 写库失败：{e}")
            if session:
                payload["session_id"] = session
            await ws.send_json(payload)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        stop.set()
        recv_task.cancel()
        if det is not None:
            det.close()
            _slots.release()


def _shared():
    """名额用完时退回共享的 IMAGE 检测器（比 VIDEO 慢，但功能不降级）。"""
    return main.get_detector()
