# 实时手势交互训练系统

[![tests](https://github.com/huanweishiroko/motrack/actions/workflows/ci.yml/badge.svg)](https://github.com/huanweishiroko/motrack/actions/workflows/ci.yml)

## 项目简介

基于前后端分离架构的实时手势交互训练系统。

用户在浏览器上传图像或开启摄像头，前端按固定频率抽帧并以 Base64 上传；后端调用 MediaPipe HandLandmarker 提取 21 个手部关键点，换算成 42 维特征（含镜像归一化）后交给 SVC 分类器判定手势——**14 类**，不含「其他」时时间切分准确率 **96.9%**；判不准、四不像的输入统一兜进「其他」，不强行给出真手势。

## 技术栈

*   **前端**：原生 HTML5 + JavaScript（后续计划升级为 Vue3 + Element Plus）
*   **后端**：Python 3.12.8, FastAPI, Uvicorn
*   **数据校验**：Pydantic
*   **AI 引擎**：MediaPipe 1.2.3（Tasks API · HandLandmarker）, OpenCV 5.1, NumPy 2.5
*   **分类器**：scikit-learn 1.9（SVC · RBF 核 · probability=True）

> 全仓库共用一个 `.venv`（`E:\motrack\.venv`），后端与 `gesture/` 工具链依赖同一套环境。

> mediapipe / numpy / opencv 三者版本互相耦合，改动前请参考 `requirements.txt` 中的注释。

## 当前进度

- [x] 定义前后端 API 接口契约（基于 Pydantic 的输入输出模型）
- [x] 搭建 FastAPI 基础服务，配置跨域 CORS
- [x] 编写前端测试页面，实现图像上传与预览
- [x] 前端通过 Base64 编码传输图像至后端
- [x] 后端接入 MediaPipe HandLandmarker，返回 21 点真实关键点
- [x] 手势判定：关节角度法，计算伸出手指数量
- [x] 手部尺寸门控：尺寸不足时返回引导而非判定
- [x] 摄像头采集（getUserMedia + canvas 抽帧）
- [x] 21 点骨架连线绘制（canvas 固定拓扑）
- [x] 判定改为「21 点特征 + SVC 分类器」
- [x] 置信度 + margin 门控、5 帧多数票平滑
- [x] 镜像归一化：左手训练集，右手自动镜像；左右手判不准时只不镜像、不丢帧
- [x] 训练集镜像增广，抵消「朝向↔类别」相关性
- [x] 扩展到 14 类（4 单指 + 9 组合 + 其他），数据 5091 条
- [x] 四不像兜进「其他」，不再强行判真手势
- [x] WebSocket 长连接（二进制帧 + 每连接投票状态 + 背压丢旧帧），HTTP 接口保留
- [x] 每连接 VIDEO 模式检测器（单帧 28ms，共享 IMAGE 约 45–56ms）
- [x] 运行指标接口 `/api/stats`（p50/p95、FPS、丢帧），前端实时显示
- [x] 康复模式（进行中）：动作模板与容差、逐指评分、保持/冷却计数、`/ws/rehab` 通道
- [x] 康复训练页 `app/rehab.html`（目标姿态虚线叠加 + 逐指得分 + 进度环）
- [x] 训练记录落盘（SQLite）+ 报告聚合 + CSV 导出
- [x] 报告弹窗（完成率、最弱动作、疲劳指数、左右手均分）+ 患侧选择
- [x] 双侧对比（左右手均分差 → 对称度，可按患侧定向）
- [x] 每只手独立计数 + 保持累计/宽限，修复交替漏计（实测 50/50）
- [ ] 业务闭环（会话管理、判定记录、历史趋势）

## 接口

两条通道，返回结构一致（WS 版多 `type` 和 `ts` 两个字段），前端用 `USE_WS` 开关切换。

| 通道 | 地址 | 上行 | 说明 |
|---|---|---|---|
| HTTP | `POST /api/Gestureinput` | `{"img_64": "data:image/jpeg;base64,..."}` | 单帧、无状态，保留作回退路径 |
| WebSocket | `WS /ws/gesture` | **二进制帧**（JPEG 字节，不套 JSON） | 长连接，每连接一份投票历史 |
| 康复通道 | `WS /ws/rehab?action=全张开&side=left&session=1` | 同上 | 对指定动作打分并计数，返回逐指得分；带 `session` 时只在计次时落盘 |
| 康复模板 | `GET /api/rehab/actions` | — | 5 个动作的 21 点模板 + 阈值参数（前端画目标姿态用） |
| 训练会话 | `POST /api/rehab/sessions` | JSON：`{actions, target_reps, hand, affected}` | 返回 `session_id` |
| 会话报告 | `GET /api/rehab/sessions/{id}/report` | — | 次数、平均分、最弱动作、疲劳指数、完成率 |
| 导出 | `GET /api/rehab/sessions/{id}/export.csv` | — | 逐次记录，给治疗师用 Excel 看趋势 |
| 指标 | `GET /api/stats` | — | 连接数、帧数、丢帧、p50/p95 延迟、FPS |

`/api/stats` 返回示例：

```json
{"connections":0,"connections_peak":1,"frames_in":20,"frames_served":20,
 "frames_dropped":0,"errors":0,
 "latency_ms":{"p50":18.0,"p95":44.0,"max":44.0},
 "fps":10.0,"uptime_s":20.5}
```

`latency_ms` 是**服务端处理耗时**（解码 + 检测 + 分类），不含网络往返。

WS 的三条约定：

- **一帧一应答**：客户端收到结果才发下一帧，天然背压
- **服务端丢旧帧**：处理慢时缓冲区只留最新一张，不排队堆积
- **坏数据回错误帧**：`{"type":"error","code":"decode_failed"}`，不断连接

每条连接持有自己的 **VIDEO 模式检测器**（跨帧追踪），单帧约 **28ms**；
HTTP 走共享的 IMAGE 检测器，同图约 45–56ms。检测器上限 4 个，超出或创建失败时
自动退回共享检测器，连接不受影响。

心跳：客户端发文本帧 `ping`，服务端回 `{"type":"pong"}`。

> WS 逻辑全在 `backend/ws_gesture.py`，`main.py` 只多两行 `include_router`。
> 想退回纯 HTTP，注释掉那两行即可。

## 手势判定

> **2026-11-25 更新**：判定已改为「21 点特征 + SVC 分类器」，14 类；下文的关节角度规则是历史方案，保留作对照。
> 特征定义、采集与训练流程见 [`gesture/README.md`](gesture/README.md)。

**当前流程**：

```
21 点 → extract() 得 42 维（像素归一化 + 掌长门控 + 旋转对齐 + 可选镜像）
      → SVC predict_proba
      → 置信度 < 0.60 或 top1−top2 < 0.15  →  归「其他」
      → 5 帧多数票平滑（不足 3 票也归「其他」）
```

**镜像归一化**：训练集只有一只手，另一只手做同样动作在画面里是镜像关系，取反 x 即可对齐。
是否镜像由 MediaPipe 的 handedness 决定；分数低于 0.80 时只"不镜像"，不丢帧——
模型做过镜像增广，对翻不翻不敏感。

**「其他」是出口不是类别**：它吸收了"不是任何目标手势"的输入。没有它，模型对任何输入都必须硬选一个真手势
（比个大拇指会被判成中指）。代价是它自己的召回很低（约 19%），这部分靠门控和投票兜。

**历史方案（角度法）**：

**关键点**：MediaPipe HandLandmarker 输出 21 个手部关键点，索引顺序固定（0 手腕，1–4 拇指，5–8 食指，9–12 中指，13–16 无名指，17–20 小指）。

**判据**：以 PIP 关节为顶点，计算 `MCP → PIP → TIP` 三点夹角。

| 部位 | 顶点 | 伸直判定 |
|---|---|---|
| 四指 | PIP | θ ≥ 165° |
| 拇指 | IP | θ ≥ 155° |

**坐标系**：所有角度在像素坐标下计算（`x·宽`、`y·高`）。MediaPipe 输出为归一化坐标，x/y 按不同比例缩放（1920×1080 下相差 1.78 倍），直接使用会使角度产生系统性偏差。

**质量门控**：

手部尺寸比例 = (手腕 ↔ 中指 MCP 的像素距离) / 画面短边

比例低于 0.18 时不做手势判定，返回 `state = "low_confidence"` 与靠近提示。依据：手部过小时，蜷曲手指的 `PIP → TIP` 向量极短，关键点定位误差会大幅偏转其方向，导致判定失效（实测同姿势由 30.5° 漂移至 140.7°）。

## 产品化：康复训练模式（进行中）

原来这里写的是「停在这里，不做产品」。**现在改主意了**——单个分类器没有落点：
识别出「食指」之后，用户拿去干什么？

于是把问题从**分类**改成**度量**：

```
分类：42 维 → 「食指」（14 选 1）
康复：42 维 → 「拇指 82 / 中指 41 / 完成度 76% / 本次 3 次」
```

目标是手部康复训练辅助（训练辅助，非医疗器械，不做诊断）。完整方案见
[`docs/康复训练-产品方案.md`](docs/康复训练-产品方案.md)，要点：

| 环节 | 做法 |
|---|---|
| 标准姿态 | 用已采集的每类样本均值当模板，σ 当允许抖动——**一份数据两用** |
| 评分 | 逐维偏离按手指聚合成 0–100；「是否完成」看**最差的那根手指**（均值会稀释单指错误） |
| 计数 | 每只手一个计数器，`IDLE → HOLDING → WAIT_RELEASE`：累计达标 0.5s 计一次，中途抖动 ≤200ms 不作废，必须真的**松开**才能记下一次 |
| 通道 | `/ws/rehab`，每连接独立检测器与计数器，可切动作、可指定手 |
| 指标 | 从「分类准确率」换成「计数准确率 / 误触发率 / 得分一致率 / 双侧对称度」 |
| 记录 | 每次训练一个 session，逐次动作落 SQLite；报告给次数、均分、疲劳指数；可导出 CSV |

已实现：`gesture/rehab_profile.py`（模板与容差）、`gesture/rehab_engine.py`（评分与两个计数器）、
`backend/rehab.py`（通道 + 模板/会话接口）、`backend/rehab_store.py`（落盘与报告）、
`backend/rehab_summary.py`（会话汇总）、`app/rehab.html`（训练页 + 报告弹窗 + 患侧选择 + CSV 导出）。

### 实测（2026-12-17，右手/左手交替，单人）

| 动作 | 计次 / 预期 | 均分 | 标准差 | 最低分 | 最常见最差手指 | 左 / 右均分 | 对称度 |
|---|---|---|---|---|---|---|---|
| 全张开 | 20 / 20 | 96.6 | 2.7 | 89.3 | 中指 | 95.7 / 97.3 | 1.6% |
| 全张开 | 20 / 20 | 97.5 | 1.5 | 94.9 | 中指 | 97.9 / 97.0 | 0.9% |
| 握拳 | 10 / 10 | 97.0 | 0.7 | 95.9 | 中指 | 97.6 / 96.5 | 1.1% |
| 捏合 | 10 / 10 | 96.8 | 1.0 | 95.3 | 小指 | 97.5 / 96.2 | 1.3% |
| 单指伸 | 10 / 10 | 95.5 | 2.3 | 92.0 | 拇指 | 96.3 / 94.7 | 1.7% |
| 比耶 | 10 / 10 | 96.7 | 2.1 | 93.5 | 小指 | 97.2 / 96.2 | 1.0% |

- 计数准确率 **100%（50/50）**；得分标准差 0.7–2.7 分（目标 <8）
- 目标阈值 85，实测最低分 89.3——有余量
- 误触测试：长期保持同一动作只计 1 次；故意做错动作不计（session 19）
- 未做：多人 / 跨设备 / 光照变化；延迟未单独测；对称度是**同人左右手**的评分差，不是临床对称性
- 数据：`backend/data/rehab.db`（本地，不进仓库）；复现汇总：
  `cd backend; ..\.venv\Scripts\python.exe rehab_summary.py`

## 已知限制

*   手指指向镜头或手掌侧对镜头时，两点投影缩短，判据可能失效
*   拇指判据余量较薄（约 10°），需补充更多负样本
*   门控阈值 0.18 基于 4 张样本估计，待接入摄像头后用真实分布重新标定
*   当前为单图 HTTP 模式，无时序信息，`cooldown` / `success` 等状态尚未启用
*   多手场景未充分验证（左右手标签、双手排序）

**分类器阶段**：

*   14 类（4 单指 + 9 组合 + 其他），5091 条样本；总体 88.5%，**不含「其他」96.9%**
*   「其他」召回只有 19%——它不是一个类而是一个补集，靠门控与投票兜底，无法单独训好
*   数据来自单人、单机、两个时段录制，跨会话 / 跨光照 / 跨人未验证
*   阈值 `CONF_MIN=0.60` / `MARGIN_MIN=0.15` 在旧数据集上估的，扩类后未重新标定
*   投票状态 `_hist` 是进程内全局变量，多标签页/多用户会互相干扰，上线前需按 session 隔离
*   无名指 / 小指单独伸出在生理上很别扭，采集形态高度一致，真实场景换人后可能不准

## 目录结构

```text
motrack/
├── app/
│   ├── index.html              # 手势识别页（摄像头抽帧 + 骨架 + 指标）
│   └── rehab.html              # 康复训练页（目标姿态叠加 + 逐指得分 + 进度环）
├── backend/
│   ├── main.py                 # FastAPI 后端主程序（HTTP 接口）
│   ├── ws_gesture.py           # 手势 WebSocket（每连接独立投票状态）
│   ├── rehab.py                # 康复 WebSocket + 模板/会话接口
│   └── rehab_store.py          # 训练记录落盘（SQLite）+ 报告 + CSV
├── docs/
│   └── 康复训练-产品方案.md      # 康复模式的用户、动作库、指标与排期
├── gesture/                    # 21 点特征：采集 → 训练 → 推理
│   ├── collect.py              # 摄像头采集，出 CSV（--side / --facing / --add）
│   ├── gesture_features.py     # 21 点 → 42 维特征（v2）
│   ├── train.py                # 训练并落盘 gesture_clf.joblib
│   ├── ablation.py             # 四组消融实验（分类器 / 增广 / 特征 / 阈值）
│   ├── rehab_profile.py        # 康复动作模板与逐维容差
│   ├── rehab_engine.py         # 逐指评分 + 保持/冷却计数
│   ├── predict.py              # 实时推理 / --check 回放验收
│   ├── check_data.py           # 数据体检
│   ├── tests/                  # 特征不变量 + 康复引擎用例（pytest）
│   ├── data/                   # 原始数据与模型（进版本库）
│   └── out/                    # 派生产物（已忽略，可重生成）
├── .venv/                      # 全仓库共用虚拟环境（已忽略）
├── test_hands_tasks.py         # MediaPipe 冒烟 / 压测脚本
├── start_rehab.ps1             # 一键启动康复训练页（后端 + 网页 + 浏览器）
├── hand_landmarker.task        # 模型文件 7.8MB（已忽略，首次运行自动下载）
├── test*.jpg                   # 手势测试样本
├── 项目日志.md                  # 开发决策与踩坑记录
├── 规划.txt                    # 8-10 周开发规划
├── requirements.txt
└── README.md
```

## 快速开始

```powershell
cd E:\motrack
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

cd backend
..\.venv\Scripts\python -m uvicorn main:app --reload --port 8000
```

首次运行会自动下载 `hand_landmarker.task`（约 7.8 MB）。启动后访问 `/docs` 可直接调用接口。

### 康复训练页（一键）

```powershell
cd E:\motrack
powershell -ExecutionPolicy Bypass -File .\start_rehab.ps1
```

脚本会起后端（:8000）+ 静态服务（:5500），等接口就绪后自动打开
`http://127.0.0.1:5500/rehab.html`，按回车一起关闭。

> 康复页必须走 `http://` 打开：`file://` 下浏览器禁止 `getUserMedia`，摄像头不可用。

> 必须在 `backend/` 目录下启动，否则要写 `backend.main:app`；`--app-dir backend` 也可以。从仓库根启动 `.venv` 会让 watchfiles 监控整个虚拟环境，启动明显变慢。