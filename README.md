# 草莓植物工厂产量预测算法系统（路线 A：两阶段解耦）

基于视频流的草莓产量预测**纯算法与工程流水线**，当前不含任何前端 / Web / GUI。

> **当前进度：Step 11 —— 第二数据源 StrawDI_Db1 接入与混训验证。**
> 在 Zenodo 6656332（170 图）之外接入 StrawDI_Db1（3100 图 / 17,938 实例），
> 并用三臂对照（单域 / 单域 / 混训）证实混训在目标域仅 −1.2 pt、新域 +27.6 pt；
> **全量 370 用例通过。**
> Step 1 骨架与核心数据契约；Step 2 类无关分割器与训练/推理脚本；
> Step 3 分支 2 抗反光成熟度与遮挡初估；Step 4 CMC 追踪与 Top-K 最佳帧；
> Step 5 幂律估重与逐果物候推演；Step 6 异常复核、主调度器与统一 CLI；
> Step 7 真实数据 / 权重全自动拉取与诊断工具链；Step 8 真数据实验包
> （640/960 消融、三档真值评测、高光注入、零 Mock 全链路）。
> 数据与权重均来自公开免登录源（详见 `data/processed/agnostic_seg/dataset_source.json`）。

---

## 1. 路线 A 数据流

```
视频帧序列 (data/raw) / RTSP 流
      │
      ▼
┌─────────────────────────── 上游视觉感知层 ───────────────────────────┐
│  分支1  BaseSegmenter  ✅ Step 2  YoloClassAgnosticSegmenter          │
│  类无关实例分割：只抠草莓掩码轮廓 + 像素面积，不区分成熟度            │
│      └─> List[InstanceMask]  （中间契约，不含成熟度）                 │
│                    │                                                 │
│                    ▼                                                 │
│  分支2  BaseRipenessEstimator  ✅ Step 3  AntiGlareRipenessEstimator   │
│  边界微腐蚀 → 高光抑制 → HSV+Lab 双色域打分 → 三档标签 + 0~1 分数      │
│      └─> List[FrameDetection]                                        │
│  并行：GeometricOcclusionEstimator  ✅ Step 3（回填 occlusion_ratio）  │
│  装配：SingleFramePerceptor        ✅ Step 3（单帧唯一入口）           │
│                    │                                                 │
│                    ▼                                                 │
│  BaseTracker  ✅ Step 4  CmcBestFrameTracker                          │
│  稀疏光流 CMC → 两阶段关联 → 生命周期 → Top-K 最佳帧 → 按层/区段归属   │
│      └─> List[FruitRecord]  ★ 核心解耦接口（重量/复核字段留空）        │
│      └─> get_track_diagnostics()（Step 6 异常复核可直接消费）         │
└───────────────────────────────┬─────────────────────────────────────┘
                                │
                ★ 核心解耦接口：标准化果实状态清单 ★
        （上下游仅通过 src/schemas/fruit_schema.py 通信，
          便于分段测试与任意模块替换；重量字段先留 None）
                                │
      ┌─────────────────────────┼─────────────────────────┐
      ▼                         ▼                         ▼
┌──────────────────────┐ ┌──────────────────────┐ ┌──────────────────────┐
│ BaseWeightEstimator  │ │ BaseForecaster       │ │ BaseAnomalyDetector  │
│ ✅ Step 5            │ │ ✅ Step 5            │ │ ✅ Step 6            │
│ 分层尺度 + 遮挡补全  │ │ Logit-Sigmoid 物候   │ │ 果级 FP/FN + 帧级    │
│ 幂律估重 + 区间校准  │ │ → DailyForecast 0~14 │ │ → needs_review       │
└──────────┬───────────┘ └──────────┬───────────┘ └──────────┬───────────┘
           │                        │                        │
           └────────────────────────┼────────────────────────┘
                                    ▼
                    InspectionReport（清单 + 按层摘要 + 逐日预测）
                                    │
                                    ▼
        JSON 导出 + 产量曲线 / 热力图 PNG + 农艺员复核队列与标框卡片
```

**解耦要点**

1. 感知层内部再拆两阶段：`InstanceMask`（无成熟度）→ `FrameDetection`（含成熟度），
   分割与判别互不依赖，可分别替换模型 / 单独评测。
2. 感知层与下游之间**只有 `FruitRecord` 一种结构**：追踪层产出清单，异常复核层回填
   `needs_review` / `review_reasons`，估重层回填 `weight_low_g` / `weight_high_g`。
3. `InstanceMask` 向分支 2 交付前景掩码采用**双通道**（Step 2 新增，Step 3 落地）：
   - `mask`：运行时二值掩码（`numpy.ndarray`，原图分辨率），标记为 `runtime_only`，
     不进 JSON、不参与相等比较，同进程内零损耗直交分支 2；
   - `polygon`：归一化轮廓点 `[(x, y), ...]`，可 JSON 化且轻量，供落盘回放 / 跨进程；
   - `mask_ref`：可选外部存储引用。分支 2 / 遮挡初估通过 `mask_utils.resolve_foreground`
     统一读取，优先 `mask`，JSON 往返后按 `polygon` 光栅化重建，最后回退 `bbox`。
4. 追踪层**不 import 感知层**：批量 `track(detections, frames, context)` 与流式
   `update(dets, frame, frame_idx)` 两种入口都只依赖 `FrameDetection` / `FruitRecord`。
5. 所有契约可 `to_json()` / `from_json()`，反序列化会重新触发完整字段校验。

---

## 2. 目录结构

```
bisai/
├── README.md
├── requirements.txt                # 数据契约零第三方依赖
├── .gitignore                      # 忽略数据/权重/视频/outputs 等大文件
├── configs/
│   └── pipeline.yaml               # 全局配置（v0.7.0-step7）
├── data/{raw,processed,samples}/.gitkeep
├── weights/                        # Step 7：自动下载的预训练权重（.gitignore 忽略 *.pt）
├── src/
│   ├── pipeline.py                 # ✅ StrawberryYieldPipeline（run / run_from_manifest / 归档）
│   ├── video_io.py                 # ✅ 视频/RTSP 帧源与图像读写（中文路径安全）
│   ├── utils/downloader.py         # ✅ 多线程分段下载（代理 / 断点续传 / 重试）
│   ├── schemas/fruit_schema.py     # ★ 核心解耦数据接口
│   ├── perception/
│   │   ├── mask_utils.py           # ✅ 双通道掩码读取（分支2 / 遮挡共用）
│   │   ├── segmenter.py            # ✅ BaseSegmenter + YoloClassAgnosticSegmenter
│   │   ├── ripeness.py             # ✅ BaseRipenessEstimator + AntiGlareRipenessEstimator
│   │   ├── occlusion.py            # ✅ GeometricOcclusionEstimator（三信号几何估计）
│   │   └── perceptor.py            # ✅ SingleFramePerceptor（单帧联合装配）
│   ├── tracking/tracker.py         # ✅ BaseTracker + CmcBestFrameTracker + 诊断/最佳帧框
│   ├── downstream/
│   │   ├── weight_estimator.py     # ✅ BaseWeightEstimator + PowerLawWeightEstimator
│   │   ├── forecaster.py           # ✅ BaseForecaster + LogisticGrowthForecaster
│   │   └── plotting.py             # ✅ 产量曲线 / 热力图绘制（纯 OpenCV）
│   └── review/anomaly_detector.py  # ✅ BaseAnomalyDetector + RuleBasedAnomalyDetector
├── scripts/
│   ├── setup_environment.py        # ✅ Step 7 GPU 自检 + 权重自动下载/校验
│   ├── fetch_and_prepare_dataset.py# ✅ Step 7 免登录拉取真实数据集 + 4 种格式统一 + 抽样
│   ├── inspect_dataset.py          # ✅ Step 7 数据集质检（JSON + 掩码拼图）
│   ├── diagnose_ripeness.py        # ✅ Step 7 抗反光消融对比 + 阈值标定统计
│   ├── diagnose_video.py           # ✅ Step 7 视频 CMC 消融 + 复核阈值建议
│   ├── run_seg_ablation.py         # ✅ Step 8 A0(640)/A1(960) 真数据消融 + 选优 + 断点续训
│   ├── eval_ripeness_gt.py         # ✅ Step 8 分支 2 真值评测 + 无泄漏校准 + 高光注入
│   ├── prepare_agnostic_dataset.py # ✅ 多类 YOLO-seg -> 单类 0: strawberry
│   ├── train_segmenter.py          # ✅ 训练（8GB 显存 / Windows 多进程安全）
│   ├── infer_segmenter.py          # ✅ 分支1 单图/文件夹推理可视化
│   ├── infer_perception.py         # ✅ 单帧联合感知可视化 + JSON 摘要
│   ├── infer_tracking.py           # ✅ 视频 / RTSP 追踪 + fruits_manifest.json + 视频
│   ├── infer_downstream.py         # ✅ 估重 + 0~14 天预测 + 报告 / 曲线 / 热力图
│   └── run_pipeline.py             # ✅ 全链路统一 CLI（视频模式 / 清单模式）
├── tests/
│   ├── test_schemas.py             # Step 1：25 用例
│   ├── test_segmenter.py           # Step 2：33 用例（Mock 离线）
│   ├── test_ripeness.py            # Step 3：46 用例（全内存合成图）
│   ├── test_tracker.py             # Step 4：52 用例（全内存合成帧）
│   ├── test_downstream.py          # Step 5：44 用例（全内存合成清单）
│   ├── test_review_and_pipeline.py # Step 6：40 用例（复核 + 全链路大闭环）
│   ├── test_diagnostics.py         # Step 7：36 用例（转换 + 诊断 + 下载器纯函数）
│   └── test_experiments.py         # Step 8：74 用例（消融协议 + 续训定位 + GT 评测与校准）
└── outputs/                        # 可视化与 JSON 产物（.gitignore 忽略）
```

---

## 3. 环境与运行

- Python 3.10+（Windows 用 `py -3.10`；路径统一 `pathlib`，跨平台通用）。
- 数据契约为**标准库 `dataclasses` + `unittest`**（用户已确认保留，不切换
  Pydantic / pytest）；PyTorch / Ultralytics / OpenCV / PyYAML 为感知层依赖。
- 环境实测：`ultralytics 8.4.53`、`opencv 4.13.0`、`numpy 2.2.6`、`PyYAML 6.0.3`、
  `scipy 1.15.3`、`torch 2.6.0+cu118`、`torchvision 0.21.0+cu118`；Step 7 已自动下载
  `weights/yolo11n-seg.pt`（COCO 80 类）与真实数据短训权重
  `weights/yolo11n-seg-strawberry.pt`。追踪器内置纯 NumPy 匈牙利分配实现，
  `scipy` 仅作可选加速（缺失自动回退），全部单元测试离线可跑。

```bash
# 全量单元测试（Step 1~11，共 370 用例，全部离线）
py -3.10 -m unittest discover -s tests -v

# 0) 环境自检 + 自动多线程下载 yolo11n-seg.pt（Step 7；代理自动探测 7890）
py -3.10 scripts/setup_environment.py --threads 12

# 0b) 免登录拉取真实草莓实例分割数据集 -> YOLO-seg -> 单类训练集（Step 7）
py -3.10 scripts/fetch_and_prepare_dataset.py --source zenodo --threads 12

# 0c) 真数据质检 + 抗反光消融 + 视频 CMC 诊断（Step 7）
py -3.10 scripts/inspect_dataset.py --src data/processed/agnostic_seg \
    --output-dir outputs/dataset_qa --sample 16
py -3.10 scripts/diagnose_ripeness.py --source data/processed/agnostic_seg/images/val \
    --weights weights/yolo11n-seg-strawberry.pt --output-dir outputs/ripeness_diag
py -3.10 scripts/diagnose_video.py --source data/samples/pan_demo.mp4 \
    --weights weights/yolo11n-seg-strawberry.pt --output-dir outputs/video_diag

# 0d) 真数据小目标消融 A0(640) vs A1(960)：各 60 轮，自动选优到 best_real_v2.pt（Step 8）
py -3.10 scripts/run_seg_ablation.py
py -3.10 scripts/run_seg_ablation.py --resume   # 中断后续训：跑满的复用，未跑满的从 last.pt 接着训

# 0e) 分支 2 真实三档 GT 评测 + train 校准 / val 复测 + 强高光注入消融（Step 8）
py -3.10 scripts/eval_ripeness_gt.py

# 1) 多类分割标注 -> 单类（只读源目录，输出 data/processed/agnostic_seg）
py -3.10 scripts/prepare_agnostic_dataset.py \
    --src <源数据集目录> --dst data/processed/agnostic_seg

# 2) 训练（权重由 setup_environment.py 准备；--dry-run 只打印参数）
py -3.10 scripts/train_segmenter.py --dry-run

# 3) 分支 1 / 单帧联合感知可视化
py -3.10 scripts/infer_perception.py --source data/samples/demo.jpg \
    --weights weights/yolo11n-seg-strawberry.pt --output outputs

# 4) 视频 / RTSP 跨帧追踪（输出 tracking_vis.mp4 + fruits_manifest.json）
py -3.10 scripts/infer_tracking.py --source data/raw/inspect.mp4 \
    --weights weights/yolo11n-seg-strawberry.pt --output outputs \
    --frame-stride 2 --max-frames 600
py -3.10 scripts/infer_tracking.py --source rtsp://user:pwd@host/stream \
    --weights weights/yolo11n-seg-strawberry.pt --no-video

# 5) 下游估重 + 7~14 天预测（输出 inspection_report.json 与两张 PNG）
py -3.10 scripts/infer_downstream.py \
    --manifest outputs/fruits_manifest.json --output outputs

# 6) 全链路一键运行（推荐）—— 视频 / RTSP 模式
py -3.10 scripts/run_pipeline.py --source data/raw/inspect.mp4 \
    --weights weights/yolo11n-seg-strawberry.pt \
    --output-dir outputs/run --frame-stride 2 --max-frames 900 --save-vis

# 6b) 全链路下游模式 —— 只吃 fruits_manifest.json，无需视频 / 权重 / GPU
py -3.10 scripts/run_pipeline.py \
    --manifest outputs/run/fruits_manifest.json --output-dir outputs/run_downstream
```

**Windows 中文路径**：JSON 一律 `Path.write_text`；可视化视频先写纯 ASCII 临时文件再
以 `Path.write_bytes` 复制到目标；本地中文路径视频会先复制到 ASCII 临时文件再交给
`cv2.VideoCapture`。权重文件不存在时脚本直接拒绝退出，杜绝 Ultralytics 隐式下载。

---

## 4. Step 3 算法要点与可调参数

`configs/pipeline.yaml` 中 `perception.ripeness` 与 `perception.occlusion` 全部参数
可调，便于入企拿到真实补光视频后直接调参 / 做消融实验。

| 阶段 | 参数 | 默认 | 说明 |
|---|---|---|---|
| 边界微腐蚀 | `erode_kernel_px` | 2 | 偶数自动升为 3×3 保证对称；`0/1` 关闭 |
| | `min_mask_pixels_for_erode` | 16 | 极小果实跳过，防止掩码消失 |
| 抗反光 | `enable_anti_glare` | true | 消融开关（false = 不做高光剔除） |
| | `glare_v_min / glare_s_max` | 235 / 45 | HSV 中 `V≥235 且 S≤45` 判为镜面高光 |
| | `min_valid_pixel_ratio` | 0.15 | 剔除后有效像素过低则安全回退，避免除零 |
| 双色域打分 | `w_hsv_red / w_lab_a` | 0.55 / 0.45 | 转红面积占比 + Lab `a*` 归一化强度加权 |
| | `hsv_red_h_low / high` | 12 / 165 | OpenCV H 红色跨 0°/180° 两端的双区间 |
| | `lab_a_low / high` | 110 / 180 | `a*` 128 为中性，偏绿更低、偏红更高 |
| 三档阈值 | `green_max / turning_max` | 0.35 / 0.75 | 沿用 Step 1 配置，禁止硬编码 |
| 分类器预留 | `classifier_fusion.enabled` | false | 默认仅走物理色彩通道 |
| 遮挡初估 | `neighbor_dilate_px` | 3 | 邻果掩码膨胀像素 |
| | `w_neighbor_contact / w_solidity_deficit` | 0.85 / 0.85 | 接触率与凸包亏损权重 |
| | `truncated_penalty` | 0.30 | `is_truncated` 时的基础遮挡下限 |

**抗反光消融实测（深红熟果叠加 31.96% 纯白高光）**：开启 `1.000 → RIPE`
（有效像素 1449），关闭 `0.690 → TURNING`（有效像素 2233），差值 `+0.311`；
三档单调 `青 0.000 < 转色 0.600 < 熟 1.000`。
**边界腐蚀实测**：绿叶渗色不腐蚀 `0.910` → 腐蚀后 `1.000`（真实红果 `1.000`）。
**遮挡初估实测**：独立凸椭圆 `0.000` < 邻果紧密贴靠 `0.143` < 叶片咬缺 `0.835`，
贴边截断触发 `0.300` 下限。

---

## 5. Step 4 算法要点与可调参数

| 阶段 | 参数 | 默认 | 说明 |
|---|---|---|---|
| CMC | `enable_cmc` | true | 消融开关；关 / 无帧 / 纹理不足 → 单位矩阵 |
| | `cmc_downscale / cmc_max_corners` | 0.5 / 200 | 下采样灰度 + 稀疏角点数 |
| | `cmc_win_size / cmc_max_level` | 21 / 3 | LK 搜索窗与金字塔层数 |
| | `cmc_min_inlier_ratio` | 0.20 | RANSAC 内点比例下限 |
| 两阶段关联 | `high_conf_thresh / low_conf_thresh` | 0.5 / 0.15 | 高置信先匹配，低置信「挽救」遮挡轨迹 |
| | `iou_match_thresh / low_conf_iou_thresh` | 0.3 / 0.2 | 两阶段 IoU 阈值 |
| 生命周期 | `min_hits / max_age` | 3 / 15 | 幽灵过滤 / 叶片短暂遮挡容忍 |
| 最佳观测帧 | `best_frame.top_k` | 3 | 只取质量分最高 Top-K 帧取中位数，**禁止全周期平均** |
| | `weights.not_truncated / low_occlusion / center / seg_conf` | 0.35 / 0.30 / 0.15 / 0.20 | 四项质量权重 |
| 空间归属 | `room_id / layer_y_splits / zone_frame_span` | R01 / [0.33, 0.67] / 150 | L1/L2/L3 与 Z01/Z02... |

**CMC 消融实测（8 帧非周期纹理，相机每帧水平平移 36px，原始相邻帧 IoU 恒为 0.0526）**

| 配置 | 轨迹数 | IDSW | 清单果数 | 计数误差 |
|---|---|---|---|---|
| `enable_cmc=True`, `min_hits=3` | **1** | **0** | **1** | **0%** |
| `enable_cmc=False`, `min_hits=1` | 8 | 7 | 8 | +700%（重复计数） |
| `enable_cmc=False`, `min_hits=3` | 8 | 7 | 0 | 100%（幽灵过滤后全漏计） |

CMC 实测每帧位移 `≈ -36.0 ~ -36.4 px`（末帧 `-36.09`），7/7 帧成功补偿。

**Top-K 最佳帧实测（入画残缺 180px/occ 0.45 → 中心完整 520px/occ 0.02 → 离画遮挡 220px）**：
质量分 `边缘 0.4025 / 中心 0.9802 / 离画 0.4075`，Top-3 精确锁定中心帧 `[3,4,5]`
→ `面积 520.0px、遮挡 0.020、分数 0.920、RIPE、best_frame_idx=5`；
若对全周期取平均仅 `306.7px`（低估 41%，Top-K 相对提升 **+69.6%**）。
**遮挡保持实测**：连续消失 4 帧后重现 → 仍 1 条 `FruitRecord`，`hit_count=8`、
`max_missed_streak=4`；`get_track_diagnostics()` 可标记「画面中间消失」轨迹。

---

## 6. Step 5 算法要点与可调参数

### 6.1 物理估重（`downstream.weight_estimator`）

```
vis    = max(min_visible_ratio, 1 - occlusion_recovery_gain * occlusion_ratio)
A_full = pixel_area / vis                       # Amodal 遮挡补全（C1）
A_cm2  = A_full * (mm_per_pixel ** 2) / 100     # 按 layer_id 查分层尺度
W_mid  = alpha * A_cm2 ** beta * (1 + gamma * ripeness_score)
delta  = base_rel_uncertainty + occlusion_rel_uncertainty * occlusion_ratio
[W_low, W_high] = W_mid * (1 -/+ delta)
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `enable_occlusion_correction` | true | C1；`false` = C0 基线（直接用可见面积），消融开关 |
| `occlusion_recovery_gain` | 0.85 | 遮挡面积还原增益（保守，留 15% 安全余量） |
| `min_visible_ratio` | 0.35 | 可见比例下限，防止除零 / 面积爆炸 |
| `alpha / beta / gamma_ripeness` | 1.45 / 1.50 / 0.12 | 异速生长幂律先验 `W = α·A^1.5·(1+γM)` |
| `base_rel_uncertainty` | 0.08 | 基础相对半宽 |
| `occlusion_rel_uncertainty` | 0.28 | 遮挡带来的额外相对半宽（区间随遮挡变宽） |
| `calibration.default_mm_per_pixel` | 0.25 | 未分层命中时的全局尺度 |
| `calibration.layer_mm_per_pixel` | L1/L2/L3 = 0.25 | 分层独立标定，入企用标定板填写 |
| `calibration.ridge_lambda` | 0.5 | 小样本校准中围绕 `beta_anchor` 的岭正则 |

* `calibrate_scale_from_reference(ref_mm, ref_px)`：静态方法，`mm/px = ref_mm / ref_px`。
* `fit_calibration(samples)`：对数空间闭式最小二乘，默认只校准 `alpha`（`fit_beta=false`），
  返回校准前后 `alpha` / `beta` 与 MAE / RMSE。
* `estimate()` 输出的 `FruitRecord` **保留原始可见像素面积**（可审计），补全面积与
  全部中间量通过 `last_details` 暴露。

**C0 vs C1 消融实测（12 颗合成草莓，遮挡 0%~55%，真值由整果面积幂律生成）**

| 配置 | MAE | MAPE | 总重偏差 | PICP | 总重预测/真值 |
|---|---|---|---|---|---|
| C0（不补全） | 3.772 g | 36.9% | **-41.6%** | 17% | 63.46 / 108.72 g |
| C1（遮挡补全） | **0.961 g** | **9.2%** | **-10.6%** | **83%** | 97.19 / 108.72 g |

**小样本校准实测**（初始 `alpha` 故意偏离 35%，20 颗带 3% 噪声样本）：
`alpha 0.9425 → 1.4951`（真值 1.45，误差 `+3.1%`），MAE `4.076 → 0.208 g`（**-95%**），
RMSE `4.326 → 0.258`。

### 6.2 生长状态转移（`downstream.forecaster`）

```
s(d) = sigmoid( logit(clamp(s0, eps, 1-eps)) + k * d )
k    = base_logistic_rate * layer_rate_multipliers[layer_id]
growth = 1 + weight_growth_gain * (s* - s0) / (1 - s0)
W_harvest = W_mid * growth * (1 - harvest_loss_rate) * (1 -/+ 逐日扩散项)
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `horizon_days` | 14 | 输出 `day_offset = 0..14` 共 15 天 |
| `harvest_ripeness_thresh` | 0.75 | 首次跨过即计入可采收，**每果只计一次** |
| `base_logistic_rate` | 0.32 | 基准每日 Logistic 速率 |
| `layer_rate_multipliers` | L1 1.15 / L2 1.00 / L3 0.85 | 高光照层更早转色成熟 |
| `weight_growth_gain` | 0.45 | 未熟果继续膨大至采收的最大增重比例 |
| `harvest_loss_rate` | 0.03 | 采收畸形 / 损耗折算 |
| `horizon_uncertainty_per_day` | 0.008 | 逐日不确定性扩散 |
| `score_epsilon` | 0.02 | Logit 平滑截断，避免 `log(0)` |

**物候实测（默认参数）**：青果 `0.20` 在 L1/L2/L3 分别 `7 / 8 / 10` 天成熟；
转色果 `0.55` 为 `3` 天；成熟果 `0.90` 为 `0` 天（当日可采收）。
8 颗混合清单的逐日 `ripe_count = [2,1,0,1,0,1,0,1,0,1,0,0,0,1,0]`，
`sum = 8 = len(fruits)`，每颗果在 `last_schedule` 中只出现一次。

**空间热力**：`build_yield_heatmap()` 输出 `layers × zones` 的 `cells`、
`fruit_count / yield_today / yield_next7 / yield_next14` 四张矩阵与 `totals`，
矩阵求和与逐日预测累计严格一致（用例已交叉校验）。

### 6.3 下游出图

绘图实现在 `src/downstream/plotting.py`（Step 6 从脚本抽取，供主调度器与脚本共用），
`scripts/infer_downstream.py` 仅做 re-export：

* `yield_forecast_curve.png`：0~14 天折线 + 置信区间带 + 7d/14d 参考线 + 累计总量框；
* `yield_heatmap.png`：`layer × zone` 热力网格 + 色标 + 14 天累计；
* 图内文字统一 ASCII（Hershey 字体不含中文字形），中文输出路径走 `imencode` 写盘。

---

## 7. Step 6 算法要点：异常复核与全链路调度

### 7.1 三层复核规则（`review` 段全部可调）

| 层级 | 规则 | 参数 | 默认 | 原因编码 |
|---|---|---|---|---|
| 果级 FP | 轨迹平均分割置信度过低 | `min_mean_seg_conf` | 0.45 | `low_seg_conf` |
| | 最佳帧遮挡依然严重 | `max_occlusion_ratio` | 0.45 | `high_occlusion` |
| | 单果估重中值越界 | `min_weight_g / max_weight_g` | 3 / 65 g | `weight_out_of_range` |
| | 命中帧数刚踩 `min_hits` 边缘 | `min_stable_hits` | 4 | `unstable_track` |
| 轨迹级 FN | 画面中央非边缘突然中断 | `flag_mid_screen_drop` | true | `mid_screen_track_drop` |
| | 追踪期间反复丢帧 | `max_missed_streak_warn` | 3 | `frequent_track_loss` |
| 帧级 | 拉普拉斯方差过低（运动模糊） | `blur_laplacian_min` | 45.0 | `blur` |
| | 强过曝反光像素占比超标 | `frame_glare_ratio_max` | 0.25 | `glare` |
| | 掩码外高饱和红色果簇 | `unsegmented_red_min_area_px` | 180 px | `suspected_miss` |

* **只标记不删除**：`RuleBasedAnomalyDetector.detect()` 用 `dataclasses.replace`
  返回新清单，`needs_review=True` + `review_reasons=[...]`（按固定顺序去重）。
* **轨迹级规则直接消费** `tracker.get_track_diagnostics()` 的
  `mean_seg_conf` / `ended_mid_screen` / `max_missed_streak`，无需回头改追踪器。
* **帧级 `suspected_miss`** 是密集遮挡漏检最直观的物理证据：在 HSV 红区间
  （`H<=12` 或 `H>=165`，`S>=60`，`V>=40`）内取连通块，剔除已分割掩码
  （膨胀 3px）后保留 `area>=180px` 且 `extent>=0.25` 的紧凑团块，输出外接框。
* `build_review_summary()` 输出标准化复核队列：总果数 / 需复核数 / 复核占比 /
  按原因分布 / 按层分布 / 帧级异常分布 / 疑似漏检帧号列表。
* `save_review_cards()` 把需复核果与帧级异常裁成带标注的小图（`imencode` 写盘），
  果级卡片按**最佳帧检测框**定位（`tracker.get_best_frame_bboxes()`），
  相机平移场景下不会裁到空背景。

**C2 复核减负消融实测（25 颗健康果 + 5 颗各注入一种缺陷）**

| 指标 | 数值 |
|---|---|
| 需人工复核 | **5 / 30 = 16.7%** |
| 自动放行 | **25 / 30 = 83.3%** |
| 异常召回（5 颗缺陷全部拦截） | **100%** |
| 误报 | **0** |
| 原因分布 | `low_seg_conf=1, high_occlusion=1, weight_out_of_range=1, unstable_track=1, mid_screen_track_drop=1` |

### 7.2 全链路主调度器（`src/pipeline.py`）

```python
from src.pipeline import StrawberryYieldPipeline

pipe = StrawberryYieldPipeline.from_config(
    "configs/pipeline.yaml", weights="weights/yolo11n-seg-strawberry.pt"
)
report = pipe.run("data/raw/inspect.mp4", output_dir="outputs/run")
print(report.fruits[0].weight_low_g, report.forecasts[0].ripe_count)

# 上游清单解耦起跑（无视频 / 无权重 / 无 GPU）
report2 = StrawberryYieldPipeline.from_config().run_from_manifest(
    "outputs/run/fruits_manifest.json", output_dir="outputs/run_downstream"
)
```

* **自动装配 6 个模块**：`YoloClassAgnosticSegmenter` → `AntiGlareRipenessEstimator`
  + `GeometricOcclusionEstimator` → `CmcBestFrameTracker` →
  `PowerLawWeightEstimator` → `RuleBasedAnomalyDetector` → `LogisticGrowthForecaster`；
  构造函数支持逐个注入（测试只 Mock 分支 1，其余五段跑真实代码）。
* `run()` 依次执行：逐帧感知 → 帧级旁路检查 → `tracker.update()` →
  结算 `finalize()` → **估重** → **复核**（此时重量已回填，可判 `weight_out_of_range`）
  → 预测与热力 → `InspectionReport`；附带产物写入 `pipe.last_artifacts`。
* `export_artifacts()` 一键归档 5 个 JSON/PNG + `review_cards/` + 可选
  `tracking_vis.mp4`；`run_from_manifest()` 会复用清单里的 `track_diagnostics`，
  保证下游模式的复核结论与上游完全一致。
* `run()` 支持本地视频、RTSP/HTTP 流、内存帧迭代器；`--frame-stride` / `--max-frames`
  控制抽样；权重不存在时 CLI 直接拒绝退出。

**全链路端到端实测（8 帧合成平移视频，每帧平移 36px，三层各一颗草莓 + 1 处未分割红色果簇，
仅 Mock 分支 1）**

| 项目 | 实测 |
|---|---|
| CMC | 7/7 帧成功补偿，累计位移 `-252.456px`（真值 `-252`，误差 0.18%） |
| 去重 | 8 帧 → **3 条** `FruitRecord`，IDSW 0，层归属 `L1/L2/L3` 各 1 |
| 成熟度 | 青 `0.000` / 转色 `0.597` / 熟 `1.000`，三档全对 |
| 估重 | `6.32–7.42 / 6.77–7.95 / 7.08–8.31 g`（分层尺度一致，区间随成熟度上移） |
| 预测 | Day0 `1 颗 9.95–11.69g`、Day3 `1 颗 7.83–9.64g`、Day14 `1 颗 7.35–10.81g`，合计 3 颗 |
| 帧级复核 | 8 帧全部命中 `suspected_miss`，外接框精确锁定注入区域（如 `324px` 果簇） |
| 产物 | `fruits_manifest.json` / `inspection_report.json` / `review_queue.json` / 2 张 PNG / 8 张复核卡片 |

---

## 8. Step 7 真实数据与诊断工具链

### 8.1 数据与权重来源（全部免登录公开源）

| 对象 | 来源 | 许可证 / 说明 |
|---|---|---|
| 预训练权重 | `github.com/ultralytics/assets` releases `v8.3.0/yolo11n-seg.pt` | 6.18 MB，`task=segment`，80 类 COCO |
| 真实数据集 A | Zenodo record `6656332`（DOI `10.5281/zenodo.6656332`）| **CC-BY-4.0**，Machado, Pedro，2022-06-17 |
| 真实数据集 B | StrawDI_Db1（DOI `10.5281/zenodo.14648985`）| **仅学术 / 非商业用途，禁止再分发** |

> 两个数据集均**不随本仓库分发**：`data/` 与 `weights/` 已在 `.gitignore` 中排除，
> 由 `scripts/fetch_and_prepare_dataset.py --source zenodo|strawdi` 在本地按需拉取转换。
> 复用时请遵守各自的许可证，特别是 StrawDI_Db1 的「禁止再分发」条款。

数据集原始形态：**222 张真实温室草莓照片（640×360）+ 222 个 labelme JSON**，
共 3133 个多边形，其中草莓果实 1768 个（`Mature` 785 / `Green` 692 /
`Semi-Mature` 291），另有 `Pipe` / `Flower` / `Runner` / `Old-Truss` / `Old-Leaf`
等非果实标注（按标签白名单过滤，不参与训练）。

清洗与划分全流程记录在 `data/processed/agnostic_seg/dataset_source.json`：

| 阶段 | 结果 |
|---|---|
| 解析 labelme | 222 张 → 188 张含果实多边形（34 张全景图无果实标注，跳过） |
| 去重 | 发现 **18 组跨 train/test 完全重复图**（源数据集自带的泄漏），移除 18 张 |
| 重新划分 | 因存在跨 split 泄漏，丢弃源划分，按 `seed=42` 重划 **136 train / 34 val** |
| 单类归并 | 1628 个实例全部归并为 `0: strawberry`，0 行非法标注、0 行丢弃 |
| 成熟度覆盖 | 84 张图同时含青果 / 转色 / 成熟（满足分层抽样优先条件） |

> 说明：该数据集部分全景图标注较稀疏（可见果实多于标注框），适合做**流程冒烟
> 与阈值标定**，不适合作为最终精度基线；入企后需用自采集数据重训。

### 8.2 数据拉取与格式统一（`scripts/fetch_and_prepare_dataset.py`）

* **四种源**：`zenodo`（REST API + 文件清单）/ `hf`（直连失败自动切 `hf-mirror.com`）/
  `github`（codeload 源码包）/ `local`（已下载目录复跑）；
* **四种标注格式**：labelme 多边形、COCO JSON 多边形（RLE 计数并跳过）、
  逐实例 PNG 掩码（`findContours` + `approxPolyDP`）、原生 YOLO-seg（合法性校验）；
* **抽样**：`--max-images`（默认 600）才触发分层抽样，按主导成熟度分桶 +
  最大余数配额，桶内优先多阶段样本；200~600 张全量保留；
* **划分**：`--split-policy auto` 检测到跨 split 重复即自动改为随机 8:2；
* **下载**：`src/utils/downloader.py` 多线程 HTTP Range 分段（默认 12 线程）、
  代理自动探测（`HTTPS_PROXY` → 本机 `7890/1080`）、断点续传、分片重试。

### 8.3 三个诊断脚本

| 脚本 | 产物 | 关键内容 |
|---|---|---|
| `inspect_dataset.py` | `dataset_qa_report.json` + `dataset_qa_grid.png` | 图数/实例数、空标注/缺标注、非法行、小中大目标占比、bbox IoU≥0.65 粘连对、类别/分辨率/点数分布；16 张抽样半透明多边形拼图 |
| `diagnose_ripeness.py` | `ripeness_ablation.png` + `ripeness_calibration_stats.json` | 左右并排「关闭 vs 开启抗反光」，逐果标 `阶段 分数`；高光占比、HSV/Lab 分位、边界聚集、`pipeline.yaml` 调参建议 |
| `diagnose_video.py` | `video_diagnostics.json` + `video_diagnostics.png` | CMC 开/关轨迹与清单对比、逐帧拉普拉斯方差与高光占比、`blur_laplacian_min` / `frame_glare_ratio_max` 建议 |

三个脚本的核心函数都接受 **注入 `BaseSegmenter`**（`diagnose_video` 还接受内存帧
迭代器），因此 `tests/test_diagnostics.py` 用 Mock 分割器 + 合成图全离线覆盖。

### 8.4 真数据实测结果

| 项目 | 实测 |
|---|---|
| 环境 | Python 3.10.11 / PyTorch 2.6.0+cu118 / CUDA 11.8 / RTX 4060 Laptop 8 GB |
| 兼容性修复 | 原 `torchvision 0.21.0+cpu` 缺 CUDA NMS，已换装 `0.21.0+cu118`（否则训练在 NMS 处报错） |
| 1 轮 GPU 冒烟 | `smoke_gpu_check`：17 个 batch / 4.7 s，显存峰值 **1.80 GB**，权重导出 6.0 MB，零报错 |
| 20 轮短训 | Box mAP50 **0.775** / Mask mAP50 **0.753** / Recall 0.72，显存 1.98 GB，耗时 1 min 50 s |
| 数据集质检 | 170 图 / 1628 实例，非法行 0，粘连对 0，小目标占 88.6%（全景图远景果多） |
| 抗反光消融 | 34 图 / 193 实例；果面高光 p95 = 0.062（该数据集为自然散射光，几乎无镜面高光），阶段变化 0 —— 说明阈值在本批数据上不误伤，实际补光场景仍需按 8.3 的建议复核 |
| 视频 CMC | 32 帧真实像素平移巡检视频（141 px 行程）：CMC 估计 **-142.1 px**（误差 **0.8%**），31/32 帧成功补偿；清单 21 vs 关闭时 22 |

> 演示视频 `data/samples/pan_demo.mp4` 由**真实草莓照片**按固定步长平移裁切生成
> （真实像素、已知真值行程），仅用于验证 CMC 与画质统计链路，不是合成数据训练集。

### 8.5 已知限制

- 数据集的标注不是「全图穷举」，远景小果漏标较多，20 轮模型只能作为**流程演示**，
  不能当作产线精度；
- 尚未拿到植物工厂**强补光**视频，抗反光阈值（`glare_v_min` / `glare_s_max`）
  与 `frame_glare_ratio_max` 仍需入企后用真实补光画面标定；
- 自动下载依赖外网，受限网络下脚本会逐个镜像回退并明确报错，不会静默失败。

---

## 9. Step 8 真数据实验包

**一句话结论**：960 高分辨率在 88.6% 小目标的真实数据集上把 Mask mAP50 抬了
**+3.51 pt**（0.7845 → 0.8196）、召回 **+3.33 pt**，代价是延迟 +27.8%、训练显存
1.84 → 3.89 GB；分支 2 在真实三档 GT 上用 train 校准把 val Macro-F1 从
**0.7360 提到 0.7926**；抗反光在真图强高光下把熟果保持率从 **4.6% 拉到 76.3%**。

完整实验总表见 **`outputs/step8_experiments/benchmark_summary.md`**（真数据与合成
受控消融严格分表）。

### 9.1 分支 1 真数据小目标消融（A0 vs A1）

同一份 136 train / 34 val 划分、同一随机种子，**唯一自变量是 `imgsz`**；`batch`
8→4 是 8 GB 显存的必要副作用，且 `nbs=64` 的名义批量梯度累积让两组优化步数一致。

| 组 | imgsz | batch | Box mAP50 | Mask mAP50 | Mask mAP50-95 | P | R | 延迟 | 显存 | 耗时 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 640 | 8 | 0.8154 | 0.7845 | 0.4218 | 0.7436 | 0.7486 | 10.38 ms | 1.844 GB | 228 s |
| **A1** | 960 | 4 | **0.8242** | **0.8196** | **0.4542** | **0.7507** | **0.7819** | 13.27 ms | 3.885 GB | 376 s |

选优规则 `0.6×Mask mAP50 + 0.4×Mask Recall` → **A1 = 0.8045 vs A0 = 0.7701**，
最优权重落地 `weights/best_real_v2.pt`（imgsz=960，配 `weights/best_real_v2.json`）。
指标明细：`outputs/step8_experiments/ablation_a_seg.json`。

`--resume` 支持断点续训：已跑满的组复用现有权重只补验证，未跑满的从 `last.pt`
续训（超参由 checkpoint 恢复）。注意 Ultralytics 续训会把 `results.csv` 的 `time`
列重置，脚本用 `total_train_seconds` 记总时长。

### 9.2 分支 2 真实三档 GT 评测与无泄漏校准

真值取自 labelme 原始标注（`Green / Semi-Mature / Mature`），processed 图与 raw 图
必须 MD5 一致才采纳；同图多份标注按「多边形数与训练标签行数一致」裁决，禁止依赖
扫描顺序。**阈值只在 train 上搜索，val 只做最终复测**。

| 指标 | 默认 0.35 / 0.75 | 校准 0.13 / 0.65 | Δ |
|---|---|---|---|
| Accuracy | 0.8177 | **0.8702** | +5.25 pt |
| Macro-F1 | 0.7360 | **0.7926** | +5.67 pt |
| green F1 | 0.9590 | 0.9902 | +3.12 pt |
| turning F1 | 0.4310 | 0.5253 | +9.43 pt |
| ripe F1 | 0.8179 | 0.8625 | +4.46 pt |

默认阈值下 56 颗转色果有 33 颗被划进熟果（`turning_max=0.75` 过宽），是主要瓶颈。
**推荐阈值只写进报告，未覆盖 `configs/pipeline.yaml`**（既有用例仍按 0.35/0.75 断言）。

强高光注入（真实熟果叠加 25%–35% 高光，实测覆盖 29.8%）：抗反光**开**熟果保持率
**76.32%** vs **关 4.61%**（+71.7 pt）；但在自然散射光的原始 val 上两者为
0.7360 vs 0.7382（开启略低 0.22 pt，该数据集几乎无高光可剔，差异属噪声）。
结论：补光产线必须保持开启。

### 9.3 零 Mock 全链路实跑

`weights/best_real_v2.pt` + `imgsz=960` 跑 `data/samples/pan_demo.mp4`，产物在
`outputs/step8_experiments/e2e_real/`：27 颗去重果（青 19 / 转色 1 / 熟 7）、
L1/L2/L3 = 5/12/10、CMC 累计 −142.099 px（真值 −141，误差 0.8%）、
当日可采收 7 颗 32.7–51.2 g、14 天累计 16 颗 29.3–56.3 g、复核 24/27（88.9%）。
`InspectionReport.load_json()` 往返逐字节一致。

⚠️ **必须说明**：该片无尺度参考物，`mm/px` 用配置默认值，单果重量中位仅
0.86–1.13 g（正常 10–30 g），因此 21 颗触发 `weight_out_of_range` —— 这是
**尺度未标定**而非估重失效，复核模块按设计把它们全部拦下。上产线需先做现场标定。

### 9.4 可视化修复

`_draw_overlay` 原先按 bbox 左上角直接写字，贴右/上边界的标签会被画布裁断，且
"画框-写字"单遍循环会让后续果实的边框压住前面的标签。已改为**两遍绘制**
（先全部画框、再统一写字）+ **按实际字宽夹进画布** + **标签碰撞避让**
（放不下退化为 `IDxx`）。

---

## 10. 边界与当前状态

- ✅ Step 1：骨架 + 数据契约 + 配置 + 25 个冒烟用例。
- ✅ Step 2：分支 1 分割器（强制 `retina_masks=True`、原图分辨率像素面积、
  `border_margin_px=3` 截断判定、严格 `List[InstanceMask]`）、单类数据集工具、
  训练 / 推理脚本、33 个离线用例。
- ✅ Step 3：分支 2 抗反光成熟度判别、单帧几何遮挡初估、单帧联合装配、
  联合可视化脚本、46 个离线用例。
- ✅ Step 4：CMC + 两阶段关联 + 生命周期 + Top-K 最佳帧 + 按层/区段归属 +
  诊断元数据 + 视频/RTSP 脚本、52 个离线用例；Step 1~3 用例 100% 向后兼容通过。
- ✅ Step 5：幂律估重（遮挡补全 + 分层尺度 + 区间）、小样本闭式校准、
  Logistic 逐果物候推演、0~14 天 `DailyForecast`、`layer × zone` 热力矩阵、
  下游出图脚本、44 个离线用例；C0/C1 消融与「每果只计一次」守恒均实测通过。
- ✅ Step 6：果级/轨迹级/帧级三层异常复核、复核队列与标框卡片、全链路主调度器
  （`run` / `run_from_manifest` / `export_artifacts`）、统一 CLI、40 个离线用例；
  C2 复核减负 16.7% 复核占比 + 100% 召回，全链路 8 帧端到端实测通过。
- ✅ Step 7：GPU 自检 + 权重自动下载、免登录真实数据集拉取（labelme → YOLO-seg →
  单类）、去重/抽样/8:2 划分、三个真数据诊断脚本、1 轮 GPU 冒烟 + 20 轮短训、
  36 个离线用例；全量 **276 用例**通过。
- ✅ Step 8：A0/A1 真数据小目标消融（Mask mAP50 0.7845 → 0.8196）、分支 2 真实
  三档 GT 评测与无泄漏校准（Macro-F1 0.7360 → 0.7926）、强高光注入消融
  （76.3% vs 4.6%）、零 Mock 全链路实跑、`--resume` 断点续训、可视化标签截断/
  压字修复、74 个新增离线用例；全量 **350 用例**通过。
- ❌ 未编写任何前端 / Web / GUI。
- ⚠️ 真实补光视频与产线级精度尚未接入：Step 7 已打通「真实数据 → 训练 → 诊断」
  全自动链路，但公开数据集标注稀疏、无强补光样本；入企后需替换自采数据并按
  `diagnose_ripeness.py` / `diagnose_video.py` 输出的建议重新标定阈值
  （`fit_calibration` / `calibrate_growth_rate` 已提供在线校准入口）。
