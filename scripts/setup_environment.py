"""Step 7：运行环境自检 + 预训练权重自动下载。

职责
----
1. **环境自检**：Python 版本、PyTorch / CUDA / GPU 型号与显存、Ultralytics /
   OpenCV / NumPy 版本、项目磁盘余量、权重目录可写性；
2. **权重自动下载**：``weights/yolo11n-seg.pt`` 缺失时，按「官方 GitHub Releases
   → 公开镜像」顺序多线程分段下载（``src/utils/downloader.py``），已存在则按
   文件大小与可加载性校验后复用；
3. **可加载性验证**：用 Ultralytics 真正 ``YOLO(...)`` 一次，确认 ``task=segment``。

设计约束
--------
* 只下载**预训练权重**，不触碰数据集（数据集由 ``fetch_and_prepare_dataset.py`` 负责）；
* 下载 URL 全部显式列出，不做隐式「猜地址」；失败时逐条打印尝试记录；
* 报告同时打印到控制台并写入 ``outputs/env_check.json``（中文路径安全）。

用法
----
    py -3.10 scripts/setup_environment.py                 # 自检 + 下载 + 校验
    py -3.10 scripts/setup_environment.py --skip-download  # 只自检
    py -3.10 scripts/setup_environment.py --proxy 127.0.0.1:7890 --threads 12
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# 允许以 `py -3.10 scripts/setup_environment.py` 直接运行（Windows / Linux 通用）
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.downloader import (  # noqa: E402
    DownloadResult,
    detect_proxy,
    parallel_download,
)

# 官方发布地址（Ultralytics assets release）与公开镜像回退
WEIGHT_CANDIDATES: List[Dict[str, str]] = [
    {
        "label": "github-release-v8.3.0",
        "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt",
    },
    {
        "label": "github-release-v8.4.0",
        "url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n-seg.pt",
    },
    {
        "label": "ghproxy-mirror",
        "url": "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-seg.pt",
    },
]
DEFAULT_WEIGHT_PATH = "weights/yolo11n-seg.pt"
EXPECTED_MIN_BYTES = 3 * 1024 * 1024  # yolo11n-seg 约 5.9MB，低于 3MB 视为异常


# --------------------------------------------------------------------------- #
# 环境自检
# --------------------------------------------------------------------------- #
def gpu_report() -> Dict[str, Any]:
    """采集 Python / PyTorch / CUDA / GPU 信息（任何一项缺失都不抛异常）。"""
    report: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": None,
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "gpu_compute_capability": None,
        "gpu_count": 0,
    }
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 环境缺 torch
        report["torch_error"] = str(exc)
        return report

    report["torch"] = torch.__version__
    report["cuda_available"] = bool(torch.cuda.is_available())
    report["cuda_version"] = getattr(torch.version, "cuda", None)
    try:
        report["cudnn_version"] = torch.backends.cudnn.version()
    except Exception:  # pragma: no cover - 老版本 torch 无此接口
        report["cudnn_version"] = None
    if report["cuda_available"]:
        report["gpu_count"] = int(torch.cuda.device_count())
        props = torch.cuda.get_device_properties(0)
        report["gpu_name"] = props.name
        report["gpu_total_memory_gb"] = round(props.total_memory / 1024**3, 2)
        report["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    return report


def library_report() -> Dict[str, Optional[str]]:
    """采集推理链路依赖版本。"""
    versions: Dict[str, Optional[str]] = {}
    for name in ("ultralytics", "cv2", "numpy", "yaml"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except ImportError:
            versions[name] = None
    return versions


def disk_report(paths: Optional[List[Path]] = None) -> Dict[str, Dict[str, float]]:
    """统计关键目录所在磁盘的剩余空间（GB）。"""
    targets = paths or [PROJECT_ROOT]
    result: Dict[str, Dict[str, float]] = {}
    for target in targets:
        anchor = Path(target)
        while not anchor.exists() and anchor != anchor.parent:
            anchor = anchor.parent
        try:
            usage = shutil.disk_usage(anchor)
        except OSError:  # pragma: no cover - 极端路径
            continue
        result[str(anchor)] = {
            "total_gb": round(usage.total / 1024**3, 1),
            "free_gb": round(usage.free / 1024**3, 1),
        }
    return result


def collect_environment() -> Dict[str, Any]:
    """汇总一次完整的环境自检结果。"""
    libs = library_report()
    gpu = gpu_report()
    warnings: List[str] = []
    if not gpu["cuda_available"]:
        warnings.append("CUDA 不可用：训练将回退 CPU，速度会显著变慢")
    if libs.get("ultralytics") is None:
        warnings.append("未安装 ultralytics：无法加载 / 训练分割模型")
    if libs.get("cv2") is None:
        warnings.append("未安装 opencv-python：图像与视频诊断不可用")
    if gpu["gpu_total_memory_gb"] is not None and gpu["gpu_total_memory_gb"] < 6:
        warnings.append("显存低于 6GB：建议把 runtime.batch 降到 4 并开启 half")
    return {
        "gpu": gpu,
        "libraries": libs,
        "disk": disk_report([PROJECT_ROOT, Path("weights")]),
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# 权重下载与校验
# --------------------------------------------------------------------------- #
def verify_weight(path: Path) -> Dict[str, Any]:
    """用 Ultralytics 实际加载权重，返回 ``{ok, task, classes, error}``。"""
    info: Dict[str, Any] = {"ok": False, "task": None, "classes": None, "error": None}
    if not path.is_file():
        info["error"] = f"文件不存在：{path}"
        return info
    size = path.stat().st_size
    if size < EXPECTED_MIN_BYTES:
        info["error"] = f"文件过小（{size} 字节），疑似下载不完整"
        return info
    try:
        from ultralytics import YOLO  # lazy import

        model = YOLO(str(path))
        info["task"] = getattr(model, "task", None)
        names = getattr(model, "names", None)
        info["classes"] = len(names) if names is not None else None
        info["ok"] = info["task"] == "segment"
        if not info["ok"]:
            info["error"] = f"权重任务类型为 {info['task']}，期望 segment"
    except Exception as exc:  # noqa: BLE001 - 加载失败原因原样上报
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def download_weights(
    weight_path: Path,
    *,
    proxy: Optional[str] = None,
    threads: int = 8,
    candidates: Optional[List[Dict[str, str]]] = None,
    force: bool = False,
    quiet: bool = False,
) -> Dict[str, Any]:
    """按候选顺序下载权重直到成功，返回下载 + 校验摘要。"""
    path = Path(weight_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    attempts: List[Dict[str, Any]] = []

    if path.is_file() and not force:
        info = verify_weight(path)
        if info["ok"]:
            attempts.append({"url": "(local)", "ok": True, "note": "已存在且校验通过"})
            return {
                "path": str(path),
                "reused": True,
                "bytes": path.stat().st_size,
                "attempts": attempts,
                "verify": info,
            }
        attempts.append(
            {"url": "(local)", "ok": False, "note": f"本地文件不可用：{info['error']}"}
        )
        path.unlink(missing_ok=True)

    last_error: Optional[str] = None
    for candidate in candidates or WEIGHT_CANDIDATES:
        url = candidate["url"]
        label = candidate.get("label", url)
        try:
            result: DownloadResult = parallel_download(
                url,
                path,
                threads=threads,
                proxy=proxy,
                expected_bytes=None,
                progress=not quiet,
                quiet=quiet,
            )
            info = verify_weight(path)
            attempts.append(
                {
                    "url": url,
                    "label": label,
                    "ok": bool(info["ok"]),
                    "bytes": result.total_bytes,
                    "sha256": result.sha256,
                    "speed_mbps": round(result.speed_mbps, 2),
                    "error": info["error"],
                }
            )
            if info["ok"]:
                return {
                    "path": str(path),
                    "reused": result.reused,
                    "bytes": result.total_bytes,
                    "sha256": result.sha256,
                    "threads": result.threads,
                    "elapsed_s": round(result.elapsed_s, 2),
                    "attempts": attempts,
                    "verify": info,
                }
            last_error = info["error"]
            path.unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - 逐个镜像回退
            last_error = f"{type(exc).__name__}: {exc}"
            attempts.append({"url": url, "label": label, "ok": False, "error": last_error})

    return {
        "path": str(path),
        "reused": False,
        "bytes": 0,
        "attempts": attempts,
        "verify": {"ok": False, "error": last_error or "全部候选地址下载失败"},
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        description="环境自检（GPU/CUDA/依赖）+ 自动多线程下载 yolo11n-seg 预训练权重"
    )
    parser.add_argument("--weights", default=DEFAULT_WEIGHT_PATH, help="权重落盘路径")
    parser.add_argument("--threads", type=int, default=8, help="下载并发分片数")
    parser.add_argument(
        "--proxy",
        default="auto",
        help='代理地址，默认 auto（探测环境变量与本机 7890/1080）；传 "none" 强制直连',
    )
    parser.add_argument("--force", action="store_true", help="已存在也强制重新下载")
    parser.add_argument("--skip-download", action="store_true", help="只做环境自检")
    parser.add_argument("--skip-gpu", action="store_true", help="跳过 GPU 自检（CI 用）")
    parser.add_argument(
        "--output", default="outputs/env_check.json", help="自检报告 JSON 落盘路径"
    )
    return parser


def _print_environment(env: Dict[str, Any]) -> None:
    """控制台打印环境摘要。"""
    gpu = env["gpu"]
    libs = env["libraries"]
    print("============ 运行环境自检 ============")
    print(f"Python        : {gpu['python']}  ({gpu['executable']})")
    print(f"PyTorch       : {gpu['torch']}  CUDA={gpu['cuda_version']}  cuDNN={gpu['cudnn_version']}")
    if gpu["cuda_available"]:
        print(
            f"GPU           : {gpu['gpu_name']}  "
            f"{gpu['gpu_total_memory_gb']} GB  cc={gpu['gpu_compute_capability']}  "
            f"count={gpu['gpu_count']}"
        )
    else:
        print("GPU           : (CUDA 不可用)")
    print(
        "依赖          : ultralytics={ultralytics}  opencv={cv2}  numpy={numpy}".format(
            **{k: (v or "缺失") for k, v in libs.items()}
        )
    )
    for path, usage in env["disk"].items():
        print(f"磁盘 {path} : 剩余 {usage['free_gb']} GB / {usage['total_gb']} GB")
    for warning in env["warnings"]:
        print(f"[警告] {warning}")
    print("=====================================")


def main(argv: Optional[list] = None) -> Dict[str, Any]:
    """命令行入口：自检 → 下载 → 校验 → 落盘报告。"""
    args = build_parser().parse_args(argv)
    proxy = detect_proxy(None if args.proxy == "auto" else args.proxy)

    env = collect_environment() if not args.skip_gpu else {}
    env["proxy"] = proxy
    if not args.skip_gpu:
        _print_environment(env)
    else:
        env["gpu"] = {"skipped": True}
        env["libraries"] = library_report()
        env["disk"] = disk_report([PROJECT_ROOT])
        env["warnings"] = []

    if not args.skip_download:
        print(f"检查预训练权重：{args.weights}")
        weights = download_weights(
            Path(args.weights),
            proxy=proxy,
            threads=max(1, args.threads),
            force=args.force,
        )
        env["weights"] = weights
        verify = weights.get("verify") or {}
        if verify.get("ok"):
            print(
                f"[OK] 权重可用：{weights['path']}  "
                f"{weights['bytes'] / 1048576.0:.2f} MB  task={verify['task']}  "
                f"classes={verify['classes']}  sha256={(weights.get('sha256') or '复用')}"
            )
        else:
            print(f"[失败] 权重不可用：{verify.get('error')}")
            for attempt in weights.get("attempts", []):
                print(f"   - {attempt.get('label') or attempt.get('url')}: {attempt.get('error') or 'ok'}")
    else:
        env["weights"] = {"skipped": True}

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入：{output}")
    return env


if __name__ == "__main__":
    main()
