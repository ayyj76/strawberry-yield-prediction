"""StrawDI_Db1 断点续传守护：失败自动重试，压缩包完整后自动接上清洗。

为什么需要它：官方只提供 Google Drive 单文件（4.09 GB），下载配额按**文件**计，
紧张时速率会从 5–15 MB/s 掉到个位数 KB/s，甚至连接刚建立就被服务端掐断。与其
人工盯着，不如交给它反复探测重试——已完成的分块记在 ``.chunks.json`` 里，
重试既不重下也不会把已下数据作废。

用法::

    py -3.10 scripts/resume_strawdi.py            # 守护：反复重试直到下载+清洗完成
    py -3.10 scripts/resume_strawdi.py --once     # 只试一轮（供定时任务调用）
    py -3.10 scripts/resume_strawdi.py --status   # 只看进度，不下载

进程锁：同一时间只允许一个实例写 ``.part``，否则并发写会拼出坏文件。
每轮下载跑在**子进程**里并带墙钟上限，卡死的连接会被直接杀掉重来。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import fetch_and_prepare_dataset as fd  # noqa: E402
from src.utils.downloader import build_opener  # noqa: E402

ARCHIVE = PROJECT_ROOT / "data" / "raw" / "_download" / "StrawDI_Db1.zip"
TARGET_DATASET = PROJECT_ROOT / "data" / "processed" / "strawdi_seg"
LOCK_PATH = PROJECT_ROOT / "data" / "raw" / "_download" / ".strawdi.lock"
LOG_PATH = PROJECT_ROOT / "data" / "raw" / "_download" / "strawdi_download.log"
DEFAULT_PROXY = "http://127.0.0.1:7890"

# 限速判定：1 MB 探针在 12 s 内至少要到 80 KB/s 才值得开正式下载
PROBE_BYTES = 1 << 20
PROBE_BUDGET = 12.0
PROBE_MIN_KBPS = 80.0


# --------------------------------------------------------------------------- #
# 进程锁
# --------------------------------------------------------------------------- #
def acquire_lock(path: Path):
    """拿排他锁；已被别的进程持有时返回 ``None``（不阻塞）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")  # noqa: SIM115 - 需要跨函数持有
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except OSError:
        handle.close()
        return None


def release_lock(handle) -> None:
    if handle is None:
        return
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        handle.close()


# --------------------------------------------------------------------------- #
# 进度
# --------------------------------------------------------------------------- #
def downloaded_bytes() -> int:
    """已完成的字节数。

    分块下载会把 ``.part`` 预分配到最终大小，所以**不能**用文件长度判断进度，
    必须读 ``.chunks.json`` 里已完成块的计数。
    """
    total = fd.STRAWDI_TOTAL_BYTES
    if ARCHIVE.is_file() and ARCHIVE.stat().st_size == total:
        return total
    manifest = ARCHIVE.with_suffix(ARCHIVE.suffix + ".chunks.json")
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            chunk_size = int(data.get("chunk_size", 0))
            if int(data.get("total", -1)) == total and chunk_size > 0:
                return min(total, chunk_size * len(data.get("done", [])))
        except (OSError, ValueError, TypeError):
            pass
    state = ARCHIVE.with_suffix(ARCHIVE.suffix + ".state.json")
    if state.is_file():
        try:
            return min(total, int(json.loads(state.read_text(encoding="utf-8")).get("offset", 0)))
        except (OSError, ValueError, TypeError):
            pass
    return 0


def report_progress(prefix: str = "") -> float:
    """打印并返回完成百分比。"""
    total = fd.STRAWDI_TOTAL_BYTES
    got = downloaded_bytes()
    done = got >= total
    label = "已完成" if done else f"{100.0 * got / total:5.2f}%"
    print(f"{prefix}[strawdi] {got / 1073741824:.2f} / {total / 1073741824:.2f} GB　{label}", flush=True)
    return 100.0 if done else 100.0 * got / total


def archive_complete() -> bool:
    return ARCHIVE.is_file() and ARCHIVE.stat().st_size == fd.STRAWDI_TOTAL_BYTES


def dataset_ready() -> bool:
    return (TARGET_DATASET / "data.yaml").is_file()


# --------------------------------------------------------------------------- #
# 限速探测
# --------------------------------------------------------------------------- #
def probe_speed(proxy: str) -> float:
    """测一小段真实吞吐（KB/s）。限速时新连接会被秒掐，这个探针能立刻看出来。"""
    try:
        token = fd._strawdi_confirm_token(proxy, fd.STRAWDI_FILE_ID)
        url = (
            "https://drive.usercontent.google.com/download"
            f"?id={fd.STRAWDI_FILE_ID}&export=download&confirm=t&uuid={token}"
        )
        # 取文件中部一段，避开代理缓存
        start = 1_500_000_000
        request = urllib.request.Request(
            url,
            headers={"Range": f"bytes={start}-{start + PROBE_BYTES - 1}", "Accept-Encoding": "identity"},
        )
        opener = build_opener(proxy)
        began = time.time()
        got = 0
        with opener.open(request, timeout=PROBE_BUDGET) as response:
            while got < PROBE_BYTES and time.time() - began < PROBE_BUDGET:
                piece = response.read(1 << 16)
                if not piece:
                    break
                got += len(piece)
        return got / 1024.0 / max(time.time() - began, 1e-6)
    except Exception as exc:  # noqa: BLE001 - 探测失败一律当限速
        print(f"[strawdi] 探测失败：{type(exc).__name__}: {exc}", flush=True)
        return 0.0


# --------------------------------------------------------------------------- #
# 下载与清洗
# --------------------------------------------------------------------------- #
def download_round(proxy: str) -> bool:
    """跑一轮下载；返回是否已拿到完整压缩包。异常不外抛，交给外层重试。"""
    if archive_complete():
        return True
    try:
        record = fd._download_strawdi_archive(ARCHIVE, proxy=proxy, file_id=fd.STRAWDI_FILE_ID)
        print(f"[strawdi] 本轮写入 {record.get('downloaded_bytes', 0) / 1073741824:.2f} GB", flush=True)
    except Exception as exc:  # noqa: BLE001 - 任何网络异常都只当作一次失败
        print(f"[strawdi] 本轮失败：{type(exc).__name__}: {exc}", flush=True)
    return archive_complete()


def run_cleaning(proxy: str) -> int:
    """调用清洗流水线（压缩包已完整时会自动跳过下载）。"""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "fetch_and_prepare_dataset.py"),
        "--source", "strawdi",
        "--work-dir", str(PROJECT_ROOT / "data" / "raw" / "strawdi_yolo"),
        "--dst", str(TARGET_DATASET),
        "--max-images", "0",
        "--split-policy", "reuse",
        "--proxy", proxy,
    ]
    print("[strawdi] 开始清洗：", " ".join(cmd[1:]), flush=True)
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def verify_and_clean(proxy: str, skip_clean: bool) -> int:
    with zipfile.ZipFile(ARCHIVE) as bundle:
        bad = bundle.testzip()
        entries = len(bundle.namelist())
    if bad:
        print(f"[strawdi] ZIP 损坏，首个坏条目 {bad}；删除压缩包后可重下")
        return 3
    print(f"[strawdi] ZIP 校验通过：{entries} 个条目", flush=True)
    if skip_clean:
        return 0
    code = run_cleaning(proxy)
    print(f"[strawdi] 清洗返回码 {code} → {TARGET_DATASET}", flush=True)
    return code


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="StrawDI_Db1 断点续传守护")
    parser.add_argument("--proxy", default=DEFAULT_PROXY, help="代理地址")
    parser.add_argument("--once", action="store_true", help="只试一轮下载")
    parser.add_argument("--status", action="store_true", help="只打印进度")
    parser.add_argument("--no-lock", action="store_true", help="内部用：子进程跳过取锁")
    parser.add_argument("--max-rounds", type=int, default=200, help="最多重试轮数")
    parser.add_argument("--interval", type=int, default=90, help="两轮之间等待秒数")
    parser.add_argument("--round-timeout", type=int, default=420, help="单轮下载墙钟上限（秒）")
    parser.add_argument("--skip-probe", action="store_true", help="跳过限速探测直接下载")
    parser.add_argument("--skip-clean", action="store_true", help="下载完成后不自动清洗")
    args = parser.parse_args()

    if args.status:
        report_progress()
        print(f"[strawdi] 清洗产物 data.yaml 存在：{dataset_ready()}")
        return 0

    # ---- 单轮模式：给子进程用，取锁 + 探测 + 一轮下载 ----
    if args.once:
        lock = None if args.no_lock else acquire_lock(LOCK_PATH)
        if lock is None and not args.no_lock:
            report_progress("[已有一实例在下载] ")
            print("[strawdi] 另一个实例持有锁，本次退出（避免并发写坏 .part）")
            return 0
        try:
            if archive_complete():
                return verify_and_clean(args.proxy, args.skip_clean)
            if not args.skip_probe:
                kbps = probe_speed(args.proxy)
                print(f"[strawdi] 探针 {kbps:.0f} KB/s（阈值 {PROBE_MIN_KBPS:.0f}）", flush=True)
                if kbps < PROBE_MIN_KBPS:
                    print("[strawdi] 判定仍被限速，本轮跳过，稍后再试", flush=True)
                    report_progress()
                    return 0
            download_round(args.proxy)
            report_progress()
            # 不在子进程里清洗：解压 + 转换 3100 张图会超过单轮墙钟上限被误杀，
            # 清洗统一交给守护模式（或下一次 --once 的快路径）执行
            return 0
        finally:
            release_lock(lock)

    # ---- 守护模式：自己拿锁，每轮开子进程并带超时 ----
    lock = acquire_lock(LOCK_PATH)
    if lock is None:
        report_progress("[已有一实例在下载] ")
        print("[strawdi] 另一个实例持有锁，本次退出")
        return 0
    try:
        if dataset_ready() and archive_complete():
            print(f"[strawdi] 已存在清洗产物 {TARGET_DATASET}，无需重复处理")
            return 0

        child = [sys.executable, "-u", str(Path(__file__)), "--once", "--no-lock", "--proxy", args.proxy]
        if args.skip_clean:
            child.append("--skip-clean")
        if args.skip_probe:
            child.append("--skip-probe")

        for round_idx in range(1, args.max_rounds + 1):
            print(f"\n===== 第 {round_idx}/{args.max_rounds} 轮 =====", flush=True)
            began = time.time()
            try:
                subprocess.run(child, timeout=args.round_timeout, check=False)
            except subprocess.TimeoutExpired:
                print(f"[strawdi] 本轮超过 {args.round_timeout}s 被强制结束，断点已保留", flush=True)
            if dataset_ready():
                print(f"[strawdi] 全部完成 → {TARGET_DATASET}")
                return 0
            if archive_complete():
                if args.skip_clean:
                    return 0
                print("[strawdi] 压缩包已完整，开始校验与清洗（不受单轮超时限制）", flush=True)
                return verify_and_clean(args.proxy, skip_clean=False)
            spent = time.time() - began
            wait = max(10, args.interval - int(spent)) if spent < args.interval else 10
            print(f"[strawdi] {wait}s 后进入下一轮", flush=True)
            time.sleep(wait)
        print(f"[strawdi] 已重试 {args.max_rounds} 轮仍未完成，请稍后重跑本脚本")
        return 2
    finally:
        release_lock(lock)


if __name__ == "__main__":
    raise SystemExit(main())
