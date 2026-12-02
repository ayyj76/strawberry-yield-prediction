"""多线程分段 HTTP 下载器（仅标准库，支持代理 / 断点续传 / 重试）。

为什么自己写
------------
本机未安装 ``aria2c`` / ``wget`` 等外部下载工具，而 ``urllib`` 单连接下载大文件
（预训练权重 5~130MB、公开数据集 100MB+）速度受单 TCP 连接限制。本模块用
**HTTP Range 分段 + 多线程并发**把带宽吃满，并统一处理：

* **代理**：显式传入 > 环境变量（``HTTPS_PROXY`` / ``HTTP_PROXY`` / ``ALL_PROXY``）
  > 本机常见代理端口探测（``127.0.0.1:7890`` → Clash / V2RayN 默认端口）；
* **断点续传**：下载中的文件写 ``<目标>.part``，同名 ``.part.json`` 记录分片完成
  状态；中途中断后再次调用会跳过已完成分片；
* **重试**：单分片失败按指数退避重试，最终仍失败则抛异常并保留 ``.part``；
* **进度**：控制台输出百分比 / 速度，可用 ``quiet=True`` 关闭。

本模块只做网络 IO，不解析任何数据集格式；所有 URL 由调用方显式给出，
不做自动「搜索」，避免隐式网络行为。
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

__all__ = [
    "DownloadResult",
    "detect_proxy",
    "build_opener",
    "http_get_json",
    "http_head_size",
    "probe_range_support",
    "plan_chunks",
    "parallel_download",
    "sha256_file",
    "join_url",
]

DEFAULT_PROXY_CANDIDATES = ("127.0.0.1:7890", "127.0.0.1:1080", "127.0.0.1:10809")
USER_AGENT = "strawberry-yield-pipeline/0.7 (+offline-research)"
_BLOCK = 256 * 1024


# --------------------------------------------------------------------------- #
# 代理
# --------------------------------------------------------------------------- #
def _port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    """快速探测本机端口是否可连接（仅 TCP 握手，不发任何请求）。"""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_proxy(
    explicit: Optional[str] = None,
    *,
    probe_local: bool = True,
) -> Optional[str]:
    """解析可用的 HTTP 代理地址，返回形如 ``http://127.0.0.1:7890`` 或 ``None``。

    优先级
    ------
    1. 显式参数 ``explicit``（含 ``--proxy`` 传入值）；
    2. 环境变量 ``HTTPS_PROXY`` / ``https_proxy`` / ``HTTP_PROXY`` / ``http_proxy``
       / ``ALL_PROXY`` / ``all_proxy``；
    3. ``probe_local=True`` 时探测本机常见代理端口（仅 TCP 连接测试，0.25s 超时）。
    """
    if explicit:
        text = explicit.strip()
        if text and text.lower() not in {"none", "off", "direct"}:
            return text if "://" in text else f"http://{text}"
        return None

    for key in (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        value = os.environ.get(key, "").strip()
        if value:
            return value if "://" in value else f"http://{value}"

    if probe_local:
        for candidate in DEFAULT_PROXY_CANDIDATES:
            host, _, port = candidate.partition(":")
            if _port_open(host, int(port)):
                return f"http://{candidate}"
    return None


def build_opener(proxy: Optional[str] = None) -> urllib.request.OpenerDirector:
    """构造带 User-Agent / 代理 / 自动重定向的 opener。"""
    handlers: List[Any] = [
        urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
    ]
    opener = urllib.request.build_opener(*handlers)
    opener.addheaders = [("User-Agent", USER_AGENT), ("Accept", "*/*")]
    return opener


# --------------------------------------------------------------------------- #
# 元信息
# --------------------------------------------------------------------------- #
@dataclass
class DownloadResult:
    """一次（多线程）下载的结果汇总。"""

    url: str
    path: Path
    total_bytes: int = 0
    downloaded_bytes: int = 0
    threads: int = 1
    elapsed_s: float = 0.0
    reused: bool = False           # 目标文件已存在且大小正确，直接复用
    resumed_bytes: int = 0         # 本次续传时跳过的字节数
    sha256: Optional[str] = None
    mirror_used: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def speed_mbps(self) -> float:
        """平均速度（MB/s，按 1MB = 1024*1024 字节）。"""
        if self.elapsed_s <= 0:
            return 0.0
        return self.downloaded_bytes / (1024.0 * 1024.0) / self.elapsed_s

    def to_dict(self) -> Dict[str, Any]:
        """可 JSON 序列化的摘要。"""
        return {
            "url": self.url,
            "path": str(self.path),
            "total_bytes": self.total_bytes,
            "downloaded_bytes": self.downloaded_bytes,
            "threads": self.threads,
            "elapsed_s": round(self.elapsed_s, 2),
            "speed_mbps": round(self.speed_mbps, 2),
            "reused": self.reused,
            "resumed_bytes": self.resumed_bytes,
            "sha256": self.sha256,
            "mirror_used": self.mirror_used,
        }


def http_head_size(
    url: str,
    *,
    proxy: Optional[str] = None,
    timeout: float = 20.0,
) -> Tuple[int, bool]:
    """返回 ``(content_length, accept_ranges)``；无法获取长度时返回 ``(-1, False)``。

    注意：不少服务器（如 Zenodo 的 nginx 配置）**HEAD 不返回 Accept-Ranges**，
    但实际支持 Range 请求，因此这里返回的 ``False`` 只是「HEAD 未声明」，
    调用方应再用 :func:`probe_range_support` 发一次 1 字节 Range 请求确认。
    """
    opener = build_opener(proxy)
    request = urllib.request.Request(url, method="HEAD")
    try:
        with opener.open(request, timeout=timeout) as response:
            length = int(response.headers.get("Content-Length") or -1)
            accept = (response.headers.get("Accept-Ranges") or "").lower()
            return length, accept == "bytes"
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return -1, False


def probe_range_support(
    url: str,
    *,
    proxy: Optional[str] = None,
    timeout: float = 20.0,
) -> Tuple[int, bool]:
    """用 ``Range: bytes=0-0`` 实测服务端是否支持分段，返回 ``(total, supported)``。"""
    opener = build_opener(proxy)
    request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    try:
        with opener.open(request, timeout=timeout) as response:
            status = int(getattr(response, "status", response.getcode() or 0))
            content_range = response.headers.get("Content-Range") or ""
            response.read(2)
            total = -1
            if "/" in content_range:
                tail = content_range.rsplit("/", 1)[-1].strip()
                if tail.isdigit():
                    total = int(tail)
            return total, status == 206 and total > 0
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, ValueError):
        return -1, False


def http_get_json(
    url: str,
    *,
    proxy: Optional[str] = None,
    timeout: float = 30.0,
    headers: Optional[Dict[str, str]] = None,
) -> Any:
    """GET 一个 JSON 接口并解析（用于数据集仓库元信息查询）。"""
    opener = build_opener(proxy)
    request = urllib.request.Request(url)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    with opener.open(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def sha256_file(path: Union[str, Path], chunk: int = 1024 * 1024) -> str:
    """计算文件 SHA256（流式读取，避免大文件占内存）。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# 分片规划（纯函数，可离线单元测试）
# --------------------------------------------------------------------------- #
def plan_chunks(total_bytes: int, threads: int) -> List[Tuple[int, int]]:
    """把 ``total_bytes`` 切成 ``threads`` 个 ``(start, end)`` 闭区间。

    * 每个分片至少 1MB，否则自动减少线程数（小文件多线程反而更慢）；
    * ``total_bytes <= 0`` 时返回单分片 ``(0, -1)``（表示长度未知）。
    """
    if total_bytes <= 0:
        return [(0, -1)]
    size = int(total_bytes)
    wanted = max(1, int(threads))
    min_chunk = 1 << 20
    usable = max(1, min(wanted, size // min_chunk))
    # 均分并让最后一片吃掉余数，保证覆盖完整
    step = size // usable
    chunks: List[Tuple[int, int]] = []
    for index in range(usable):
        start = index * step
        end = size - 1 if index == usable - 1 else (index + 1) * step - 1
        chunks.append((start, end))
    return chunks


# --------------------------------------------------------------------------- #
# 主下载逻辑
# --------------------------------------------------------------------------- #
def _single_stream(
    opener: urllib.request.OpenerDirector,
    url: str,
    path: Path,
    timeout: float,
    progress: bool,
    total: int,
) -> int:
    """单连接下载（服务器不支持 Range 时的兜底）。"""
    written = 0
    started = time.time()
    with opener.open(urllib.request.Request(url), timeout=timeout) as response, path.open("wb") as fh:
        while True:
            block = response.read(_BLOCK)
            if not block:
                break
            fh.write(block)
            written += len(block)
            if progress and total > 0:
                elapsed = max(time.time() - started, 1e-6)
                _print_progress(written, total, written / 1048576.0 / elapsed)
    return written


def _print_progress(done: int, total: int, speed: float, prefix: str = "  下载") -> None:
    """打印单行覆盖式进度（Windows 控制台同样可用）。"""
    percent = (done / total * 100.0) if total > 0 else 0.0
    text = (
        f"\r{prefix}: {percent:6.2f}%  "
        f"{done / 1048576.0:8.2f}/{total / 1048576.0:.2f} MB  "
        f"{speed:6.2f} MB/s"
    )
    print(text, end="", flush=True)


def parallel_download(
    url: str,
    dest: Union[str, Path],
    *,
    threads: int = 8,
    proxy: Optional[str] = None,
    timeout: float = 30.0,
    retries: int = 4,
    expected_bytes: Optional[int] = None,
    progress: bool = True,
    resume: bool = True,
    quiet: bool = False,
) -> DownloadResult:
    """多线程分段下载 ``url`` 到 ``dest``。

    参数
    ----
    threads: 并发分片数（默认 8；小文件会自动降为单连接）。
    proxy: 代理地址；``None`` 时由 :func:`detect_proxy` 自动探测。
    expected_bytes: 期望文件大小；若 ``dest`` 已存在且大小一致则直接复用。
    resume: 是否开启断点续传（``dest.part`` + ``.part.json``）。
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_proxy = proxy if proxy is not None else detect_proxy()
    started = time.time()

    # 1) 已完成文件复用
    if target.is_file() and target.stat().st_size > 0:
        size = target.stat().st_size
        if expected_bytes is None or size == int(expected_bytes):
            if not quiet:
                print(f"  [复用] 已存在且大小正确：{target}（{size / 1048576.0:.2f} MB）")
            result = DownloadResult(
                url=url,
                path=target,
                total_bytes=size,
                downloaded_bytes=0,
                threads=1,
                elapsed_s=time.time() - started,
                reused=True,
            )
            result.sha256 = sha256_file(target)
            return result

    opener = build_opener(resolved_proxy)
    total, accept_ranges = http_head_size(url, proxy=resolved_proxy, timeout=timeout)
    if not accept_ranges:
        # HEAD 未声明分段能力时实测一次（Zenodo 等网关常见）
        probe_total, probe_ok = probe_range_support(url, proxy=resolved_proxy, timeout=timeout)
        accept_ranges = probe_ok
        if total <= 0 and probe_total > 0:
            total = probe_total
    if total <= 0 and expected_bytes:
        total = int(expected_bytes)
    chunks = plan_chunks(total, threads) if accept_ranges and total > 0 else [(0, -1)]

    part = target.with_suffix(target.suffix + ".part")
    meta_path = target.with_suffix(target.suffix + ".part.json")
    # 大小变化 / 不支持续传时清空旧临时文件
    if part.exists() and (not resume or not accept_ranges or total <= 0):
        part.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)

    done_state: Dict[str, Any] = {
        "url": url,
        "total": total,
        # 分片边界必须一并留存：线程数变化会改变每片的起止位置，
        # 只比对 url/total 会把旧记录错当成同一次下载，拼出错误文件
        "plan": [[int(start), int(end)] for start, end in chunks],
        "chunks": [],
    }
    if resume and meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            same_url = loaded.get("url") == url
            same_total = int(loaded.get("total", -1)) == total
            same_plan = loaded.get("plan") == done_state["plan"]
            if same_url and same_total and same_plan:
                done_state = loaded
            elif same_total and not same_plan:
                # 同文件但分片方案变了：已写入的字节无法按新边界复用，只能重下
                part.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError):
            pass
    completed = {int(index) for index in done_state.get("chunks", [])}
    pre_completed = set(completed)  # 本轮开始前已完成的（用于统计真正下载量）

    if not quiet:
        mode = f"{len(chunks)} 线程分段" if len(chunks) > 1 else "单连接"
        proxy_note = f"，代理 {resolved_proxy}" if resolved_proxy else "，直连"
        print(f"  [下载] {url}\n         大小 {total / 1048576.0:.2f} MB，{mode}{proxy_note}")

    lock = threading.Lock()
    counter = {"bytes": 0}
    errors: List[BaseException] = []

    if len(chunks) == 1 and chunks[0] == (0, -1):
        # 不支持 Range / 长度未知：老老实实单连接
        part.touch()
        try:
            written = _single_stream(opener, url, part, timeout, progress and not quiet, total)
        except BaseException as exc:  # noqa: BLE001 - 原样透出
            part.unlink(missing_ok=True)
            raise RuntimeError(f"下载失败：{url}（{exc}）") from exc
        target.write_bytes(part.read_bytes())
        part.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        result = DownloadResult(
            url=url,
            path=target,
            total_bytes=total if total > 0 else written,
            downloaded_bytes=written,
            threads=1,
            elapsed_s=time.time() - started,
            sha256=sha256_file(target),
        )
        if not quiet:
            print()
        return result

    # 预分配 + 多线程分段
    with part.open("wb") as handle:
        handle.truncate(total)

    def worker(index: int, start: int, end: int) -> None:
        if index in completed:
            counter["bytes"] += end - start + 1
            return
        attempt = 0
        while True:
            try:
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-{end}"}
                )
                with opener.open(request, timeout=timeout) as response, part.open("r+b") as handle:
                    handle.seek(start)
                    remaining = end - start + 1
                    while remaining > 0:
                        block = response.read(min(_BLOCK, remaining))
                        if not block:
                            break
                        handle.write(block)
                        remaining -= len(block)
                        with lock:
                            counter["bytes"] += len(block)
                if remaining > 0:
                    raise IOError(f"分片 {index} 提前结束，缺少 {remaining} 字节")
                with lock:
                    completed.add(index)
                    done_state["chunks"] = sorted(completed)
                    meta_path.write_text(
                        json.dumps(done_state, ensure_ascii=False), encoding="utf-8"
                    )
                return
            except BaseException as exc:  # noqa: BLE001 - 重试后统一汇总
                attempt += 1
                if attempt > retries:
                    with lock:
                        errors.append(exc)
                    return
                time.sleep(min(8.0, 0.8 * (2 ** (attempt - 1))))

    threads_list = [
        threading.Thread(target=worker, args=(index, start, end), daemon=True)
        for index, (start, end) in enumerate(chunks)
    ]
    for thread in threads_list:
        thread.start()

    last_report = time.time()
    try:
        while any(thread.is_alive() for thread in threads_list):
            for thread in threads_list:
                thread.join(timeout=0.2)
            if progress and not quiet and total > 0:
                now = time.time()
                if now - last_report >= 0.5:
                    _print_progress(counter["bytes"], total, counter["bytes"] / 1048576.0 / max(now - started, 1e-6))
                    last_report = now
    finally:
        for thread in threads_list:
            thread.join(timeout=1.0)

    if progress and not quiet:
        print()
    if errors:
        raise RuntimeError(
            f"下载失败（{len(errors)} 个分片重试耗尽）：{url}\n  首个错误：{errors[0]}"
        )
    if total > 0 and part.stat().st_size != total:
        raise RuntimeError(
            f"下载文件大小异常：期望 {total} 字节，实际 {part.stat().st_size} 字节"
        )

    if target.exists():
        target.unlink()
    part.replace(target)
    meta_path.unlink(missing_ok=True)
    elapsed = time.time() - started
    resumed = sum(
        end - start + 1 for index, (start, end) in enumerate(chunks) if index in pre_completed
    )
    result = DownloadResult(
        url=url,
        path=target,
        total_bytes=total,
        downloaded_bytes=max(0, total - resumed),
        threads=len(chunks),
        elapsed_s=elapsed,
        resumed_bytes=resumed,
        sha256=sha256_file(target),
    )
    if not quiet:
        print(
            f"  [完成] {target.name}  {result.total_bytes / 1048576.0:.2f} MB  "
            f"{elapsed:.1f}s  {result.speed_mbps:.2f} MB/s  sha256={result.sha256[:16]}…"
        )
    return result


def sequential_download(
    url_factory: Callable[[], str],
    dest: Union[str, Path],
    *,
    expected_bytes: Optional[int] = None,
    proxy: Optional[str] = None,
    timeout: float = 90.0,
    retries: int = 20,
    block: int = 4 << 20,
    flush_every: int = 32 << 20,
    progress: bool = True,
    compute_sha256: bool = True,
) -> DownloadResult:
    """单连接顺序下载，按字节断点续传。

    适用场景：服务端支持 Range，但**并发连接会被限流或中途掐断**——Google Drive
    的大文件下载就是典型（多线程跑到一半只剩一两条连接、分片整片失败）。单流顺序
    写文件虽然峰值速度低一些，但不会把已下数据作废。

    参数
    ----
    url_factory: 返回下载地址的回调；每次重连前调用一次，便于重新换取临时 token。
    expected_bytes: 已知文件大小；为 ``None`` 时先用 Range 探测一次。
    retries: 连接中断后的最大重连次数。
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_proxy = proxy if proxy is not None else detect_proxy()
    started = time.time()

    part = target.with_suffix(target.suffix + ".part")
    state_path = target.with_suffix(target.suffix + ".state.json")

    if target.is_file() and target.stat().st_size > 0:
        size = target.stat().st_size
        if expected_bytes is None or size == int(expected_bytes):
            result = DownloadResult(
                url=url_factory(),
                path=target,
                total_bytes=size,
                downloaded_bytes=0,
                threads=1,
                elapsed_s=time.time() - started,
                reused=True,
            )
            if compute_sha256:
                result.sha256 = sha256_file(target)
            return result

    total = int(expected_bytes or 0)
    if total <= 0:
        total, supported = probe_range_support(url_factory(), proxy=resolved_proxy, timeout=timeout)
        if not supported or total <= 0:
            raise RuntimeError("无法确定文件大小，或服务端不支持 Range，无法顺序续传")

    offset = 0
    if part.is_file() and state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if int(state.get("total", -1)) == total:
                offset = max(0, min(int(state.get("offset", 0)), part.stat().st_size))
        except (OSError, ValueError, TypeError):
            offset = 0
    if not part.is_file() or part.stat().st_size < offset:
        offset = 0
    with part.open("ab") as handle:  # 确保文件存在且长度与 offset 一致
        handle.truncate(offset)

    if progress:
        resume_note = f"，从 {offset / 1048576:.1f} MB 续传" if offset else ""
        print(f"  [下载] 单连接 {total / 1048576:.2f} MB{resume_note}")

    opener = build_opener(resolved_proxy)
    start_offset = offset
    attempt = 0
    last_saved = offset

    def save_state(value: int) -> None:
        state_path.write_text(json.dumps({"offset": int(value), "total": int(total)}), encoding="utf-8")

    while offset < total:
        url = url_factory()
        request = urllib.request.Request(
            url, headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"}
        )
        try:
            with opener.open(request, timeout=timeout) as response, part.open("r+b") as handle:
                handle.seek(offset)
                while offset < total:
                    chunk = response.read(block)
                    if not chunk:
                        break
                    handle.write(chunk)
                    offset += len(chunk)
                    if offset - last_saved >= flush_every:
                        handle.flush()
                        save_state(offset)
                        last_saved = offset
                        if progress:
                            elapsed = max(time.time() - started, 1e-6)
                            done = offset - start_offset
                            _print_progress(offset, total, done / 1048576.0 / elapsed)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            attempt += 1
            if attempt > retries:
                save_state(offset)
                raise RuntimeError(
                    f"顺序下载重试 {retries} 次仍未完成，停在 {offset} 字节：{exc}"
                ) from exc
            if progress:
                print(f"\n  [重连 {attempt}] {type(exc).__name__}: {str(exc)[:70]}")
            time.sleep(min(15.0, 1.5 * attempt))
            continue

        save_state(offset)
        if offset >= total:
            break
        attempt += 1
        if attempt > retries:
            raise RuntimeError(f"连接提前结束且重试耗尽，停在 {offset} 字节")

    if progress:
        print()
    save_state(offset)
    part.replace(target)
    state_path.unlink(missing_ok=True)

    result = DownloadResult(
        url=url_factory(),
        path=target,
        total_bytes=total,
        downloaded_bytes=offset - start_offset,
        threads=1,
        elapsed_s=time.time() - started,
        resumed_bytes=start_offset,
    )
    if compute_sha256:
        result.sha256 = sha256_file(target)
    return result


def chunked_download(
    url_factory: Callable[[], str],
    dest: Union[str, Path],
    *,
    expected_bytes: int,
    proxy: Optional[str] = None,
    threads: int = 6,
    chunk_size: int = 24 << 20,
    timeout: float = 60.0,
    retries: int = 6,
    progress: bool = True,
    compute_sha256: bool = False,
    token_ttl: float = 1800.0,
) -> DownloadResult:
    """按**小块**发 Range 请求的并发下载器，适合频繁掐断连接的源。

    与 :func:`parallel_download` 的差别：后者把文件切成 ``threads`` 个大分片，
    一片动辄数百 MB，连接中途被掐就整片报废；本函数把文件切成固定大小的小块
    （默认 24 MB），每块一次独立请求，**断掉只损失一块**，且完成状态写进
    ``<目标>.chunks.json``，重跑时已完成的小块不会重下。

    Google Drive 的大文件是典型受害者：配额紧张时连接会在传了几十 MB 后被
    服务端主动关闭，但不报错、只表现为「分片提前结束」。

    参数
    ----
    url_factory: 返回下载地址的回调；token 超过 ``token_ttl`` 秒或单块失败时刷新。
    expected_bytes: 文件总字节数（必须已知，否则无法规划小块）。
    threads: 并发请求数。
    chunk_size: 单块字节数；越小越抗掐断，但请求数变多。
    """
    target = Path(dest)
    target.parent.mkdir(parents=True, exist_ok=True)
    resolved_proxy = proxy if proxy is not None else detect_proxy()
    started = time.time()
    total = int(expected_bytes)
    if total <= 0:
        raise ValueError("chunked_download 需要已知的 expected_bytes")

    if target.is_file() and target.stat().st_size == total:
        result = DownloadResult(
            url="",
            path=target,
            total_bytes=total,
            downloaded_bytes=0,
            threads=1,
            elapsed_s=time.time() - started,
            reused=True,
        )
        if compute_sha256:
            result.sha256 = sha256_file(target)
        return result

    part = target.with_suffix(target.suffix + ".part")
    meta_path = target.with_suffix(target.suffix + ".chunks.json")
    n_chunks = (total + chunk_size - 1) // chunk_size

    done_set: set = set()
    if meta_path.is_file():
        try:
            state = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(state.get("total", -1)) == total and int(state.get("chunk_size", -1)) == chunk_size:
                done_set = {int(i) for i in state.get("done", []) if 0 <= int(i) < n_chunks}
        except (OSError, ValueError, TypeError):
            done_set = set()
    # 任何按大分片留下的旧断点都不再适用，直接重置
    if not part.is_file():
        done_set = set()

    with part.open("ab") as handle:
        handle.truncate(total)  # 预分配到最终大小，各线程按偏移写入

    # 必须用可重入锁：worker 在持锁状态下调用 save_meta()，后者还要再拿一次锁，
    # 普通 Lock 会在第一个块完成时永久死锁（实测症状：进程挂住、一块都写不进）
    lock = threading.RLock()
    failures: List[str] = []
    pending = [i for i in range(n_chunks) if i not in done_set]
    completed = len(done_set)
    resumed_chunks = completed
    completed_bytes = chunk_size * completed

    url_state = {"url": None, "ts": 0.0}
    refresh_lock = threading.Lock()

    def current_url() -> str:
        """取当前下载地址；token 过期才刷新，且刷新过程不在主锁内。

        踩过的坑：早期版本把 ``url_factory()`` 放在全局锁里调用，而它是**联网**操作
        （Google Drive 要拉一次确认页换 uuid）。那次 TLS 握手一旦卡住，其余 5 个
        下载线程全部堵在锁上，整个下载静止、日志也不再前进。现在改成
        主锁只做读写状态，网络调用交给独立的 ``refresh_lock`` 串行，避免雷群。
        """
        with lock:
            cached = url_state["url"]
            if cached is not None and time.time() - float(url_state["ts"]) <= token_ttl:
                return str(cached)
        with refresh_lock:
            with lock:
                cached = url_state["url"]
                if cached is not None and time.time() - float(url_state["ts"]) <= token_ttl:
                    return str(cached)
            try:
                fresh = url_factory()
            except Exception:  # noqa: BLE001 - 刷新失败就沿用旧地址
                if url_state["url"]:
                    return str(url_state["url"])
                raise
            with lock:
                url_state["url"] = fresh
                url_state["ts"] = time.time()
            return fresh

    def save_meta() -> None:
        with lock:
            meta_path.write_text(
                json.dumps({"total": total, "chunk_size": chunk_size, "done": sorted(done_set)}),
                encoding="utf-8",
            )

    def fetch_chunk(index: int) -> int:
        start = index * chunk_size
        end = min(start + chunk_size, total) - 1
        want = end - start + 1
        last_exc: Optional[Exception] = None
        for attempt in range(retries):
            try:
                request = urllib.request.Request(
                    current_url(),
                    headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                )
                opener = build_opener(resolved_proxy)
                with opener.open(request, timeout=timeout) as response:
                    if response.status != 206:
                        raise RuntimeError(f"服务端未按 Range 返回（HTTP {response.status}）")
                    buffer = bytearray()
                    while len(buffer) < want:
                        piece = response.read(min(1 << 20, want - len(buffer)))
                        if not piece:
                            break
                        buffer += piece
                if len(buffer) != want:
                    raise RuntimeError(f"块提前结束，缺 {want - len(buffer)} 字节")
                with part.open("r+b") as handle:
                    handle.seek(start)
                    handle.write(buffer)
                return want
            except Exception as exc:  # noqa: BLE001 - 统一按块重试
                last_exc = exc
                time.sleep(min(12.0, 1.0 * (2 ** attempt)))
        raise RuntimeError(f"块 {index} 重试 {retries} 次仍失败：{last_exc}")

    def worker() -> None:
        nonlocal completed, completed_bytes
        while True:
            with lock:
                if not pending:
                    return
                index = pending.pop(0)
            try:
                got = fetch_chunk(index)
            except Exception as exc:  # noqa: BLE001
                with lock:
                    failures.append(str(exc))
                continue
            with lock:
                done_set.add(index)
                completed += 1
                completed_bytes += got
                try:
                    save_meta()
                except OSError as exc:  # 记录失败不影响已写入的数据
                    failures.append(f"写进度失败：{exc}")
                if progress:
                    _print_progress(completed_bytes, total, completed_bytes / 1048576.0 / max(time.time() - started, 1e-6))

    if progress:
        resume_note = f"，续传 {completed}/{n_chunks} 块" if completed else ""
        print(f"  [分块下载] {total / 1048576:.2f} MB，{chunk_size / 1048576:.0f} MB × {n_chunks} 块"
              f"，{threads} 并发{resume_note}")

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, min(threads, len(pending) or 1)))]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join()

    if progress:
        print()
    if failures:
        raise RuntimeError(
            f"分块下载未完成：{len(failures)} 块失败（已完成 {len(done_set)}/{n_chunks}），"
            f"首个错误：{failures[0]}"
        )
    if len(done_set) != n_chunks:
        raise RuntimeError(f"分块下载未完成：{len(done_set)}/{n_chunks}")

    part.replace(target)
    meta_path.unlink(missing_ok=True)
    resumed_bytes = chunk_size * resumed_chunks
    result = DownloadResult(
        url="",
        path=target,
        total_bytes=total,
        downloaded_bytes=max(0, completed_bytes - resumed_bytes),
        threads=threads,
        elapsed_s=time.time() - started,
        resumed_bytes=min(resumed_bytes, total),
    )
    if compute_sha256:
        result.sha256 = sha256_file(target)
    return result


def join_url(base: str, name: str) -> str:
    """安全拼接 URL 路径（保留 base 的协议与主机）。"""
    if not name:
        return base
    return urllib.parse.urljoin(base.rstrip("/") + "/", name.lstrip("/"))
