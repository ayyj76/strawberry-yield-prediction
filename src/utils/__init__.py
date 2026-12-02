"""通用工程工具（网络下载 / 校验等）。

与算法无关的基础设施，供 ``scripts/`` 下的数据与权重拉取脚本复用。
"""

from src.utils.downloader import (
    DownloadResult,
    detect_proxy,
    http_get_json,
    http_head_size,
    join_url,
    parallel_download,
    plan_chunks,
    probe_range_support,
    sha256_file,
)

__all__ = [
    "DownloadResult",
    "detect_proxy",
    "http_get_json",
    "http_head_size",
    "join_url",
    "parallel_download",
    "plan_chunks",
    "probe_range_support",
    "sha256_file",
]
