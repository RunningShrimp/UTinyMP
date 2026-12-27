"""显存采样：训练期间问 nvidia-smi，记峰值并落盘（PRD US-RUN-002 / US-SWEEP-002）。

引擎日志里没有显存这一项，只能从驱动问。口径是**整卡已用显存**（多卡取最大）：
同一时刻一块卡上只允许一个训练任务（R6），所以整卡用量近似就是这次训练的占用。
要进程级精确值得拿到子进程 pid 再按 pid 查，容器里还可能看不到宿主 pid——
先给整卡口径，别为了精确把热路径改成 Popen。

没有 NVIDIA 卡时全程不采样、也不落文件：查不到就标缺，别让「查不到」看起来像「没占显存」。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

BINARY = "nvidia-smi"
FILE_NAME = "vram.json"
# 采样序列单独一个文件：峰值文件每次重写，序列只追加不重写。
SAMPLES_FILE = "vram_samples.jsonl"
# 采样间隔：1 秒一次足够抓住峰值，nvidia-smi 本身是轻量查询。
SAMPLE_INTERVAL_S = 1.0
SAMPLE_TIMEOUT_S = 5.0


def used_mib() -> int | None:
    """整卡已用显存（MiB，多卡取最大）；没有 NVIDIA 卡或查不到就返回 None。"""
    binary = shutil.which(BINARY)
    if binary is None:
        return None
    try:
        completed = subprocess.run(
            [binary, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=SAMPLE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    values = [int(line) for line in completed.stdout.splitlines() if line.strip().isdigit()]
    return max(values) if values else None


def read_peak(path: Path) -> int | None:
    """读已落盘的峰值（MiB）；没有记录或文件坏了就返回 None，不猜。"""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    value = payload.get("peak_mib") if isinstance(payload, dict) else None
    return int(value) if isinstance(value, int) and not isinstance(value, bool) else None


def read_series(run_dir: Path) -> list[dict[str, Any]]:
    """采样序列（秒 + MiB）：显存折线用；没有记录就返回空列表。"""
    path = run_dir / SAMPLES_FILE
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


class sampler:
    """训练期间的显存采样器：定期采样，把峰值写进 <run_dir>/vram.json。

    用法是上下文管理器，退出时收尾（把最后的峰值也写下去）。
    采样线程是 daemon 线程：主进程退出时它跟着走，不会吊住进程。
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = time.monotonic()

    def __enter__(self) -> sampler:
        if shutil.which(BINARY) is None:
            return self
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=SAMPLE_TIMEOUT_S)
        self._write()

    def _loop(self) -> None:
        # 第一次采样在间隔之后：起跑瞬间的占用是基线，报上去会低估峰值。
        # 运行比间隔还短就干脆没有采样值，读者看到「缺」而不是假的峰值。
        while not self._stop.wait(SAMPLE_INTERVAL_S):
            self._sample()

    def _sample(self) -> None:
        value = used_mib()
        if value is None:
            return
        if self.peak_mib is None or value > self.peak_mib:
            self.peak_mib = value
            self._write()
        self._append_sample(value)

    def _append_sample(self, value: int) -> None:
        """采样点追加一行：折线要的是过程，不只是峰值。"""
        elapsed = round(time.monotonic() - self._started, 1)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / SAMPLES_FILE).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"t": elapsed, "mib": value}) + "\n")

    def _write(self) -> None:
        if self.peak_mib is None:
            return
        payload = {
            "peak_mib": self.peak_mib,
            "source": BINARY,
            "scope": "整卡已用显存（多卡取最大）",
            "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / FILE_NAME).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
