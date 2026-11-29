"""Камера глубины Orbbec Astra Pro (сенсор USB 2bc5:0403) через OpenNI2.

RGB-канал Astra Pro виден как обычная V4L2-камера (/dev/video2, тип ``opencv``),
а сенсор глубины — только через OpenNI2 с драйвером Orbbec (V4L2 его не отдаёт).
Модуль регистрирует в lerobot тип камеры ``astra_depth``::

    CAMERAS='{..., astra: {type: astra_depth, width: 640, height: 480, fps: 30}}'

Робот so_follower увидит фичу ``observation.images.astra_depth`` (H, W, 1,
uint16, миллиметры) — по аналогии с RealSense ``use_depth=true``.

Захват идёт в отдельном процессе (:mod:`soarmhardathon.astra_depth_worker`),
кадры передаются через shared memory. Это изоляция от нестабильности драйвера
Orbbec: после неудачного открытия устройства libOpenNI2 падает с double free,
и в одном процессе с основным пайплайном ретраи невозможны.

Требуется (один раз, см. scripts/00b_astra_setup.sh):

- udev-правило для 2bc5:* (scripts/56-orbbec.rules);
- usbfs_memory_mb >= 128, иначе открытие падает с "USB transfer timeout";
- SDK OpenNI2 от Orbbec в third_party/openni2 (libOpenNI2.so + OpenNI2/Drivers).
"""

import logging
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lerobot.cameras.camera import Camera
from lerobot.cameras.configs import CameraConfig
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from soarmhardathon.astra_depth_worker import HEADER_SIZE

logger = logging.getLogger(__name__)

_DEFAULT_REDIST = Path(__file__).resolve().parents[2] / "third_party" / "openni2"
_OPEN_RETRIES = 3
_FIRST_FRAME_TIMEOUT_S = 20.0


@CameraConfig.register_subclass("astra_depth")
@dataclass(kw_only=True)
class AstraDepthCameraConfig(CameraConfig):
    """Конфиг сенсора глубины Astra Pro.

    redist_path: каталог с libOpenNI2.so и OpenNI2/Drivers (драйвер Orbbec).
    По умолчанию — third_party/openni2 или env ASTRA_OPENNI2_REDIST.
    """

    fps: int = 30
    width: int = 640
    height: int = 480
    redist_path: str | None = None


class AstraDepthCamera(Camera):
    """Карта глубины Astra Pro: воркер-процесс + shared memory."""

    def __init__(self, config: AstraDepthCameraConfig):
        super().__init__(config)
        self.config = config
        # Протокол lerobot DepthCamera: RGB нет, только глубина.
        self.use_rgb = False
        self.use_depth = True

        self._shm: shared_memory.SharedMemory | None = None
        self._proc: subprocess.Popen | None = None
        self._last_seq: int = 0

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.config.type})"

    @property
    def is_connected(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        import subprocess as sp

        rc = sp.run(["lsusb"], capture_output=True, text=True)
        if "2bc5:0403" in rc.stdout:
            return [{"usb": "2bc5:0403", "name": "Orbbec Astra Pro (depth)"}]
        return []

    def _spawn_worker(self) -> None:
        assert self._shm is not None
        redist = Path(self.config.redist_path or os.environ.get("ASTRA_OPENNI2_REDIST", _DEFAULT_REDIST))
        if not (redist / "libOpenNI2.so").exists():
            raise FileNotFoundError(
                f"Не найден {redist}/libOpenNI2.so — скачайте OpenNI SDK Orbbec (linux_x64) "
                "в third_party/ или укажите redist_path / env ASTRA_OPENNI2_REDIST."
            )
        self._proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "soarmhardathon.astra_depth_worker",
                self._shm.name,
                str(self.config.width),
                str(self.config.height),
                str(self.config.fps),
                str(redist),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def _read_seq(self) -> int:
        assert self._shm is not None
        return int(np.frombuffer(self._shm.buf[:8], dtype=np.uint64)[0])

    def _read_frame_locked(self) -> NDArray[Any] | None:
        """Прочитать кадр из shm по seqlock; None — кадр менялся во время чтения."""
        assert self._shm is not None
        seq_arr = np.frombuffer(self._shm.buf[:8], dtype=np.uint64)
        seq1 = int(seq_arr[0])
        if seq1 == 0 or seq1 % 2 == 1:
            return None
        n = self.config.height * self.config.width
        frame = np.frombuffer(self._shm.buf[HEADER_SIZE : HEADER_SIZE + n * 2], dtype=np.uint16)
        copy = frame.reshape(self.config.height, self.config.width, 1).copy()
        if int(seq_arr[0]) != seq1:
            return None
        return copy

    def _frame_age_ms(self) -> float:
        assert self._shm is not None
        ts = float(np.frombuffer(self._shm.buf[8:16], dtype=np.float64)[0])
        return (time.monotonic() - ts) * 1e3 if ts > 0 else float("inf")

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        size = HEADER_SIZE + self.config.width * self.config.height * 2
        self._shm = shared_memory.SharedMemory(create=True, size=size)
        np.frombuffer(self._shm.buf[:8], dtype=np.uint64)[0] = 0

        last_err = "воркер не запустился"
        for attempt in range(_OPEN_RETRIES):
            self._spawn_worker()
            deadline = time.monotonic() + _FIRST_FRAME_TIMEOUT_S
            while time.monotonic() < deadline:
                if self._proc.poll() is not None:
                    stderr = (self._proc.stderr.read() if self._proc.stderr else b"").decode(errors="replace")
                    last_err = stderr.strip().splitlines()[-1] if stderr.strip() else f"exit {self._proc.returncode}"
                    break
                if self._read_seq() >= 2:
                    last_err = ""
                    break
                time.sleep(0.05)
            if not last_err:
                logger.info(
                    "%s connected (%dx%d @ %dfps, попытка %d)",
                    self, self.config.width, self.config.height, self.config.fps, attempt + 1,
                )
                return
            logger.warning("%s: попытка %d не удалась: %s", self, attempt + 1, last_err)
            self._kill_worker()
            time.sleep(1.0 + attempt)

        self._cleanup_shm()
        hint = ""
        if "timeout" in last_err.lower():
            hint = " Похоже на 'USB transfer timeout' — выполните scripts/00b_astra_setup.sh (usbfs_memory_mb)."
        raise ConnectionError(f"Не удалось открыть сенсор глубины Astra: {last_err}.{hint}")

    def _kill_worker(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3.0)
            self._proc = None

    def _cleanup_shm(self) -> None:
        if self._shm is not None:
            self._shm.close()
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
            self._shm = None

    def _ensure_alive(self) -> None:
        if not self.is_connected:
            raise ConnectionError(f"{self}: воркер глубины умер (драйвер Orbbec мог упасть) — переподключите камеру")

    @check_if_not_connected
    def read_latest_depth(self, max_age_ms: int = 500) -> NDArray[Any]:
        self._ensure_alive()
        for _ in range(10):
            frame = self._read_frame_locked()
            if frame is not None:
                age = self._frame_age_ms()
                if age > max_age_ms:
                    raise TimeoutError(f"{self}: последнему кадру глубины {age:.0f} мс > {max_age_ms} мс")
                self._last_seq = self._read_seq()
                return frame
            time.sleep(0.002)
        raise TimeoutError(f"{self}: не удалось прочитать согласованный кадр глубины")

    @check_if_not_connected
    def read(self) -> NDArray[Any]:
        """8-битная визуализация глубины (для отладки/UI), не сырая карта."""
        depth = self.read_latest_depth().squeeze(-1)
        vis = np.clip(depth.astype(np.float32) / 4000.0 * 255.0, 0, 255).astype(np.uint8)
        return np.repeat(vis[..., np.newaxis], 3, axis=2)

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        self._ensure_alive()
        deadline = time.monotonic() + timeout_ms / 1e3
        while time.monotonic() < deadline:
            seq = self._read_seq()
            if seq >= 2 and seq != self._last_seq and seq % 2 == 0:
                frame = self._read_frame_locked()
                if frame is not None:
                    self._last_seq = seq
                    return frame
            time.sleep(0.002)
        raise TimeoutError(f"{self}: нет нового кадра глубины за {timeout_ms} мс")

    @check_if_not_connected
    def disconnect(self) -> None:
        self._kill_worker()
        self._cleanup_shm()
