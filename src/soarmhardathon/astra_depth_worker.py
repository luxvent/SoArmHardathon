"""Рабочий процесс захвата глубины Astra Pro (OpenNI2).

Запускается из :class:`soarmhardathon.astra_camera.AstraDepthCamera` отдельным
процессом, потому что связка libOpenNI2 + драйвер Orbbec нестабильна: после
неудачного открытия устройства она падает с double free, и ретраи в том же
процессе невозможны. Здесь падение убивает только этот процесс — родитель
перезапускает его.

Кадры пишутся в shared memory (seqlock):
  offset 0:  uint64 seq (нечётный = идёт запись, чётный = кадр готов)
  offset 8:  float64 time.monotonic() момента захвата (CLOCK_MONOTONIC общий для процессов)
  offset 64: uint16 [height, width] кадр в миллиметрах

Использование:
    python -m soarmhardathon.astra_depth_worker SHM_NAME WIDTH HEIGHT FPS REDIST_PATH
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

HEADER_SIZE = 64


def _write_frame(shm_buf: NDArray[np.uint8], seq: int, frame: NDArray[np.uint16]) -> int:
    seq_arr = np.frombuffer(shm_buf[:8], dtype=np.uint64)
    ts_arr = np.frombuffer(shm_buf[8:16], dtype=np.float64)
    seq += 1  # нечётный: запись началась
    seq_arr[0] = seq
    shm_buf[HEADER_SIZE : HEADER_SIZE + frame.nbytes] = frame.view(np.uint8)
    ts_arr[0] = time.monotonic()
    seq += 1  # чётный: кадр готов
    seq_arr[0] = seq
    return seq


def main() -> None:
    shm_name, width, height, fps, redist = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        int(sys.argv[4]),
        sys.argv[5],
    )

    from multiprocessing import resource_tracker, shared_memory

    shm = shared_memory.SharedMemory(name=shm_name)
    # Сегмент принадлежит родителю: не даём resource_tracker воркера удалить его
    # при выходе этого процесса.
    resource_tracker.unregister(shm._name, "shared_memory")
    buf = np.frombuffer(shm.buf, dtype=np.uint8)

    redist_path = Path(redist)
    os.environ.setdefault("OPENNI2_DRIVERS_PATH", str(redist_path / "OpenNI2" / "Drivers"))
    from openni import openni2

    openni2.initialize(dll_directories=[str(redist_path)])

    device = stream = None
    try:
        device = openni2.Device.open_any()
        stream = device.create_depth_stream()
        stream.configure_mode(width, height, fps, openni2.PIXEL_FORMAT_DEPTH_1_MM)
        stream.start()
    except Exception as e:
        # Печатаем короткую причину ПОСЛЕДНЕЙ строкой (её читает родитель) и
        # выходим через os._exit: штатный cleanup ctypes/OpenNI2 после ошибки
        # сам падает (double free, BufferError) и затирает сообщение.
        args = getattr(e, "args", ())
        msg = args[1] if len(args) > 1 else str(e) or type(e).__name__
        print(f"astra_depth_worker: не удалось открыть сенсор: {msg}", file=sys.stderr, flush=True)
        os._exit(1)

    print("astra_depth_worker: стрим запущен", flush=True)

    seq = 0
    try:
        while True:
            frame = stream.read_frame()
            depth = np.frombuffer(frame.get_buffer_as_uint16(), dtype=np.uint16).reshape(
                frame.height, frame.width
            )
            seq = _write_frame(buf, seq, depth)
            frame.close()
    finally:
        # Драйвер Orbbec может упасть при cleanup — родителю всё равно,
        # главное не повиснуть.
        try:
            stream.stop()
            stream.close()
            device.close()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    main()
