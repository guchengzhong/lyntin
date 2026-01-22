"""音频捕获模块 - 基于 sounddevice 的实时录音器"""

import queue
import threading
from typing import Literal

import numpy as np
import sounddevice as sd


AudioFormat = Literal["int16", "float32"]


class AudioRecorder:
    """非阻塞音频流采样器 - 支持 VAD 能量检测"""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        blocksize: int = 1024,
        dtype: AudioFormat = "int16",
        vad_threshold: float = 0.01,
        silence_duration: float = 0.5,
    ):
        """
        初始化音频录制器

        Args:
            sample_rate: 采样率 (Hz)，默认 16000
            channels: 音频通道数，默认 1（单声道）
            blocksize: 每次读取的音频帧数，默认 1024
            dtype: 音频数据类型
            vad_threshold: VAD 能量阈值（0.0-1.0），超过则认为有声音
            silence_duration: 静音持续时长（秒），超过则停止推送
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.blocksize = blocksize
        self.dtype = dtype
        self.vad_threshold = vad_threshold
        self.silence_duration = silence_duration

        # 线程安全的音频队列
        self.audio_queue: queue.Queue[bytes] = queue.Queue()

        # 录音状态
        self.is_recording = False
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()

        # VAD 状态追踪
        self._silence_frames = 0
        self._max_silence_frames = int(
            (sample_rate / blocksize) * silence_duration
        )

    # def _audio_callback(
    #     self,
    #     indata: np.ndarray,
    #     frames: int,
    #     time_info,
    #     status: sd.CallbackFlags,
    # ) -> None:
    #     """
    #     音频流回调函数

    #     Args:
    #         indata: 输入音频数据
    #         frames: 帧数
    #         time_info: 时间信息
    #         status: 状态标志
    #     """
    #     if status:
    #         print(f"[AudioRecorder] 警告: {status}")

    #     # 计算音频能量（RMS）
    #     energy = np.sqrt(np.mean(indata**2))

    #     # VAD 判断
    #     if energy > self.vad_threshold:
    #         # 检测到声音，推送到队列
    #         audio_bytes = indata.tobytes()
    #         self.audio_queue.put(audio_bytes)
    #         self._silence_frames = 0
    #     else:
    #         # 静音，累计静音帧数
    #         self._silence_frames += 1

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info,
        status: sd.CallbackFlags,
    ) -> None:
        if status:
            print(f"[AudioRecorder] 警告: {status}")

        # 【修复逻辑】：先转为 float32 并归一化，再计算能量，避免 int16 平方溢出
        if self.dtype == "int16":
            float_data = indata.astype(np.float32) / 32768.0
        else:
            float_data = indata

        # 计算归一化后的 RMS 能量
        energy = np.sqrt(np.mean(float_data**2))

        # VAD 判断
        if energy > self.vad_threshold:
            # 检测到声音，推送到队列（注意：推送到队列的依然是原始 bytes）
            self.audio_queue.put(indata.tobytes())
            self._silence_frames = 0
        else:
            self._silence_frames += 1

    def start(self) -> None:
        """开始录音"""
        with self._lock:
            if self.is_recording:
                print("[AudioRecorder] 已经在录音中")
                return

            print(
                f"[AudioRecorder] 开始录音 "
                f"(采样率: {self.sample_rate}Hz, VAD阈值: {self.vad_threshold})"
            )

            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                blocksize=self.blocksize,
                dtype=self.dtype,
                callback=self._audio_callback,
            )

            self._stream.start()
            self.is_recording = True
            self._silence_frames = 0

    def stop(self) -> None:
        """停止录音"""
        with self._lock:
            if not self.is_recording:
                return

            print("[AudioRecorder] 停止录音")

            if self._stream:
                self._stream.stop()
                self._stream.close()
                self._stream = None

            self.is_recording = False

    def get_audio_data(self, timeout: float = 1.0) -> bytes | None:
        """
        从队列中获取音频数据（阻塞）

        Args:
            timeout: 超时时间（秒）

        Returns:
            bytes: 音频数据，如果超时返回 None
        """
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear_queue(self) -> None:
        """清空音频队列"""
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break

    @property
    def is_silent(self) -> bool:
        """判断当前是否处于静音状态"""
        return self._silence_frames >= self._max_silence_frames

    def __enter__(self):
        """上下文管理器入口"""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器退出"""
        self.stop()


def create_audio_recorder(
    sample_rate: int = 16000,
    channels: int = 1,
    vad_threshold: float = 0.01,
) -> AudioRecorder:
    """
    工厂函数：创建音频录制器

    Args:
        sample_rate: 采样率
        channels: 通道数
        vad_threshold: VAD 阈值

    Returns:
        AudioRecorder: 音频录制器实例
    """
    return AudioRecorder(
        sample_rate=sample_rate,
        channels=channels,
        vad_threshold=vad_threshold,
    )
