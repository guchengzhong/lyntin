"""STT (Speech-to-Text) 模块 - 封装 Faster-Whisper"""

import io
import queue
import tempfile
from pathlib import Path
from typing import Generator, Literal

import numpy as np
from faster_whisper import WhisperModel
from scipy.io import wavfile


DeviceType = Literal["cpu", "cuda"]
ComputeType = Literal["int8", "float16", "float32"]
ModelSize = Literal["tiny", "base", "small", "medium", "large-v3"]


class STTEngine:
    """语音识别引擎 - 基于 Faster-Whisper"""

    def __init__(
        self,
        model_size: ModelSize = "base",
        device: DeviceType = "cpu",
        compute_type: ComputeType = "int8",
        language: str = "zh",
        sample_rate: int = 16000,
    ):
        """
        初始化 STT 引擎

        Args:
            model_size: Whisper 模型大小
            device: 运行设备 (cpu 或 cuda)
            compute_type: 计算精度类型
            language: 识别语言代码
            sample_rate: 音频采样率
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.sample_rate = sample_rate

        # 初始化 Whisper 模型
        self.model = WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
        )

    def transcribe(self, audio_path: str) -> str:
        """
        转录音频文件为文本

        Args:
            audio_path: 音频文件路径

        Returns:
            str: 识别出的文本
        """
        segments, _ = self.model.transcribe(
            audio_path,
            language=self.language,
            vad_filter=True,  # 启用 VAD 过滤
        )

        # 拼接所有片段
        text = " ".join(segment.text for segment in segments)
        return text.strip()

    def transcribe_stream(
        self, audio_path: str
    ) -> Generator[str, None, None]:
        """
        流式转录音频文件

        Args:
            audio_path: 音频文件路径

        Yields:
            str: 每个片段识别出的文本
        """
        segments, _ = self.model.transcribe(
            audio_path,
            language=self.language,
            vad_filter=True,
        )

        for segment in segments:
            yield segment.text.strip()

    # def transcribe_realtime(
    #     self, audio_queue: queue.Queue[bytes], chunk_duration: float = 2.0
    # ) -> Generator[str, None, None]:
    #     """
    #     实时流式转录（从音频队列读取）

    #     Args:
    #         audio_queue: 音频数据队列（来自 AudioRecorder）
    #         chunk_duration: 音频块持续时长（秒），用于累积足够的音频数据

    #     Yields:
    #         str: 识别出的文本片段
    #     """
    #     audio_buffer = bytearray()
    #     chunk_size = int(self.sample_rate * chunk_duration * 2)  # int16 = 2 bytes

    #     while True:
    #         try:
    #             # 从队列获取音频数据（非阻塞）
    #             audio_chunk = audio_queue.get(timeout=0.5)
    #             audio_buffer.extend(audio_chunk)

    #             # 当累积足够的音频数据时，进行转录
    #             if len(audio_buffer) >= chunk_size:
    #                 # 转换字节为 numpy 数组
    #                 audio_np = np.frombuffer(audio_buffer, dtype=np.int16)

    #                 # 归一化到 float32 [-1.0, 1.0]
    #                 audio_float = audio_np.astype(np.float32) / 32768.0

    #                 # 使用临时文件存储音频（Whisper 需要文件输入）
    #                 with tempfile.NamedTemporaryFile(
    #                     suffix=".wav", delete=False
    #                 ) as tmp_file:
    #                     tmp_path = tmp_file.name
    #                     wavfile.write(tmp_path, self.sample_rate, audio_float)

    #                 try:
    #                     # 转录临时文件
    #                     segments, _ = self.model.transcribe(
    #                         tmp_path,
    #                         language=self.language,
    #                         vad_filter=True,
    #                     )

    #                     # 生成识别出的文本
    #                     for segment in segments:
    #                         text = segment.text.strip()
    #                         if text:  # 只返回非空文本
    #                             yield text

    #                 finally:
    #                     # 清理临时文件
    #                     Path(tmp_path).unlink(missing_ok=True)

    #                 # 清空缓冲区
    #                 audio_buffer.clear()

    #         except queue.Empty:
    #             # 队列为空，继续等待
    #             continue
    #         except Exception as e:
    #             print(f"[STT] 转录错误: {e}")
    #             break

    def transcribe_realtime(
            self, audio_queue: queue.Queue[bytes], chunk_duration: float = 2.0
        ) -> Generator[str, None, None]:
        """
        实时流式转录（从音频队列读取）

        Args:
            audio_queue: 音频数据队列（来自 AudioRecorder）
            chunk_duration: 音频块持续时长（秒）

        Yields:
            str: 识别出的文本片段
        """
        audio_buffer = bytearray()
        chunk_size = int(self.sample_rate * chunk_duration * 2)  # int16 = 2 bytes

        while True:
            try:
                # 从队列获取音频数据
                audio_chunk = audio_queue.get(timeout=0.5)
                audio_buffer.extend(audio_chunk)

                # 当累积足够的音频数据时，进行转录
                if len(audio_buffer) >= chunk_size:
                    # 【关键修复】：添加 .copy() 接触对原始内存的视图锁定
                    audio_np = np.frombuffer(audio_buffer, dtype=np.int16).copy()

                    # 归一化到 float32 [-1.0, 1.0]
                    audio_float = audio_np.astype(np.float32) / 32768.0

                    # 使用临时文件存储音频
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav", delete=False
                    ) as tmp_file:
                        tmp_path = tmp_file.name
                        wavfile.write(tmp_path, self.sample_rate, audio_float)

                    try:
                        # 转录临时文件
                        segments, _ = self.model.transcribe(
                            tmp_path,
                            language=self.language,
                            vad_filter=True,
                        )

                        for segment in segments:
                            text = segment.text.strip()
                            if text:
                                yield text

                    finally:
                        # 清理临时文件
                        Path(tmp_path).unlink(missing_ok=True)

                    # 现在可以安全地清空缓冲区了
                    audio_buffer.clear()

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[STT] 转录错误: {e}")
                break


def create_stt_engine(
    model_size: ModelSize = "base",
    device: DeviceType = "cpu",
    compute_type: ComputeType = "int8",
    language: str = "zh",
    sample_rate: int = 16000,
) -> STTEngine:
    """
    工厂函数：创建 STT 引擎实例

    Args:
        model_size: 模型大小
        device: 运行设备
        compute_type: 计算类型
        language: 识别语言
        sample_rate: 采样率

    Returns:
        STTEngine: 语音识别引擎实例
    """
    return STTEngine(
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        language=language,
        sample_rate=sample_rate,
    )
