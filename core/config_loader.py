import yaml
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

class AppConfig(BaseModel):
    """应用基础配置"""
    version: str
    language: str = "zh-CN"

class MagicModeConfig(BaseModel):
    """魔法模式配置"""
    wake_word: str = "灵听"
    confidence_threshold: float = Field(default=0.8, ge=0.0, le=1.0)


class ModelsConfig(BaseModel):
    """模型配置"""
    stt_engine: str = "faster-whisper"
    llm_provider: Literal["openai", "deepseek", "local"] = "openai"


class STTConfig(BaseModel):
    """STT 语音识别配置"""
    model_size: Literal["tiny", "base", "small", "medium", "large-v3"] = "base"
    device: Literal["cpu", "cuda"] = "cpu"
    compute_type: Literal["int8", "float16", "float32"] = "int8"
    language: str = "zh"
    chunk_duration: float = Field(default=2.0, gt=0.0)


class AudioConfig(BaseModel):
    """音频捕获配置"""
    sample_rate: int = Field(default=16000, gt=0)
    channels: int = Field(default=1, ge=1, le=2)
    blocksize: int = Field(default=1024, gt=0)
    vad_threshold: float = Field(default=0.01, ge=0.0, le=1.0)
    silence_duration: float = Field(default=0.5, gt=0.0)


class DictationConfig(BaseModel):
    """听写模式配置"""
    instruction_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2"


class Settings(BaseModel):
    """主配置类"""
    app: AppConfig
    magic_mode: MagicModeConfig
    models: ModelsConfig
    audio: AudioConfig
    stt: STTConfig
    dictation: DictationConfig

class ConfigLoader:
    """配置加载器"""

    def __init__(self, config_path: str | Path = "config/settings.yaml"):
        """
        初始化配置加载器

        Args:
            config_path: 配置文件路径，默认为 config/settings.yaml
        """
        self.config_path = Path(config_path)
        self._settings: Settings | None = None

    def load(self) -> Settings:
        """
        加载配置文件

        Returns:
            Settings: 解析后的配置对象

        Raises:
            FileNotFoundError: 配置文件不存在
            ValueError: 配置格式错误
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")

        with open(self.config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)

        self._settings = Settings(**config_data)
        return self._settings

    @property
    def settings(self) -> Settings:
        """
        获取配置对象（懒加载）

        Returns:
            Settings: 配置对象
        """
        if self._settings is None:
            self.load()
        return self._settings

    def reload(self) -> Settings:
        """
        重新加载配置

        Returns:
            Settings: 新的配置对象
        """
        self._settings = None
        return self.load()
