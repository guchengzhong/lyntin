from enum import Enum
from typing import NamedTuple
from core.config_loader import ConfigLoader


class IntentMode(str, Enum):
    """意图模式枚举"""
    DICTATION = "DICTATION"  # 听写模式
    MAGIC = "MAGIC"          # 魔法模式


class IntentResult(NamedTuple):
    """意图识别结果"""
    mode: IntentMode
    command: str  # 提取出的指令内容


class IntentRouter:
    """意图路由器 - 判断用户输入的意图"""

    def __init__(self, config_loader: ConfigLoader):
        """
        初始化意图路由器

        Args:
            config_loader: 配置加载器实例
        """
        self.config_loader = config_loader
        self._wake_word = self.config_loader.settings.magic_mode.wake_word

    @property
    def wake_word(self) -> str:
        """获取魔法模式唤醒词"""
        return self._wake_word

    def route(self, text: str) -> IntentResult:
        """
        路由用户输入，判断是听写模式还是魔法模式

        规则：
        - 如果文本以唤醒词开头，则进入 MAGIC 模式，并提取唤醒词后的内容作为指令
        - 否则，进入 DICTATION 模式，原文本作为听写内容

        Args:
            text: 用户输入的文本

        Returns:
            IntentResult: 包含模式和指令内容的结果
        """
        text = text.strip()

        # 检查是否以唤醒词开头
        if text.startswith(self._wake_word):
            # 魔法模式：提取唤醒词后的内容
            command = text[len(self._wake_word):].strip()
            return IntentResult(mode=IntentMode.MAGIC, command=command)

        # 听写模式：返回原文本
        return IntentResult(mode=IntentMode.DICTATION, command=text)

    def reload_config(self) -> None:
        """重新加载配置（例如用户修改了唤醒词）"""
        self.config_loader.reload()
        self._wake_word = self.config_loader.settings.magic_mode.wake_word
