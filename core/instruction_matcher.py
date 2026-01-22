"""指令匹配模块 - 基于语义向量匹配语音指令"""

from enum import Enum
from typing import NamedTuple

import numpy as np
from sentence_transformers import SentenceTransformer, util


class InstructionAction(str, Enum):
    """预设指令动作枚举"""
    DELETE_LAST = "DELETE_LAST"  # 删除最后一句
    ENTER = "ENTER"               # 回车
    FOCUS_NAV = "FOCUS_NAV"       # 定位导航栏
    NONE = "NONE"                 # 无指令（普通文本）


class Instruction(NamedTuple):
    """指令定义"""
    action: InstructionAction
    patterns: list[str]  # 指令的语义模板


class MatchResult(NamedTuple):
    """匹配结果"""
    action: InstructionAction
    confidence: float  # 匹配置信度
    text: str          # 原始文本


# 预设指令集
PRESET_INSTRUCTIONS = [
    Instruction(
        action=InstructionAction.DELETE_LAST,
        patterns=[
            "删除最后一句",
            "删掉上一句",
            "撤销上一句",
            "取消最后一句",
            "删除上一行",
        ],
    ),
    Instruction(
        action=InstructionAction.ENTER,
        patterns=[
            "回车",
            "换行",
            "另起一行",
            "新建一行",
        ],
    ),
    Instruction(
        action=InstructionAction.FOCUS_NAV,
        patterns=[
            "定位导航栏",
            "跳转到导航栏",
            "导航栏",
            "切换到导航",
        ],
    ),
]


class InstructionMatcher:
    """语义指令匹配器 - 使用 sentence-transformers"""

    def __init__(
        self,
        threshold: float = 0.75,
        model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
        instructions: list[Instruction] | None = None,
    ):
        """
        初始化指令匹配器

        Args:
            threshold: 匹配置信度阈值
            model_name: sentence-transformers 模型名称
            instructions: 自定义指令集（None 则使用预设）
        """
        self.threshold = threshold
        self.instructions = instructions or PRESET_INSTRUCTIONS

        # 加载语义模型
        self.model = SentenceTransformer(model_name)

        # 预计算所有指令模板的 embedding
        self._precompute_embeddings()

    def _precompute_embeddings(self) -> None:
        """预计算所有指令模板的向量"""
        self.pattern_embeddings: list[tuple[InstructionAction, np.ndarray]] = []

        for instruction in self.instructions:
            embeddings = self.model.encode(
                instruction.patterns,
                convert_to_tensor=False,
            )
            for emb in embeddings:
                self.pattern_embeddings.append((instruction.action, emb))

    def match(self, text: str) -> MatchResult:
        """
        匹配输入文本到指令

        Args:
            text: 用户输入文本

        Returns:
            MatchResult: 匹配结果（包含动作、置信度、原文）
        """
        text = text.strip()

        # 计算输入文本的 embedding
        text_embedding = self.model.encode(text, convert_to_tensor=False)

        # 计算与所有模板的相似度
        max_similarity = -1.0
        matched_action = InstructionAction.NONE

        for action, pattern_emb in self.pattern_embeddings:
            similarity = util.cos_sim(text_embedding, pattern_emb).item()

            if similarity > max_similarity:
                max_similarity = similarity
                matched_action = action

        # 判断是否超过阈值
        if max_similarity >= self.threshold:
            return MatchResult(
                action=matched_action,
                confidence=max_similarity,
                text=text,
            )

        # 未匹配到指令，返回普通文本
        return MatchResult(
            action=InstructionAction.NONE,
            confidence=max_similarity,
            text=text,
        )

    def add_instruction(self, instruction: Instruction) -> None:
        """
        动态添加新指令

        Args:
            instruction: 新指令定义
        """
        self.instructions.append(instruction)
        # 重新计算 embeddings
        self._precompute_embeddings()

    def update_threshold(self, new_threshold: float) -> None:
        """
        更新匹配阈值

        Args:
            new_threshold: 新的阈值
        """
        if 0.0 <= new_threshold <= 1.0:
            self.threshold = new_threshold
        else:
            raise ValueError("阈值必须在 0.0 到 1.0 之间")
