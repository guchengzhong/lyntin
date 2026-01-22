"""灵听 (Lyntin) - 实时音频流测试"""

import threading
import time

from core.config_loader import ConfigLoader
from core.engine.audio_recorder import AudioRecorder
from core.engine.stt import STTEngine
from core.instruction_matcher import InstructionAction, InstructionMatcher
from core.router import IntentMode, IntentRouter


def test_realtime_audio():
    """测试实时音频流：录音 -> 转录 -> 意图路由 -> 指令匹配"""
    print("=== 灵听 (Lyntin) 实时音频流测试 ===")
    print("流程: 麦克风录音 -> 语音转录 -> 意图路由 -> 指令匹配")
    print("按 Ctrl+C 停止\n")

    # 初始化配置
    config_loader = ConfigLoader()
    settings = config_loader.settings

    print("初始化组件...")

    # 初始化音频录制器
    audio_recorder = AudioRecorder(
        sample_rate=settings.audio.sample_rate,
        channels=settings.audio.channels,
        blocksize=settings.audio.blocksize,
        vad_threshold=settings.audio.vad_threshold,
        silence_duration=settings.audio.silence_duration,
    )

    # 初始化 STT 引擎
    stt_engine = STTEngine(
        model_size=settings.stt.model_size,
        device=settings.stt.device,
        compute_type=settings.stt.compute_type,
        language=settings.stt.language,
        sample_rate=settings.audio.sample_rate,
    )

    # 初始化路由器和指令匹配器
    router = IntentRouter(config_loader)
    matcher = InstructionMatcher(
        threshold=settings.dictation.instruction_threshold,
        model_name=settings.dictation.embedding_model,
    )

    print("\n配置信息:")
    print(f"  采样率: {settings.audio.sample_rate}Hz")
    print(f"  VAD阈值: {settings.audio.vad_threshold}")
    print(f"  STT模型: {settings.stt.model_size}")
    print(f"  魔法唤醒词: {router.wake_word}")
    print(f"  指令匹配阈值: {settings.dictation.instruction_threshold}\n")

    # 开始录音
    print("开始录音...\n")
    audio_recorder.start()

    # 启动转录线程
    stop_flag = threading.Event()

    def transcription_worker():
        """转录工作线程"""
        try:
            for text in stt_engine.transcribe_realtime(
                audio_recorder.audio_queue,
                chunk_duration=settings.stt.chunk_duration,
            ):
                if stop_flag.is_set():
                    break

                # 打印转录结果
                print(f"[转录] {text}")

                # 处理文本
                process_text(text, router, matcher)
                print()

        except Exception as e:
            print(f"[错误] 转录失败: {e}")
            import traceback
            traceback.print_exc()

    transcription_thread = threading.Thread(
        target=transcription_worker, daemon=True
    )
    transcription_thread.start()

    # 主循环
    try:
        while True:
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n\n停止录音...")
        stop_flag.set()
        audio_recorder.stop()
        print("再见！")


def process_text(text: str, router: IntentRouter, matcher: InstructionMatcher):
    """
    处理转录文本

    Args:
        text: 转录的文本
        router: 意图路由器
        matcher: 指令匹配器
    """
    # 第一步：路由判断（DICTATION 或 MAGIC）
    route_result = router.route(text)

    if route_result.mode == IntentMode.MAGIC:
        # 魔法模式：调用 Agent 执行
        print(f"  → [MAGIC] {route_result.command}")
        print("     (将交由 ReAct Agent 处理)")
        return

    # 听写模式：判断是指令还是普通文本
    match_result = matcher.match(text)

    if match_result.action == InstructionAction.NONE:
        # 普通听写文本
        print(f"  → [Dictation Text] {match_result.text}")
    else:
        # 匹配到指令
        print(
            f"  → [Instruction Action] {match_result.action.value} "
            f"(置信度: {match_result.confidence:.3f})"
        )


def test_text_mode():
    """测试文本模式（不使用麦克风）"""
    print("=== 灵听 (Lyntin) 文本模式测试 ===")
    print("手动输入测试文本，测试意图路由和指令匹配")
    print("输入 'quit' 或 'exit' 退出\n")

    # 初始化配置
    config_loader = ConfigLoader()
    settings = config_loader.settings

    # 初始化路由器和指令匹配器
    router = IntentRouter(config_loader)
    matcher = InstructionMatcher(
        threshold=settings.dictation.instruction_threshold,
        model_name=settings.dictation.embedding_model,
    )

    print(f"魔法唤醒词: {router.wake_word}")
    print(f"指令匹配阈值: {settings.dictation.instruction_threshold}\n")

    # 测试用例
    test_cases = [
        "今天天气很好",
        "回车",
        "这是一段测试文本",
        "删除最后一句",
        "换行",
        "定位导航栏",
        "灵听 帮我打开浏览器",
    ]

    print("=== 自动测试用例 ===\n")
    for text in test_cases:
        print(f"输入: {text}")
        process_text(text, router, matcher)
        print()

    print("=== 交互模式 ===\n")
    while True:
        try:
            user_input = input("请输入文本: ").strip()

            if user_input.lower() in ("quit", "exit", "退出"):
                print("再见！")
                break

            if not user_input:
                continue

            process_text(user_input, router, matcher)
            print()

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}")
            import traceback
            traceback.print_exc()
            break


def main():
    """主入口"""
    import sys

    print("灵听 (Lyntin) - 下一代桌面语音助手\n")

    if len(sys.argv) > 1 and sys.argv[1] == "--audio":
        # 实时音频模式
        test_realtime_audio()
    else:
        # 默认文本模式
        print("提示: 使用 --audio 参数启动实时音频模式\n")
        test_text_mode()


if __name__ == "__main__":
    main()
