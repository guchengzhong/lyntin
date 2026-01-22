# CLAUDE.md - 灵听 (Lyntin) 开发规范

## 项目愿景
- **灵听 (Lyntin)**: 2026年下一代桌面语音助手。
- **核心理念**: 极简设计、意图驱动、神话浪漫主义（言灵、聊斋意境）。
- **主要模式**: 
  1. 听写模式 (Dictation): 实时转录、语义指令对齐。
  2. 魔法模式 (Magic): 唤醒词激活、基于 ReAct 的 Agent 自动执行系统任务。

## 技术规范
- **语言**: Python 3.13+ (核心逻辑), 未来集成 Tauri 2.0 (Rust 壳)。
- **包管理**: 使用 `uv` (严格禁止使用 pip/conda 直接操作)。
- **代码风味**: 
  - 遵循 PEP 8，使用极简、清晰的命名。
  - 必须包含 Type Hints (类型标注)。
  - 模块化设计，逻辑层 (core) 与 接口层 (interface) 必须解耦。

## 常用命令
- **环境激活**: `source .venv/bin/activate`
- **安装依赖**: `uv pip install <package>`
- **运行测试**: `uv run python main.py` 或 `pytest`
- **代码检查**: `ruff check .` (建议安装)

## 核心架构逻辑
- `core/router.py`: 负责意图路由逻辑。
- `core/agent/`: 存放自定义 ReAct Agent 逻辑。
- `tools/`: 存放 Agent 可调用的系统能力插件。
- 魔法唤醒词预设（支持用户自定义）：如"呜呼拉呼"。