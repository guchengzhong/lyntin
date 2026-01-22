# 音频捕获功能开发说明

## 新增模块

### 1. core/engine/audio_recorder.py
**非阻塞音频流采样器**
- 使用 `sounddevice` 实现实时音频捕获
- 线程安全的 `queue.Queue` 存储音频数据
- 基于能量的 VAD（Voice Activity Detection）
- 支持上下文管理器（`with` 语句）

**关键特性**：
- 采样率：16000Hz（可配置）
- 单声道录音
- VAD 阈值检测，只推送有声音的片段
- 静音超时自动停止推送

### 2. core/engine/stt.py 增强
**实时转录功能**
- `transcribe_realtime()` 生成器：从队列读取音频流
- 自动累积音频块（默认 2 秒）
- 临时文件转换供 Whisper 处理
- 流式输出识别文本

### 3. 配置扩展

#### config/settings.yaml
```yaml
audio:
  sample_rate: 16000      # 采样率
  channels: 1             # 通道数
  blocksize: 1024         # 帧数
  vad_threshold: 0.01     # VAD 阈值
  silence_duration: 0.5   # 静音持续时长

stt:
  chunk_duration: 2.0     # 音频块时长（秒）
```

#### core/config_loader.py
- 新增 `AudioConfig` 类
- 更新 `STTConfig` 添加 `chunk_duration`
- `Settings` 包含 `audio` 配置

### 4. main.py 集成

**两种运行模式**：

#### 默认文本模式
```bash
uv run python main.py
```
- 手动输入文本测试
- 自动测试用例演示
- 无需麦克风

#### 实时音频模式
```bash
uv run python main.py --audio
```
- 真实麦克风输入
- 录音 → 转录 → 路由 → 指令匹配
- Ctrl+C 退出

## 完整流程

```
麦克风 → AudioRecorder (VAD) → Queue → STTEngine.transcribe_realtime()
   ↓
 转录文本 → IntentRouter (DICTATION/MAGIC 判断)
   ↓
 DICTATION 模式 → InstructionMatcher (语义匹配)
   ↓
 输出：[Dictation Text] 或 [Instruction Action]
```

## 依赖安装

```bash
uv pip install sounddevice numpy scipy faster-whisper sentence-transformers
```

## 使用示例

### 文本模式输出示例
```
输入: 回车
  → [Instruction Action] ENTER (置信度: 0.892)

输入: 今天天气很好
  → [Dictation Text] 今天天气很好

输入: 灵听 帮我打开浏览器
  → [MAGIC] 帮我打开浏览器
     (将交由 ReAct Agent 处理)
```

### 音频模式输出示例
```
[转录] 回车
  → [Instruction Action] ENTER (置信度: 0.892)

[转录] 这是一段测试文本
  → [Dictation Text] 这是一段测试文本

[转录] 灵听打开文件管理器
  → [MAGIC] 打开文件管理器
     (将交由 ReAct Agent 处理)
```

## 架构亮点

✅ **模块化设计**：录音、转录、路由、匹配完全解耦
✅ **类型安全**：全部使用 Type Hints
✅ **配置驱动**：所有参数从 settings.yaml 读取
✅ **线程安全**：使用 Queue 和 Lock 保证并发安全
✅ **VAD 优化**：只处理有声音的片段，节省计算
✅ **流式设计**：生成器模式，内存高效

## 下一步

- 优化 VAD 算法（可考虑使用 WebRTC VAD）
- 添加音频可视化（波形图）
- 实现音频缓存和回放功能
- 集成真正的流式 Whisper（避免临时文件）
