# 提瓦特伴音（teyvat-dub）

独立的 **macOS + Windows** 原生《原神》支线/世界任务配音播放器（基于 Rust + `egui`/`eframe` GPU 直绘，**零 WebView、无浏览器进程、无第三方运行时**）。识别游戏或云游戏浏览器画面中的简体中文字幕，自动播放当前任务包中的本地 MP3。

## 双平台原生能力

| 平台 | 窗口捕获 | 离线简体中文 OCR | 音频播放 | 构建产物 |
|---|---|---|---|---|
| **macOS 14+** | `ScreenCaptureKit` | Apple `Vision` (`zh-Hans`) | `rodio` (CoreAudio) | `dist/提瓦特伴音.app` |
| **Windows 10/11** | `Windows.Graphics.Capture`（失败回退 `PrintWindow`） | `Windows.Media.Ocr` (`zh-Hans`) | `rodio` (WASAPI) | `dist/提瓦特伴音.exe` |

> **说明**：Windows 端离线 OCR 使用系统自带的简体中文语言包（中文版 Windows 默认已安装；如为英文系统，请在「Windows 设置 → 时间和语言 → 语言」添加“中文（简体）”）。

## 使用步骤

1. 打开 `dist/提瓦特伴音.app`（macOS）或 `dist/提瓦特伴音.exe`（Windows），打开《原神》客户端或浏览器云原神。
2. 点击「选择提取包…」，选中包含 `player-index.json` 的已解压配音包根目录（例如 [《晶流与石箱的古歌谣》已解压配音包](<../voice-packs/BV1UDyCzAEY8/晶流与石箱的古歌谣-GI-Subtitles-7.2 解压>)）。
3. 点击「选择游戏窗口…」。
   - **macOS 首次使用**：点击「请求权限」，在「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」授权后重启应用，再选窗口。
   - **Windows**：无需额外权限，直接选择游戏或浏览器窗口。
4. 在静态预览上按住鼠标拖动框选字幕区域（覆盖完整对白）。调整窗口大小或比例后，点「刷新预览」再重新框选。
5. 点击「开始播放」。播放器约每 350 ms 识别一次，连续两帧命中同一句后播放本地 MP3；同句停留不重复，新句确认自动打断上一句，连续三帧缺失自动停止并重置。

## 可选 OCR 模型与日志目录

应用在**启动目录**（macOS 为 `提瓦特伴音.app` 所在目录，Windows 为 `提瓦特伴音.exe` 所在目录）下自动创建两个文件夹：

- `config.json`：自动记忆上次使用的配音模式、最近 6 条本地语音包/B 站续播进度、音量、快捷键、自动空格与字幕裁剪配置。
- `models/`：存放通过界面「选择 / 下载模型…」按需下载的 PaddleOCR ONNX 模型、可选 **Silero VAD v5**（约 2.1 MB，提升直出模式人声切点精度）与 `ocr-config.json` 配置。
  - **系统原生 OCR**（内置，0 MB）：Apple Vision / Windows.Media.Ocr，免下载开箱即用。
  - **PP-OCRv5 Mobile**（推荐，约 20.5 MB）：18,383 大字表，对复杂亮背景、发光描边与原神专有名词识别率最高。
  - **PP-OCRv6 Tiny**（超轻极速，约 6.1 MB）：6,904 字表，体积最小、CPU 推理极快，适合轻薄本。
  - **PP-OCRv4 Mobile**（经典均衡，约 15.0 MB）：6,623 常用字表，识别稳健、资源适中。
- `tools/`（可选）：若未在系统 PATH 安装 `yt-dlp` / `ffmpeg` / `demucs`，可在界面直接点「一键下载 yt-dlp / ffmpeg」自动落盘到此目录，或手动放入可执行文件。
- `cache/`：存放「B 站视频实时解析」边玩边切分沉淀的音频与 `player-index.json`（下次打开同一视频直接从历史续播秒载复用；界面内可查看磁盘占用、一键清理或导出为独立本地语音包）。
- `logs/`：按日期写入运行日志 `teyvat-dub-YYYY-MM-DD.log`（自动保留最近 14 天），界面内可直接「查看运行日志」或「打开日志目录」。

## 实用便捷能力

- **音量调节与重播**：支持 `0% ~ 200%` 实时音量调节与「重播上一句」；实时解析切分内置动态响度均衡。
- **精简置顶小窗**：点击顶部「置顶小窗」收起为始终置顶的紧凑状态栏，方便单屏游玩。
- **全局快捷键**（可开关，游玩全屏/云游戏无需切出窗口）：
  - `Ctrl + Option/Alt + P`：开始 / 停止播放
  - `Ctrl + Option/Alt + R`：重播上一句语音
  - `Ctrl + Option/Alt + ← / →`：B 站实时进度微调 `-30 秒 / +30 秒`
- **最近识别诊断**：运行状态卡片内置「最近识别诊断（近 8 次）」折叠面板，实时显示 OCR 引擎、耗时、命中状态与识别文本。

## B 站视频实时解析（与本地语音包双模式并存）

在「1. 配音来源」顶部可在 **「本地语音包（已分离音频）」** 与 **「B 站视频实时解析」** 之间自由切换：

1. 准备外部工具：`yt-dlp` 与 `ffmpeg`（macOS 可执行 `brew install yt-dlp ffmpeg`，Windows 可执行 `winget install yt-dlp.yt-dlp Gyan.FFmpeg`，或放入启动目录 `tools/` 文件夹）。
2. 粘贴 B 站视频链接或 BV 号（自动识别 `?t=1485` 起点与 `?p=` 分 P），按需展开「可选增强」配置 B 站登录态（免登录 / 浏览器 Cookie / `cookies.txt` / `SESSDATA`）与可选 Demucs 人声分离（默认关闭走极速直出）。
3. 点击「解析视频」后，选择章节或输入起始时间，点击「开始实时缓冲」——后台按 60 秒滑窗始终超前玩家 3 分钟实时解析（有 CC/AI 字幕自动走字幕快轨，无字幕自动走硬字幕抽帧 OCR + 自适应能量切点）。
4. 游玩期间可通过运行状态栏的 `⏪ -30秒` / `⏩ +30秒` / `跳转定位` 随时微调同步进度。

## 本地构建

需要已安装 Rust 稳定版工具链（[rustup](https://rustup.rs/)）。

### macOS（产出 `.app`）

```bash
./build.sh
open "dist/提瓦特伴音.app"
```

### Windows（产出单文件 `.exe`）

在 Windows PowerShell 中执行：

```powershell
.\build-windows.ps1
.\dist\提瓦特伴音.exe
```

### 双平台自动打包（GitHub Actions）

仓库根目录已附带 [.github/workflows/build.yml](../.github/workflows/build.yml)，推送至 GitHub 后可自动同时编译产出 macOS `.app` 压缩包与 Windows 单文件 `.exe`。

## 提取包约定

与既有 `player-index.json` 规范 100% 兼容：

```text
player-index.json
Genshin/packs/.../audio/0209.mp3
```

- 文本规范化：NFKC → 小写 → 仅保留 Unicode scalar 类别 `Lu Ll Lt Lm Lo Nd Nl No`。
- 摘要：规范化文本 UTF-8 的 SHA-256 前 16 字节，32 位小写十六进制。
- 容错匹配：限于至少 8 个 scalar 的 OCR 候选，基于单字符删除哈希（覆盖一处多字、缺字、替换，以及同长度的一删一增），且要求命中唯一；歧义时保持静音。
- 安全校验：拒绝绝对路径、盘符、反斜杠、`..`、空路径段、空签名（`length == 0`），以及指向包外的符号链接。

## 命令行验收

CLI 与图形界面共用同一个可执行文件（不需要屏幕录制权限）：

```bash
# macOS:
BIN="dist/提瓦特伴音.app/Contents/MacOS/teyvat-dub"
# Windows:
# BIN="dist\提瓦特伴音.exe"

# 运行内置回归测试（80 项检查）
"$BIN" --self-test

# 校验提取包并报告有效条目数
"$BIN" --inspect-pack "/path/to/pack-root"

# 对本地图片执行离线 OCR 与字幕匹配（可选 --model 指定已下载的 ONNX 模型）
"$BIN" --probe-image "/path/to/pack-root" "/path/to/subtitle.png"
"$BIN" --probe-image "/path/to/pack-root" "/path/to/subtitle.png" --model pp-ocrv5-mobile
```

## 源码结构

```text
Cargo.toml          Rust 依赖与双平台目标配置
build.rs            macOS 原生 Objective-C 桥接编译配置
native/             macOS ScreenCaptureKit + Vision 轻量桥接（macos_bridge.m）
src/core/           100% 跨平台核心：规范化、包校验、匹配器、字幕剥离、门控、裁剪几何、OCR 行合并
src/platform/       双端原生适配：macos.rs / windows.rs
src/audio.rs        跨平台本地 MP3 播放与打断（rodio）
src/app.rs          纯 Rust egui 原生 GPU 界面、模型下载管理与后台轮询
src/app_config.rs   启动目录 config.json 持久化配置与最近历史/断点续播记忆
src/app_paths.rs    启动目录解析（models/、tools/、cache/、logs/）与系统目录打开
src/external_tools.rs 外部工具（yt-dlp / ffmpeg / demucs）检测与一键下载
src/bilibili_live.rs B 站视频探测、并发滑窗实时解析、字幕区预览与缓存导出
src/vad_engine.rs   纯 Rust Silero VAD v5 ONNX 语音活动检测引擎
src/logger.rs       启动目录按日滚动文件日志与内存最近日志缓存
src/ocr_engine.rs   可选 PaddleOCR 模型清单、SHA-256 流式下载与纯 Rust 推理引擎
src/cli.rs          CLI 子命令与内置回归测试套件
build.sh            macOS 编译、打包与 ad-hoc 签名
build-windows.ps1   Windows 单文件 .exe 构建脚本
```
