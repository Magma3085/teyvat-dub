# 提瓦特伴音（teyvat-dub）

面向《原神》无配音世界任务/支线任务的**跨平台本地同人配音播放器**（支持 **macOS 14+** 与 **Windows 10/11**）。

基于纯 Rust + `egui`/`eframe` GPU 直绘，**零 WebView、无浏览器进程、零第三方运行时**。识别游戏或云游戏浏览器画面中的简体中文字幕，自动匹配并播放本地任务语音包中的 MP3。

## 目录结构

```text
.
├── app/                   # 跨平台纯 Rust 播放器源码与打包脚本（teyvat-dub）
│   ├── dist/              # 编译产物：提瓦特伴音.app（macOS） / 提瓦特伴音.exe（Windows）
│   ├── src/               # 跨平台核心逻辑、macOS/Windows 原生适配、GUI 与 CLI
│   ├── native/            # macOS ScreenCaptureKit + Vision 桥接
│   ├── build.sh           # macOS 一键打包脚本
│   └── build-windows.ps1  # Windows 一键打包脚本
├── voice-packs/           # 已整理的本地任务语音包（含 player-index.json 与 MP3）
├── materials/             # 原始音频提取素材与早期试听样片（extracted / samples）
├── docs/                  # 早期方案与架构设计文档
└── .github/workflows/     # GitHub Actions 双平台自动打包配置
```

## 快速开始

### macOS（Apple Silicon，macOS 14+）

直接打开已打包的应用：

```bash
open "app/dist/提瓦特伴音.app"
```

如需重新编译：

```bash
cd app && ./build.sh
```

### Windows（Windows 10 / 11）

安装 [Rust](https://rustup.rs/) 后在 PowerShell 中构建单文件 `.exe`：

```powershell
cd app
.\build-windows.ps1
.\dist\提瓦特伴音.exe
```

详细用法、语音包格式与 CLI 验收说明见 [app/README.md](app/README.md)。
