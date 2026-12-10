# 提瓦特伴音（teyvat-dub）：原神支线/世界任务本地配音方案

> 项目名：提瓦特伴音（`teyvat-dub`）  
> 版本：V1.0 ｜ 日期：2026-12-10 ｜ 适用平台：macOS 14+（Apple Silicon） / Windows 10 & 11

## 1. 项目定位与当前实现概览

《原神》运营多年，世界任务与支线任务文本量极大且多无官方配音。B 站上有许多 UP 主自发录制的高质量同人配音（fandub），但视频形态无法直接配合游戏游玩。

**提瓦特伴音（`teyvat-dub`）** 解决的核心问题是：**在不修改游戏客户端、不读取内存、不注入进程的前提下，通过屏幕字幕离线识别，在游玩无配音任务时自动播放本地同人配音 MP3。**

```text
游戏 / 云游戏画面（单窗口捕获）
        │  350 ms 周期截取字幕选区
        ▼
  系统原生离线 OCR（macOS Vision / Windows.Media.Ocr）
        │  同行合并 + 说话人剥离
        ▼
  规范化哈希与容错匹配（player-index.json）
        │  2 帧确认 / 防重播 / 新句打断 / 3 帧缺失停止
        ▼
  本地 MP3 实时播放（rodio）
```

### 当前已落地架构（纯 Rust 跨平台原生版）

项目采用**一套纯 Rust 代码编译双平台原生应用**（`app/` 目录），使用 `egui`/`eframe` 直接通过系统图形接口（Metal / OpenGL）绘制界面，**零 WebView、无浏览器渲染进程、无第三方运行时**，后台运行内存极低，不影响游玩体验：

| 模块 | macOS 14+ | Windows 10 / 11 | 说明 |
|---|---|---|---|
| **核心引擎** | 共享 Rust Core (`app/src/core/`) | 共享 Rust Core (`app/src/core/`) | 规范化、包校验、匹配器、字幕剥离、门控、裁剪几何、OCR 行合并 |
| **窗口捕获** | `ScreenCaptureKit`（[macos_bridge.m](../app/native/macos_bridge.m)） | `Windows.Graphics.Capture`（失败自动回退 `PrintWindow`） | 仅捕获所选目标窗口；支持硬件加速浏览器与 DirectX 游戏；刷新预览自动获取最新窗口尺寸 |
| **离线中文 OCR** | Apple `Vision` (`zh-Hans`, accurate) | `Windows.Media.Ocr` (`zh-Hans`) | 全部离线在本机运行，零外置模型体积；Windows 需系统具备简体中文语言包 |
| **音频播放** | `rodio` (CoreAudio) | `rodio` (WASAPI) | 纯 Rust 解码本地 MP3，支持新句毫秒级打断 |
| **桌面界面** | `egui` / `eframe` GPU 直绘 | `egui` / `eframe` GPU 直绘 | 自动加载系统自带中文字体（苹方 / 微软雅黑），零 WebView |
| **打包产物** | `app/dist/提瓦特伴音.app`（约 4.3 MB） | `app/dist/提瓦特伴音.exe`（单文件） | 附带 GitHub Actions 双端自动编译工作流 |

### 既有兼容性

- **语音包双端兼容**：本地配音包目录中同时保留 `player-index.json`（供 `teyvat-dub` 跨平台播放器使用）与 `Genshin/md5_mapping.json`（兼容 Windows 端开源播放器 GI-Subtitles 1.6.14），两者共用同一套 MP3 音频文件。
- **使用边界**：不修改游戏文件、不读取内存、不自动推进对话；仅处理个人合法获取的素材，仅供个人本地使用。

---

## 2. 现有工具调研与选型结论

| 软件 | 平台 | 能力 | 能否用 B 站人声 | 结论 |
|---|---|---|---|---|
| **提瓦特伴音（本项目）** | macOS 14+ / Windows 10 & 11 | 纯原生轻量单程序（~4.3 MB）、离线系统 OCR、单向哈希索引、本地 MP3 即播即断 | 可以（原生支持） | **当前主方案**，一套代码覆盖 Mac 云游戏与 Windows 客户端/网页端 |
| **GI-Subtitles (v1.6.14)** | Windows 10/11 | OCR 识别字幕、双语翻译、内置支线配音、支持 `md5_mapping.json` 本地资源 | 可以（需按其映射格式生成） | **兼容支持**，当前语音包同时附带 `md5_mapping.json` 供 Windows 备选 |
| **genshin-quest-voice-over** | Windows | OCR + Edge TTS 自动朗读 | 不可以（纯机器 TTS） | 缺少人声演技 |
| **GenshinVoiceAndroid** | Android 8+ | 手机端 OCR + 离线 ZIP 语音包 | 可以 | 仅限 Android |
| **HoyoVoice** | macOS / Windows + 采集卡 | 采集主机画面 + 本地 TTS | 不可以（本地 TTS） | 面向主机玩家，硬件门槛高 |

---

## 3. 本地目录结构

```text
teyvat-dub/
├── README.md                       # 项目总览与快速开始
├── .gitignore                      # 忽略 target/、dist/ 与大体积本地音频素材
├── .github/workflows/build.yml     # GitHub Actions 双平台自动编译与 --self-test 验收
├── app/                            # 纯 Rust 跨平台播放器源码与打包脚本
│   ├── Cargo.toml                  # 包名与可执行文件名均为 teyvat-dub
│   ├── build.rs                    # 仅在目标平台为 macOS 时编译并链接原生桥接
│   ├── native/macos_bridge.m       # macOS ScreenCaptureKit + Vision 轻量 Objective-C 桥接
│   ├── Resources/Info.plist        # macOS App Bundle 配置（com.teyvatdub.player）
│   ├── src/
│   │   ├── main.rs                 # CLI/GUI 统一入口（Windows release 双击无黑框，CLI 自动回挂终端）
│   │   ├── app.rs                  # egui 原生界面与 350 ms 后台捕获/识别/播放线程
│   │   ├── audio.rs                # rodio 本地 MP3 播放器
│   │   ├── cli.rs                  # --self-test / --inspect-pack / --probe-image 与 80 项回归测试
│   │   ├── core/                   # 100% 平台无关核心算法
│   │   └── platform/               # macos.rs / windows.rs 平台原生适配
│   ├── build.sh                    # macOS 编译、组装 .app 与 ad-hoc 签名
│   ├── build-windows.ps1           # Windows 单文件 .exe 构建脚本
│   └── dist/                       # 打包输出目录（提瓦特伴音.app / 提瓦特伴音.exe）
├── voice-packs/                    # 已整理的本地任务语音包
│   └── BV1UDyCzAEY8/               # 《晶流与石箱的古歌谣》1,549 段 MP3 + 双索引 + 校对 CSV
├── materials/                      # 原始音频提取素材与早期试听样片
│   ├── extracted/                  # 全片原音轨、人声分离轨、逐句切分索引
│   └── samples/                    # 早期样片提取记录
└── docs/                           # 方案与设计文档（本文档）
```

---

## 4. 播放器核心设计（已实现）

### 4.1 语音包索引格式（`player-index.json` v1）

为了不在索引中保存游戏明文台词，同时支持离线快速匹配与单字 OCR 容错，语音包根目录使用单向摘要索引 `player-index.json`：

```json
{
  "version": 1,
  "entries": [
    {
      "id": "<32 位小写十六进制标识>",
      "file": "Genshin/packs/BV1UDyCzAEY8/audio/0209.mp3",
      "signatures": [
        {
          "digest": "<32 位小写十六进制>",
          "length": 15,
          "deletions": ["<32 位小写十六进制>"]
        }
      ]
    }
  ]
}
```

- **文本规范化**（[text_normalizer.rs](../app/src/core/text_normalizer.rs)）：`NFKC` → `lowercase` → 仅保留 Unicode 类别 `Lu Ll Lt Lm Lo Nd Nl No` → UTF-8 计算 SHA-256 取前 16 字节输出 32 位小写十六进制。
- **`length` 与 `deletions`**：`length` 为规范化后的 Unicode scalar 数（必须 `>= 1`）；当 `length >= 8` 时为每个“删去 1 个 scalar”的版本计算摘要并去重排序；`length < 8` 时为空数组。
- **包安全校验**（[pack_loader.rs](../app/src/core/pack_loader.rs)）：加载时校验版本、`id` 格式与唯一性、签名合法性，以及全部引用的 `.mp3` 文件真实存在；严格拒绝绝对路径、Windows 盘符、反斜杠、`..`、空路径段以及通过符号链接越出提取包目录的索引或音频文件。

### 4.2 字幕提取、行合并与匹配策略

1. **OCR 行合并**（[ocr_grouping.rs](../app/src/core/ocr_grouping.rs)）：将各平台 OCR 框统一转换到左上角原点归一化坐标，按严格全序（`mid_y` 升序、再 `min_x` 升序）排序，按垂直重叠度（≥ 较小行高的 45%）合并同一视觉行的文本碎片。
2. **说话人剥离**（[subtitle_extractor.rs](../app/src/core/subtitle_extractor.rs)）：构造保守候选集并按规范化长度降序排列：
   - 所有识别行合并；
   - 剥离首行冒号/分号（`：:﹕;；`）前的说话人前缀（支持多剥离一次重复前缀）；
   - 剥离独立首行说话人（首行 ≤ 16 scalar 且不含句末标点，支持正文短于说话人名字的短对白如「嗯？」「怎么了？」）。
3. **匹配与歧义保护**（[pack_model.rs](../app/src/core/pack_model.rs)）：
   - **精确匹配优先**：只要任意候选精确命中至少一个身份，就不再进入容错阶段；若命中多个冲突身份，返回 `Ambiguous` 并保持静音，绝不猜测。
   - **容错匹配**：仅对长度 ≥ 8 scalar 的候选启用，基于单字符删除哈希交集（覆盖 1 处多字、1 处缺字、1 处替换及同长度的 1 删 1 增），同样要求命中唯一身份。

### 4.3 播放门控与裁剪几何

- **防抖门控**（[voice_gate.rs](../app/src/core/voice_gate.rs)）：
  - 连续 **2 帧**命中同一 `entry_id` 才触发播放；
  - 同一句停留在屏幕时不会重复播放；
  - 连续 2 帧稳定识别到新句时立即打断旧语音并播放新句；
  - 连续 **3 帧**缺失（无文字、未匹配、歧义或 OCR 失败）停止当前语音并重置状态，允许同一句再次出现后重新播放；单帧未确认的误匹配不会重置缺失计数。
- **选区归一化**（[crop_geometry.rs](../app/src/core/crop_geometry.rs)）：预览区采用 aspect-fit 等比显示，黑边不计入选区；坐标以 `[0, 1]` 归一化保存，裁剪像素矩形严格钳位在图像边界内。

### 4.4 命令行验收接口

图形界面与 CLI 共用同一个可执行文件（[cli.rs](../app/src/cli.rs)），无需屏幕录制权限即可做自动化回归验收：

- `teyvat-dub --self-test`：运行内置 80 项回归测试（规范化、精确/容错匹配、歧义拒绝、说话人剥离含短对白、门控含单帧噪音测试、裁剪边界、OCR 行合并、包安全校验）。
- `teyvat-dub --inspect-pack <pack-root>`：完整校验本地语音包并输出有效条目数。
- `teyvat-dub --probe-image <pack-root> <image-path>`：对单张图片执行真实本机离线 OCR + 字幕提取与匹配，命中时仅向 stdout 输出 MP3 相对路径。

---

## 5. 当前验证状态与样本数据

### 5.1 首个完整任务语音包：《晶流与石箱的古歌谣》

- 素材来源：B 站同人配音视频 [BV1UDyCzAEY8](https://www.bilibili.com/video/BV1UDyCzAEY8/)
- 语音包目录：[voice-packs/BV1UDyCzAEY8/晶流与石箱的古歌谣-GI-Subtitles-7.2 解压](../voice-packs/BV1UDyCzAEY8/晶流与石箱的古歌谣-GI-Subtitles-7.2%20解压)
- 早期样片与全片提取素材：[materials/samples/BV1UDyCzAEY8/提取记录.md](../materials/samples/BV1UDyCzAEY8/提取记录.md)、[materials/extracted/BV1UDyCzAEY8/全片提取说明.md](../materials/extracted/BV1UDyCzAEY8/全片提取说明.md)
- 覆盖统计：共 **1,549 个有效播放条目 / 1,614 个签名 / 1,549 段 MP3**，见到斯露德殿下后的第一条对白（原片 `00:24:45.615`，`0209.mp3`）及后续 37 段已全部入包。

### 5.2 当前已完成验证

- [x] macOS Apple Silicon 原生编译、打包与签名：`app/dist/提瓦特伴音.app`（可执行文件 4.3 MB，0 警告）
- [x] Windows 目标（`x86_64-pc-windows-msvc`）严格编译类型检查通过（0 错误、0 警告）
- [x] 内置 `--self-test` 80 项回归检查全部通过
- [x] `--inspect-pack` 校验《晶流与石箱的古歌谣》1,549 条目全部通过
- [x] `--probe-image` 真实中文字幕图片端到端 Apple Vision OCR → 说话人剥离 → 匹配链路通过
- [x] GitHub Actions 双平台自动编译打包配置（[.github/workflows/build.yml](../.github/workflows/build.yml)）

### 5.3 待实机验证项

- [ ] **macOS 网页云原神实播**：记录正常游玩时的触发延迟、错播率、漏播率，以及对话选项/黑屏过场表现。
- [ ] **Windows 10/11 真机实播**：运行 `app/build-windows.ps1` 编译出 `提瓦特伴音.exe`，验证 PC 原神客户端（DirectX）与浏览器云原神在 WGC 抓图 + `Windows.Media.Ocr` 下的触发延迟与稳定性。

---

## 6. 后续演进规划：离线语音包生产端（可选）

当前《晶流与石箱的古歌谣》语音包已通过离线脚本加工完成。后续若需要批量制作更多世界任务的 B 站同人语音包，可围绕同一套 `player-index.json`（及可选 `md5_mapping.json`）规范按需补充离线生产工具链（推荐使用 Python 3.11+ 与 FFmpeg）：

1. **任务文本与素材管理**：导入任务台词（CSV / BWiki / 任务分段与分支）并绑定 B 站本地视频起止时间段，支持一个任务跨多段视频、一个视频覆盖多任务。
2. **字幕获取与序列对齐**：支持导入手动 SRT/VTT、B 站 CC 字幕、画面 OCR 或 Whisper 转写；利用任务台词顺序做带空位惩罚的序列对齐，自动标记缺句、插话、一拖多/多合一与同文重复句。
3. **音频切分与响度统一**：按毫秒时间轴切分并保留前后缓冲（起点参考前 80 ms、后 150 ms，按相邻人声收紧），支持可选人声分离（Demucs），响度统一约 -16 LUFS，输出 44.1 kHz / 128 kbps MP3。
4. **轻量校对与导出**：针对低置信度、短句与同键冲突片段提供人工试听、微调切点与改匹配，最终一键导出可直接被 `teyvat-dub` 加载的标准语音包（并可选同步导出 GI-Subtitles `md5_mapping.json`）。

---

## 7. 风险与应对

| 风险 | 概率 | 影响 | 当前或计划应对 |
|---|---|---|---|
| 实时 OCR 受游戏字体、背景特效或缩放影响 | 中 | 中 | 支持单字容错匹配与 2 帧防抖确认；窗口缩放后支持一键刷新预览重新框选 |
| macOS ad-hoc 签名重编译后 TCC 权限失效 | 高 | 中 | 改代码重编后需在系统设置中移除旧条目重加，或改用固定本地开发证书签名 |
| Windows 系统缺少简体中文 OCR 语言包 | 低 | 中 | 启动 OCR 时自动检测并在界面给出明确指引（添加 Windows 简体中文语言包） |
| 同一句台词在任务外或官方有配音场景误触发 | 中 | 中 | 按任务手动选包，离开无配音任务时点击「停止」 |
| 离线切分时间边界或对齐有误 | 中 | 高 | 导出前结合 `覆盖与校对.csv` 重点抽查短句与待复核条目 |
| 版权与分发风险 | — | — | `.gitignore` 默认忽略音视频与语音包；仅个人本地使用，不分发素材与游戏文本 |

---

## 8. 参考资料

- GI-Subtitles 项目主页：<https://github.com/qew21/Genshin-Subtitles>
- GI-Subtitles 1.6.14 发布页：<https://github.com/qew21/Genshin-Subtitles/releases/tag/1.6.14>
- 样片与全片提取来源（B 站）：<https://www.bilibili.com/video/BV1UDyCzAEY8/>
- 任务对白参考（BWiki）：<https://wiki.biligame.com/ys/晶流与石箱的古歌谣>
