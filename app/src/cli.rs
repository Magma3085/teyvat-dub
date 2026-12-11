use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::app_config::{self, AppConfig, RecentBiliItem, SavedSourceMode};
use crate::app_paths;
use crate::bilibili_live;
use crate::vad_engine;
use crate::core::crop_geometry::{self, NormalizedRect, PixelRect, RectF, SubtitlePreset};
use crate::core::ocr_grouping::{group_ocr_lines, OcrBox, OcrRawItem};
use crate::core::pack_loader;
use crate::core::pack_model::{
    infer_order_from_file, PlayerIndex, VoiceEntry, VoicePack, VoiceSignature,
};
use crate::core::subtitle_extractor::{
    self, SubtitleMatchKind, SubtitleResolution,
};
use crate::core::text_normalizer;
use crate::core::voice_gate::{VoiceGate, VoiceGateAction};
use crate::logger;
use crate::ocr_engine::{self, OcrModelId, ALL_MODELS};
use crate::platform;

/// Returns Some(exit_code) when CLI mode handled the invocation, or None to launch GUI.
pub fn run_cli(args: &[String]) -> Option<i32> {
    if args.len() <= 1 {
        return None;
    }
    match args[1].as_str() {
        "--self-test" => {
            if args.len() != 2 {
                eprintln!("用法：--self-test");
                return Some(2);
            }
            Some(if run_self_test() { 0 } else { 1 })
        }
        "--inspect-pack" => Some(inspect_pack(args)),
        "--probe-image" => Some(probe_image(args)),
        "--help" | "-h" => {
            if args.len() != 2 {
                eprintln!("用法：--help");
                return Some(2);
            }
            print_usage(false);
            Some(0)
        }
        other => {
            if other.starts_with("-psn_") {
                return None;
            }
            eprintln!("未知参数：{other}");
            print_usage(true);
            Some(2)
        }
    }
}

fn inspect_pack(args: &[String]) -> i32 {
    if args.len() != 3 {
        eprintln!("用法：--inspect-pack <pack-root>");
        return 2;
    }
    match pack_loader::load_voice_pack(Path::new(&args[2])) {
        Ok(pack) => {
            println!("valid entries: {}", pack.entries.len());
            0
        }
        Err(err) => {
            eprintln!("提取包无效：{err}");
            1
        }
    }
}

fn probe_image(args: &[String]) -> i32 {
    let model_id = if args.len() == 4 {
        OcrModelId::SystemNative
    } else if args.len() == 6 && args[4] == "--model" {
        match OcrModelId::from_str(&args[5]) {
            Some(id) => id,
            None => {
                eprintln!(
                    "未知 OCR 模型：{}（可选：system-native / pp-ocrv5-mobile / pp-ocrv6-tiny / pp-ocrv4-mobile）",
                    args[5]
                );
                return 2;
            }
        }
    } else {
        eprintln!("用法：--probe-image <pack-root> <image-path> [--model <model-id>]");
        return 2;
    };
    let pack = match pack_loader::load_voice_pack(Path::new(&args[2])) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("提取包无效：{err}");
            return 1;
        }
    };

    let img_path = Path::new(&args[3]);
    let dyn_img = match image::open(img_path) {
        Ok(img) => img,
        Err(err) => {
            eprintln!("无法读取图像（{}）：{err}", img_path.display());
            return 2;
        }
    };
    let rgba = dyn_img.to_rgba8();
    let (width, height) = rgba.dimensions();

    let lines = if model_id.is_external() {
        let engine = match ocr_engine::load_onnx_engine(ocr_engine::default_models_dir(), model_id)
        {
            Ok(e) => e,
            Err(err) => {
                eprintln!("加载模型失败：{err}");
                return 3;
            }
        };
        match ocr_engine::recognize_with_onnx(&engine, rgba.as_raw(), width, height, false) {
            Ok(l) => l,
            Err(err) => {
                eprintln!("文字识别失败：{err}");
                return 3;
            }
        }
    } else {
        match platform::recognize_rgba(rgba.as_raw(), width, height, 1) {
            Ok(l) => l,
            Err(err) => {
                eprintln!("文字识别失败：{err}");
                return 3;
            }
        }
    };
    let texts: Vec<String> = lines
        .into_iter()
        .map(|l| l.text)
        .filter(|t| !t.is_empty())
        .collect();
    if texts.is_empty() {
        eprintln!("图像中没有识别到文字");
        return 4;
    }

    match subtitle_extractor::resolve_subtitle(&texts, &pack) {
        SubtitleResolution::Matched(matched) => match pack.entry(&matched.entry_id) {
            Some(entry) => {
                let _ = writeln!(std::io::stdout(), "{}", entry.file);
                0
            }
            None => {
                eprintln!("内部错误：匹配结果缺少条目");
                6
            }
        },
        SubtitleResolution::NoMatch => {
            eprintln!("未匹配到本地语音");
            4
        }
        SubtitleResolution::Ambiguous(ids) => {
            eprintln!("匹配到多个冲突身份（{} 个），保持静音", ids.len());
            5
        }
    }
}

fn print_usage(to_stderr: bool) {
    let usage = "\
用法：
  teyvat-dub                         启动图形界面
  teyvat-dub --self-test             运行内置回归测试
  teyvat-dub --inspect-pack <目录>   校验提取包并输出有效条目数
  teyvat-dub --probe-image <目录> <图片> [--model <id>]  对图片执行离线 OCR 并输出匹配的相对路径";
    if to_stderr {
        eprintln!("{usage}");
    } else {
        println!("{usage}");
    }
}

// MARK: - Self-test suite (mirrors all 80 regression checks)

struct TestContext {
    checks: usize,
    failures: usize,
}

impl TestContext {
    fn new() -> Self {
        Self {
            checks: 0,
            failures: 0,
        }
    }

    fn expect(&mut self, cond: bool, label: &str) {
        self.checks += 1;
        if cond {
            println!("  [ok] {label}");
        } else {
            self.failures += 1;
            println!("  [FAIL] {label}");
        }
    }

    fn equal<T: PartialEq + std::fmt::Debug>(&mut self, actual: T, expected: T, label: &str) {
        self.checks += 1;
        if actual == expected {
            println!("  [ok] {label}");
        } else {
            self.failures += 1;
            println!("  [FAIL] {label}");
            println!("         期望: {expected:?}");
            println!("         实际: {actual:?}");
        }
    }

    fn fail(&mut self, msg: &str) {
        self.checks += 1;
        self.failures += 1;
        println!("  [FAIL] {msg}");
    }
}

pub fn run_self_test() -> bool {
    let mut ctx = TestContext::new();
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let workspace = std::env::temp_dir().join(format!(
        "TeyvatDubSelfTest-{}-{nonce}",
        std::process::id()
    ));
    if let Err(err) = fs::create_dir_all(&workspace) {
        println!("[FAIL] 无法创建临时测试目录：{err}");
        return false;
    }

    println!("== 提瓦特伴音 (teyvat-dub) self-test ==");
    test_normalization(&mut ctx);
    test_matching(&mut ctx, &workspace);
    test_ambiguity(&mut ctx, &workspace);
    test_speaker_and_exact_priority(&mut ctx, &workspace);
    test_cursor_window_matching(&mut ctx, &workspace);
    test_voice_gate(&mut ctx);
    test_geometry(&mut ctx);
    test_ocr_grouping(&mut ctx);
    test_validation(&mut ctx, &workspace);
    test_paths_logger_and_models(&mut ctx, &workspace);
    test_bilibili_live_core(&mut ctx, &workspace);

    let _ = fs::remove_dir_all(&workspace);

    println!();
    if ctx.failures == 0 {
        println!("SELF-TEST PASSED ({} checks)", ctx.checks);
        true
    } else {
        println!("SELF-TEST FAILED ({}/{} checks failed)", ctx.failures, ctx.checks);
        false
    }
}

fn section(title: &str) {
    println!("\n-- {title}");
}

fn matches(res: &SubtitleResolution, id: &str, kind: SubtitleMatchKind) -> bool {
    matches!(res, SubtitleResolution::Matched(m) if m.entry_id == id && m.kind == kind)
}

fn test_normalization(ctx: &mut TestContext) {
    section("NFKC / lowercase / 类别过滤 / SHA-256");
    ctx.equal(
        text_normalizer::normalize("  ＡＢＣ１２３，！ "),
        "abc123".to_string(),
        "全角字母数字 + 标点折叠",
    );
    ctx.equal(
        text_normalizer::normalize("星 穹\n铁\t道"),
        "星穹铁道".to_string(),
        "空白移除",
    );
    ctx.equal(
        text_normalizer::normalize("Über—测试①"),
        "über测试1".to_string(),
        "兼容字符与大小写",
    );
    ctx.expect(
        text_normalizer::normalize("é😀#") == "é",
        "只保留字母与数字类别",
    );

    let digest = text_normalizer::digest("ＡＢＣ１２３");
    ctx.expect(
        text_normalizer::is_lowercase_hex32(&digest),
        "摘要为 32 位小写十六进制",
    );
    ctx.equal(
        digest,
        text_normalizer::digest("abc123"),
        "摘要基于规范化 UTF-8",
    );

    let short = text_normalizer::make_signature("短句");
    ctx.equal(short.length, 2, "length 按规范化 Unicode scalar 计数");
    ctx.expect(short.deletions.is_empty(), "长度 < 8 时 deletions 为空");

    let long = text_normalizer::make_signature("八个字符测试用例");
    ctx.equal(long.length, 8, "8 个 scalar 的 length");
    ctx.expect(!long.deletions.is_empty(), "长度 >= 8 时生成删除摘要");
    let unique: BTreeSet<&String> = long.deletions.iter().collect();
    ctx.equal(unique.len(), long.deletions.len(), "deletions 已去重");
}

fn test_matching(ctx: &mut TestContext, workspace: &Path) {
    section("精确匹配 / 一处 OCR 差异 / 短文本不启用容错");
    let text_a = "这是一句测试对白内容";
    let text_b = "另一段完全不同测试台词";
    let text_c = "甲乙丙丁";
    let pack = match make_fixture(
        "matching",
        workspace,
        &[("exact", text_a), ("other", text_b), ("short", text_c)],
    ) {
        Ok(p) => p,
        Err(err) => {
            ctx.fail(&format!("匹配测试准备失败：{err}"));
            return;
        }
    };
    let id_a = text_normalizer::digest("exact");

    let exact = subtitle_extractor::resolve_subtitle(&[text_a.to_string()], &pack);
    ctx.expect(matches(&exact, &id_a, SubtitleMatchKind::Exact), "干净全文精确匹配");

    let exact_punct =
        subtitle_extractor::resolve_subtitle(&["这是一句，测试对白内容！".to_string()], &pack);
    ctx.expect(
        matches(&exact_punct, &id_a, SubtitleMatchKind::Exact),
        "标点差异不影响精确匹配",
    );

    let substituted =
        subtitle_extractor::resolve_subtitle(&["这是一句测试对话内容".to_string()], &pack);
    ctx.expect(
        matches(&substituted, &id_a, SubtitleMatchKind::Fuzzy),
        "一处替换通过 deletion 交集匹配",
    );

    let extra =
        subtitle_extractor::resolve_subtitle(&["这这是一句测试对白内容".to_string()], &pack);
    ctx.expect(
        matches(&extra, &id_a, SubtitleMatchKind::Fuzzy),
        "一处多字匹配",
    );

    let missing =
        subtitle_extractor::resolve_subtitle(&["这是一句测试对内容".to_string()], &pack);
    ctx.expect(
        matches(&missing, &id_a, SubtitleMatchKind::Fuzzy),
        "一处缺字匹配",
    );

    let short_fuzzy = subtitle_extractor::resolve_subtitle(&["甲乙丙戊".to_string()], &pack);
    ctx.equal(
        short_fuzzy,
        SubtitleResolution::NoMatch,
        "少于 8 个 scalar 的候选不做容错",
    );

    if let Ok(ext_pack) = make_fixture(
        "matching-extended",
        workspace,
        &[
            ("len8", "八个字符测试用例"),
            (
                "longline",
                "哼哼，据说是一位带着兜帽又一头白发的神秘女士…难道不是萨杜诺娃请来刺杀阿尔维斯大公的刺客吗。",
            ),
        ],
    ) {
        let id8 = text_normalizer::digest("len8");
        let miss_from_8 =
            subtitle_extractor::resolve_subtitle(&["八个字符测试用".to_string()], &ext_pack);
        ctx.expect(
            matches(&miss_from_8, &id8, SubtitleMatchKind::Fuzzy),
            "8 字参考句缺 1 字（7 字候选）可容错匹配",
        );

        let id_long = text_normalizer::digest("longline");
        let tail_icon_and_extra = subtitle_extractor::resolve_subtitle(
            &[
                "/".to_string(),
                "哼哼，一据说是一位带着兜帽又一头白发的神秘女士，“难道不是萨杜诺娃请来刺杀阿尔维斯大".to_string(),
                "公的刺客吗。".to_string(),
                "0".to_string(),
            ],
            &ext_pack,
        );
        ctx.expect(
            matches(&tail_icon_and_extra, &id_long, SubtitleMatchKind::Fuzzy),
            "尾行菱形误认 0 + 中间多字一可成功匹配",
        );

        let two_extras_single_line = subtitle_extractor::resolve_subtitle(
            &["哼哼，一据说是一位带着兜帽又一头白发的神秘女士难道不是萨杜诺娃请来刺杀阿尔维斯大公的刺客吗0".to_string()],
            &ext_pack,
        );
        ctx.expect(
            matches(&two_extras_single_line, &id_long, SubtitleMatchKind::Fuzzy),
            "长句单行内 2 处多字通过 2-diff 容错匹配",
        );

        let extra_and_sub = subtitle_extractor::resolve_subtitle(
            &["哼哼，一据说是一位带着兜帽又一头白发的神秘女土难道不是萨杜诺娃请来刺杀阿尔维斯大公的刺客吗".to_string()],
            &ext_pack,
        );
        ctx.expect(
            matches(&extra_and_sub, &id_long, SubtitleMatchKind::Fuzzy),
            "长句 1 多字 + 1 错字通过 2-diff 容错匹配",
        );

        let speaker_and_tail = subtitle_extractor::resolve_subtitle(
            &[
                "科什金".to_string(),
                "哼哼，据说是一位带着兜帽又一头白发的神秘女士…难道不是萨杜诺娃请来刺杀阿尔维斯大公的刺客吗。".to_string(),
                "0".to_string(),
            ],
            &ext_pack,
        );
        ctx.expect(
            matches(&speaker_and_tail, &id_long, SubtitleMatchKind::Exact),
            "同时剥离首行说话人与末行图标后精确匹配",
        );

        let missing_head2_and_glued_tail = subtitle_extractor::resolve_subtitle(
            &[
                "，据说是一位带着兜帽又一头白发的神秘女士，“难道不是萨杜诺娃请来刺杀阿尔维斯大".to_string(),
                "公的刺客吗。 0".to_string(),
                "0".to_string(),
            ],
            &ext_pack,
        );
        ctx.expect(
            matches(&missing_head2_and_glued_tail, &id_long, SubtitleMatchKind::Fuzzy),
            "缺开头 2 字 + 句末粘连 0 通过 4-gram 片段哈希成功命中",
        );

        let heavy_ocr_noise = subtitle_extractor::resolve_subtitle(
            &["据说是一位带看兜帽又一头白发的神密女士难道不是萨杜诺娃请来刺杀阿尔维斯大公的刺客".to_string()],
            &ext_pack,
        );
        ctx.expect(
            matches(&heavy_ocr_noise, &id_long, SubtitleMatchKind::Fuzzy),
            "长句多处漏字+错字通过 4-gram 片段哈希稳定命中",
        );

        let with_uid_and_buttons = subtitle_extractor::resolve_subtitle(
            &[
                "自动".to_string(),
                "科什金".to_string(),
                "「熔炉石窖」老板".to_string(),
                "哼哼，据说是一位带着兜帽又一头白发的神秘女士…难道不是萨杜诺娃请来刺杀阿尔维斯大公的刺客吗。".to_string(),
                "X 自动 A 确认".to_string(),
                "UID: 113518100".to_string(),
            ],
            &ext_pack,
        );
        ctx.expect(
            matches(&with_uid_and_buttons, &id_long, SubtitleMatchKind::Exact),
            "自动忽略 UID、自动/确认按钮并剥离说话人+称号后精确匹配",
        );

        let sanitized_only_ui = subtitle_extractor::sanitize_ocr_lines(&[
            "UID: 113518100".to_string(),
            "X 自动".to_string(),
            "A 确认".to_string(),
            "自动 回顾 隐藏".to_string(),
            "LS".to_string(),
        ]);
        ctx.expect(
            sanitized_only_ui.is_empty(),
            "纯 UID 与手柄/键鼠按钮行被全部过滤",
        );
    } else {
        ctx.fail("扩展容错测试准备失败");
    }
}

fn test_ambiguity(ctx: &mut TestContext, workspace: &Path) {
    section("歧义拒绝");
    let dup = "重复签名用于歧义测试";
    match make_fixture("ambiguous-exact", workspace, &[("amb-a", dup), ("amb-b", dup)]) {
        Ok(pack) => {
            let res = subtitle_extractor::resolve_subtitle(&[dup.to_string()], &pack);
            let expected: BTreeSet<String> = [
                text_normalizer::digest("amb-a"),
                text_normalizer::digest("amb-b"),
            ]
            .into_iter()
            .collect();
            ctx.equal(
                res,
                SubtitleResolution::Ambiguous(expected),
                "同一摘要映射多个身份时静音",
            );
        }
        Err(err) => ctx.fail(&format!("歧义测试准备失败：{err}")),
    }

    match make_fixture(
        "ambiguous-fuzzy",
        workspace,
        &[
            ("fuzzy-a", "天地玄黄宇宙洪荒甲"),
            ("fuzzy-b", "天地玄黄宇宙洪荒乙"),
        ],
    ) {
        Ok(pack) => {
            let res = subtitle_extractor::resolve_subtitle(
                &["天地玄黄宇宙洪荒丙".to_string()],
                &pack,
            );
            let expected: BTreeSet<String> = [
                text_normalizer::digest("fuzzy-a"),
                text_normalizer::digest("fuzzy-b"),
            ]
            .into_iter()
            .collect();
            ctx.equal(
                res,
                SubtitleResolution::Ambiguous(expected),
                "两个容错候选冲突时静音",
            );
        }
        Err(err) => ctx.fail(&format!("容错歧义测试准备失败：{err}")),
    }
}

fn test_speaker_and_exact_priority(ctx: &mut TestContext, workspace: &Path) {
    section("说话人前缀 / 独立首行 / 精确优先");
    let body = "这是一句测试对白内容";
    if let Ok(pack) = make_fixture("speaker", workspace, &[("speaker", body)]) {
        let id = text_normalizer::digest("speaker");
        let colon =
            subtitle_extractor::resolve_subtitle(&["向导：这是一句测试对白内容".to_string()], &pack);
        ctx.expect(
            matches(&colon, &id, SubtitleMatchKind::Exact),
            "冒号前说话人被剥离",
        );

        let semi =
            subtitle_extractor::resolve_subtitle(&["向导;这是一句测试对白内容".to_string()], &pack);
        ctx.expect(
            matches(&semi, &id, SubtitleMatchKind::Exact),
            "半角分号前说话人被剥离",
        );

        let rep = subtitle_extractor::resolve_subtitle(
            &["向导； 向导：这是一句测试对白内容".to_string()],
            &pack,
        );
        ctx.expect(
            matches(&rep, &id, SubtitleMatchKind::Exact),
            "重复说话人前缀只多剥离一次",
        );

        let sep = subtitle_extractor::resolve_subtitle(
            &["向导".to_string(), body.to_string()],
            &pack,
        );
        ctx.expect(
            matches(&sep, &id, SubtitleMatchKind::Exact),
            "独立首行说话人被剥离",
        );

        let candidates =
            subtitle_extractor::candidates_from_lines(&["向导".to_string(), body.to_string()]);
        let lengths: Vec<usize> = candidates
            .iter()
            .map(|c| text_normalizer::scalar_count(&c.normalized))
            .collect();
        let mut sorted = lengths.clone();
        sorted.sort_by(|a, b| b.cmp(a));
        ctx.expect(lengths == sorted, "候选按最长正文优先排序");
    } else {
        ctx.fail("说话人测试准备失败");
    }

    if let Ok(short_pack) =
        make_fixture("speaker-short", workspace, &[("short-reply", "怎么了？")])
    {
        let res = subtitle_extractor::resolve_subtitle(
            &["斯露德殿下".to_string(), "怎么了？".to_string()],
            &short_pack,
        );
        ctx.expect(
            matches(
                &res,
                &text_normalizer::digest("short-reply"),
                SubtitleMatchKind::Exact,
            ),
            "独立首行说话人长于短台词时仍可剥离并匹配",
        );
    } else {
        ctx.fail("短台词说话人测试准备失败");
    }

    if let Ok(prio_pack) = make_fixture(
        "priority",
        workspace,
        &[
            ("clean", "天地玄黄宇宙洪荒"),
            ("near", "天地玄黄宇宙洪宇"),
        ],
    ) {
        let exact =
            subtitle_extractor::resolve_subtitle(&["天地玄黄宇宙洪荒".to_string()], &prio_pack);
        ctx.expect(
            matches(
                &exact,
                &text_normalizer::digest("clean"),
                SubtitleMatchKind::Exact,
            ),
            "干净精确匹配压过同长度容错候选",
        );
    } else {
        ctx.fail("精确优先测试准备失败");
    }
}

fn test_cursor_window_matching(ctx: &mut TestContext, workspace: &Path) {
    section("剧情顺序推断 / 局部窗口优先与消歧 / 全局兜底");

    ctx.equal(
        infer_order_from_file("audio/0279.mp3"),
        Some(279),
        "从四位数字文件名推断序号 0279.mp3 -> 279",
    );
    ctx.equal(
        infer_order_from_file("Genshin/packs/TEST/audio/0012_ab34.mp3"),
        Some(12),
        "从带前缀数字的文件名推断序号 0012_ab34.mp3 -> 12",
    );
    ctx.equal(
        infer_order_from_file("audio/no_digits_here.mp3"),
        None,
        "无前导数字的文件名返回 None",
    );

    // 1. 精确重复句在无锚点时保持歧义，有锚点时按窗口消歧且需 2 帧确认
    if let Ok(dup_pack) = make_ordered_fixture(
        "cursor-dup",
        workspace,
        &[
            ("dup-early", "0616.mp3", "看来这里藏着不少秘密呢"),
            ("dup-late", "1105.mp3", "看来这里藏着不少秘密呢"),
        ],
    ) {
        let early_id = text_normalizer::digest("dup-early");
        let late_id = text_normalizer::digest("dup-late");
        let lines = vec!["看来这里藏着不少秘密呢".to_string()];

        let without_cursor =
            subtitle_extractor::resolve_subtitle_with_cursor(&lines, &dup_pack, None);
        ctx.expect(
            matches!(without_cursor, SubtitleResolution::Ambiguous(ref s) if s.len() == 2),
            "无锚点时同文本双条目仍按歧义静音",
        );

        let near_early =
            subtitle_extractor::resolve_subtitle_with_cursor(&lines, &dup_pack, Some(615));
        ctx.expect(
            matches!(
                &near_early,
                SubtitleResolution::Matched(m)
                    if m.entry_id == early_id
                        && m.kind == SubtitleMatchKind::Exact
                        && m.used_local_window
                        && m.required_confirm_frames() == 2
            ),
            "锚点在 #0615 时优先命中 #0616（标记窗口消歧并维持 2 帧确认）",
        );

        let near_late =
            subtitle_extractor::resolve_subtitle_with_cursor(&lines, &dup_pack, Some(1100));
        ctx.expect(
            matches!(
                &near_late,
                SubtitleResolution::Matched(m)
                    if m.entry_id == late_id
                        && m.kind == SubtitleMatchKind::Exact
                        && m.used_local_window
            ),
            "锚点在 #1100 时优先命中 #1105",
        );
    } else {
        ctx.fail("锚点消歧测试准备失败");
    }

    // 2. 全局精确匹配权重大于局部窗口容错（防止跳转被附近相似句劫持）
    if let Ok(jump_pack) = make_ordered_fixture(
        "cursor-exact-over-local",
        workspace,
        &[
            ("near-similar", "0282.mp3", "既然如此人类和她的漂浮随从报上名来"),
            ("far-exact", "0900.mp3", "既然如此人类和她的漂浮随从报上名吧"),
        ],
    ) {
        let far_id = text_normalizer::digest("far-exact");
        let res = subtitle_extractor::resolve_subtitle_with_cursor(
            &["既然如此，人类，和她的漂浮随从，报上名吧。".to_string()],
            &jump_pack,
            Some(280),
        );
        ctx.expect(
            matches!(
                &res,
                SubtitleResolution::Matched(m)
                    if m.entry_id == far_id
                        && m.kind == SubtitleMatchKind::Exact
                        && !m.used_local_window
                        && m.required_confirm_frames() == 1
            ),
            "全局精确匹配压过局部窗口内的 1 字相似台词且允许 1 帧秒播",
        );
    } else {
        ctx.fail("全局精确权威测试准备失败");
    }

    // 3. 局部窗口放宽容错：短句 1 错字 + 重度噪声 4-gram Dice ~0.44 + 跨章全局兜底
    if let Ok(local_pack) = make_ordered_fixture(
        "cursor-local-relaxed",
        workspace,
        &[
            ("short-near", "0280.mp3", "快跟我过来吧"),
            (
                "noisy-near",
                "0285.mp3",
                "哼哼据说是一位带着兜帽又一头白发的神秘女士难道不是萨杜诺娃请来刺杀大公的刺客吗",
            ),
            ("far-fallback", "1500.mp3", "山谷深处回荡着古老的石箱歌谣"),
        ],
    ) {
        let short_id = text_normalizer::digest("short-near");
        let noisy_id = text_normalizer::digest("noisy-near");
        let far_id = text_normalizer::digest("far-fallback");

        // 6 字短句多出 1 处 OCR 杂字（7 字候选）：全局严格模式要求 >=8 字才做删除（拒绝），
        // 局部窗口允许 >=5 字删除回退查精确哈希（命中且需 2 帧确认）
        let short_ocr = vec!["快跟我过来了吧".to_string()];
        let short_global =
            subtitle_extractor::resolve_subtitle_with_cursor(&short_ocr, &local_pack, None);
        ctx.equal(
            short_global,
            SubtitleResolution::NoMatch,
            "6 字短句多 1 杂字在无锚点全局模式下拒绝防误播",
        );
        let short_local =
            subtitle_extractor::resolve_subtitle_with_cursor(&short_ocr, &local_pack, Some(278));
        ctx.expect(
            matches!(
                &short_local,
                SubtitleResolution::Matched(m)
                    if m.entry_id == short_id
                        && m.kind == SubtitleMatchKind::Fuzzy
                        && m.used_local_window
                        && m.required_confirm_frames() == 2
            ),
            "6 字短句多 1 杂字在局部窗口内放宽命中且需 2 帧确认",
        );

        // 重度 OCR 噪声（5 处离散错字导致 4-gram Dice = 16/36 ≈ 0.444，落入 [0.40, 0.52)）：
        // 全局严格模式拒绝，局部窗口 [-5, +25] 放宽阈值命中
        let heavy_ocr = vec![
            "哼哼据说是二位带着兜冒又一头白发的伸秘女士难道木是萨杜诺娃请莱刺杀大公的刺客吗"
                .to_string(),
        ];
        let heavy_global =
            subtitle_extractor::resolve_subtitle_with_cursor(&heavy_ocr, &local_pack, None);
        ctx.equal(
            heavy_global,
            SubtitleResolution::NoMatch,
            "重度 OCR 噪声（Dice ~0.44）在全局严格模式下拒绝",
        );
        let heavy_local =
            subtitle_extractor::resolve_subtitle_with_cursor(&heavy_ocr, &local_pack, Some(280));
        ctx.expect(
            matches!(
                &heavy_local,
                SubtitleResolution::Matched(m)
                    if m.entry_id == noisy_id
                        && m.kind == SubtitleMatchKind::Fuzzy
                        && m.used_local_window
                        && m.required_confirm_frames() == 2
            ),
            "重度 OCR 噪声在局部窗口 [-5, +25] 内通过放宽 4-gram 阈值命中",
        );

        // 跨章大幅跳转：锚点 #0280，台词在 #1500（1 错字 >= 8 字）-> 局部未命中后自动回退全局严格匹配
        let jump_ocr = vec!["山谷深处回荡着古老的石箱歌瑶".to_string()];
        let jump_res =
            subtitle_extractor::resolve_subtitle_with_cursor(&jump_ocr, &local_pack, Some(280));
        ctx.expect(
            matches!(
                &jump_res,
                SubtitleResolution::Matched(m)
                    if m.entry_id == far_id
                        && m.kind == SubtitleMatchKind::Fuzzy
                        && !m.used_local_window
            ),
            "跨章大幅跳转时自动回退到全局严格容错匹配",
        );
    } else {
        ctx.fail("局部窗口放宽与回退测试准备失败");
    }
}

fn test_voice_gate(ctx: &mut TestContext) {
    section("2 帧确认 / 一句一次 / 新句打断 / 3 次缺失重置重播");
    let mut gate = VoiceGate::new();
    ctx.equal(gate.consume(Some("A")), VoiceGateAction::None, "第一帧只作候选");
    ctx.equal(
        gate.consume(Some("A")),
        VoiceGateAction::Started("A".to_string()),
        "连续 2 帧启动",
    );
    ctx.equal(
        gate.consume(Some("A")),
        VoiceGateAction::None,
        "同一句保持时不重复播放",
    );

    ctx.equal(gate.consume(None), VoiceGateAction::None, "1 次缺失被忽略");
    ctx.equal(
        gate.consume(Some("A")),
        VoiceGateAction::None,
        "缺失后同句第一帧",
    );
    ctx.equal(
        gate.consume(Some("A")),
        VoiceGateAction::None,
        "短缺失后同句不重播",
    );
    ctx.equal(gate.held_entry_id(), Some("A"), "短缺失期间保持当前句");

    ctx.equal(gate.consume(Some("B")), VoiceGateAction::None, "新句第一帧");
    ctx.equal(
        gate.consume(Some("B")),
        VoiceGateAction::Interrupted("B".to_string()),
        "稳定新句打断旧语音",
    );
    ctx.equal(
        gate.consume(Some("B")),
        VoiceGateAction::None,
        "新句保持也不重复",
    );

    ctx.equal(gate.consume(None), VoiceGateAction::None, "缺失 1");
    ctx.equal(gate.consume(None), VoiceGateAction::None, "缺失 2");
    ctx.equal(
        gate.consume(Some("B")),
        VoiceGateAction::None,
        "缺失后同句重新计数",
    );
    ctx.equal(
        gate.consume(Some("B")),
        VoiceGateAction::None,
        "短缺失不重播",
    );
    ctx.equal(gate.held_entry_id(), Some("B"), "两次缺失仍保持");

    ctx.equal(gate.consume(None), VoiceGateAction::None, "缺失 1");
    ctx.equal(gate.consume(None), VoiceGateAction::None, "缺失 2");
    ctx.equal(
        gate.consume(None),
        VoiceGateAction::StoppedAfterMisses,
        "连续 3 次缺失停止重置",
    );
    ctx.equal(gate.held_entry_id(), None, "连续缺失后 held 清空");

    ctx.equal(
        gate.consume(Some("B")),
        VoiceGateAction::None,
        "重新出现第一帧",
    );
    ctx.equal(
        gate.consume(Some("B")),
        VoiceGateAction::Started("B".to_string()),
        "重新稳定后可再次播放同一句",
    );

    gate.reset();
    ctx.equal(
        gate.consume(Some("A")),
        VoiceGateAction::None,
        "用户重置后第一帧",
    );
    ctx.equal(
        gate.consume(Some("A")),
        VoiceGateAction::Started("A".to_string()),
        "用户重置后可重新开始",
    );

    ctx.equal(gate.consume(None), VoiceGateAction::None, "噪音前缺失 1");
    ctx.equal(gate.consume(None), VoiceGateAction::None, "噪音前缺失 2");
    ctx.equal(
        gate.consume(Some("X")),
        VoiceGateAction::StoppedAfterMisses,
        "单帧未确认候选不会续命已缺失的旧句",
    );
    ctx.equal(gate.held_entry_id(), None, "旧句被正确清空");
    ctx.equal(
        gate.consume(Some("X")),
        VoiceGateAction::Started("X".to_string()),
        "若新句随后连续第 2 帧确认则正常启动",
    );

    let mut instant_gate = VoiceGate::with_miss_limit(6);
    ctx.equal(
        instant_gate.consume_with_confirm(Some("EXACT_LONG"), 1),
        VoiceGateAction::Started("EXACT_LONG".to_string()),
        "精确长句支持 1 帧直接秒播",
    );
    ctx.equal(
        instant_gate.consume_with_confirm(Some("EXACT_LONG"), 1),
        VoiceGateAction::None,
        "秒播后同句保持不重复播放",
    );
}

fn test_geometry(ctx: &mut TestContext) {
    section("aspect-fit 归一化框选");
    let fit = crop_geometry::aspect_fit_rect(1000.0, 1000.0, 800.0, 600.0);
    ctx.expect((fit.x - 100.0).abs() < 0.001, "方形图在宽视图中居中（x）");
    ctx.expect(fit.y.abs() < 0.001, "方形图在宽视图中居中（y）");
    ctx.expect((fit.width - 600.0).abs() < 0.001, "方形图 aspect-fit 宽度");

    let norm = crop_geometry::normalized_selection(
        RectF {
            x: 400.0,
            y: 300.0,
            width: 300.0,
            height: 300.0,
        },
        1000.0,
        1000.0,
        800.0,
        600.0,
    );
    ctx.expect(norm.is_some(), "有效框选可归一化");
    if let Some(n) = norm {
        ctx.expect((n.x - 0.5).abs() < 0.0001, "黑边不计入 x");
        ctx.expect((n.y - 0.5).abs() < 0.0001, "黑边不计入 y");
        ctx.expect((n.width - 0.5).abs() < 0.0001, "宽度归一化");
        ctx.expect((n.height - 0.5).abs() < 0.0001, "高度归一化");
        let crop = crop_geometry::pixel_crop_rect(n, 1000, 1000);
        ctx.equal(
            crop,
            Some(PixelRect {
                x: 500,
                y: 500,
                width: 500,
                height: 500,
            }),
            "像素裁剪坐标一致",
        );
    }

    let wide_fit = crop_geometry::aspect_fit_rect(1600.0, 900.0, 800.0, 600.0);
    ctx.expect((wide_fit.y - 75.0).abs() < 0.001, "宽图在视图中垂直居中");
    let wide_norm = crop_geometry::normalized_selection(
        RectF {
            x: 400.0,
            y: 75.0,
            width: 400.0,
            height: 225.0,
        },
        1600.0,
        900.0,
        800.0,
        600.0,
    );
    ctx.equal(
        wide_norm,
        Some(NormalizedRect::new(0.5, 0.0, 0.5, 0.5)),
        "非方形图归一化",
    );

    let letterbox_only = crop_geometry::normalized_selection(
        RectF {
            x: 0.0,
            y: 0.0,
            width: 50.0,
            height: 50.0,
        },
        1000.0,
        1000.0,
        800.0,
        600.0,
    );
    ctx.equal(letterbox_only, None, "仅黑边区域不能形成框选");

    let edge = NormalizedRect::new(0.9999999999999999, 0.9999999999999999, 1e-16, 1e-16);
    if let Some(c) = crop_geometry::pixel_crop_rect(edge, 1000, 500) {
        ctx.expect(
            c.x + c.width <= 1000 && c.y + c.height <= 500,
            "极端贴边选区裁剪坐标不越出图像边界",
        );
    } else {
        ctx.expect(true, "极端极小贴边选区可安全返回 None");
    }

    let nan_rect = NormalizedRect::new(f64::NAN, f64::INFINITY, f64::NAN, -1.0);
    ctx.equal(
        nan_rect,
        NormalizedRect::new(0.0, 0.0, 0.0, 0.0),
        "非有限浮点输入被安全归零",
    );

    let auto_box = SubtitlePreset::GenshinAuto.normalized_rect(1920, 1080);
    ctx.expect(
        auto_box
            .map(|r| {
                r.is_usable(0.01)
                    && r.x + r.width <= 0.865
                    && r.y <= 0.795
                    && r.y + r.height <= 0.945
            })
            .unwrap_or(false),
        "统一自动字幕预设同时覆盖 PC 键鼠与无称号手柄正文并避开 UID/按钮",
    );
}

fn test_ocr_grouping(ctx: &mut TestContext) {
    section("OCR 行排序与同行合并");
    let items = vec![
        OcrRawItem {
            text: "右".to_string(),
            confidence: 0.9,
            bbox: OcrBox {
                x: 0.8,
                y: 0.4992,
                width: 0.1,
                height: 0.02,
            },
        },
        OcrRawItem {
            text: "中".to_string(),
            confidence: 0.95,
            bbox: OcrBox {
                x: 0.5,
                y: 0.5000,
                width: 0.1,
                height: 0.02,
            },
        },
        OcrRawItem {
            text: "左".to_string(),
            confidence: 0.85,
            bbox: OcrBox {
                x: 0.2,
                y: 0.5008,
                width: 0.1,
                height: 0.02,
            },
        },
        OcrRawItem {
            text: "第二行".to_string(),
            confidence: 0.9,
            bbox: OcrBox {
                x: 0.2,
                y: 0.76,
                width: 0.3,
                height: 0.04,
            },
        },
    ];
    let lines = group_ocr_lines(items);
    ctx.equal(lines.len(), 2, "同高碎片合并为一行，下方文本分为第二行");
    ctx.equal(
        lines.first().map(|l| l.text.as_str()),
        Some("左 中 右"),
        "同行按从左到右拼接",
    );
    ctx.equal(
        lines.last().map(|l| l.text.as_str()),
        Some("第二行"),
        "多行按从上到下排序",
    );
}

fn test_validation(ctx: &mut TestContext, workspace: &Path) {
    section("提取包格式 / 文件存在 / 路径越界 / 符号链接");
    match make_fixture("validation-good", workspace, &[("good", "一句有效测试内容")]) {
        Ok(pack) => {
            ctx.equal(pack.entries.len(), 1, "有效条目计数");
            ctx.equal(pack.signature_count(), 1, "有效签名计数");
        }
        Err(err) => ctx.fail(&format!("有效包准备失败：{err}")),
    }

    let escape_root = workspace.join("validation-escape");
    let _ = fs::create_dir_all(&escape_root);
    let _ = write_index(
        &escape_root,
        vec![make_entry("escape", "../escape.mp3", &["越界测试内容"])],
    );
    ctx.expect(
        pack_loader::load_voice_pack(&escape_root).is_err(),
        "../ 路径越界被拒绝",
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let sym_root = workspace.join("validation-symlink");
        let outside = workspace.join("outside-target.mp3");
        let _ = fs::create_dir_all(&sym_root);
        let _ = fs::write(&outside, b"ID3");
        let _ = symlink(&outside, sym_root.join("link.mp3"));
        let _ = write_index(
            &sym_root,
            vec![make_entry("link", "link.mp3", &["符号链接测试内容"])],
        );
        ctx.expect(
            pack_loader::load_voice_pack(&sym_root).is_err(),
            "指向提取包外部的符号链接被拒绝",
        );

        let idx_sym_root = workspace.join("validation-index-symlink");
        let outside_idx = workspace.join("outside-player-index.json");
        let _ = fs::create_dir_all(&idx_sym_root);
        let _ = fs::write(&outside_idx, br#"{"version":1,"entries":[]}"#);
        let _ = symlink(&outside_idx, idx_sym_root.join("player-index.json"));
        ctx.expect(
            pack_loader::load_voice_pack(&idx_sym_root).is_err(),
            "player-index.json 指向包外符号链接被拒绝",
        );
    }

    let missing_root = workspace.join("validation-missing");
    let _ = fs::create_dir_all(&missing_root);
    let _ = write_index(
        &missing_root,
        vec![make_entry("missing", "not-there.mp3", &["缺失文件测试内容"])],
    );
    ctx.expect(
        pack_loader::load_voice_pack(&missing_root).is_err(),
        "引用文件不存在被拒绝",
    );

    let bad_id_root = workspace.join("validation-badid");
    let _ = fs::create_dir_all(&bad_id_root);
    let _ = write_index(
        &bad_id_root,
        vec![VoiceEntry {
            id: "ABC".to_string(),
            file: "Genshin/packs/TEST/audio/x.mp3".to_string(),
            order: None,
            video_time_sec: None,
            signatures: vec![text_normalizer::make_signature("错误 ID 测试内容")],
        }],
    );
    ctx.expect(
        pack_loader::load_voice_pack(&bad_id_root).is_err(),
        "非法 id 被拒绝",
    );

    let wrong_ver = workspace.join("validation-version");
    let _ = fs::create_dir_all(&wrong_ver);
    let _ = fs::write(
        wrong_ver.join("player-index.json"),
        br#"{"version":3,"entries":[]}"#,
    );
    ctx.expect(
        pack_loader::load_voice_pack(&wrong_ver).is_err(),
        "不支持的 version 被拒绝",
    );

    let zero_root = workspace.join("validation-zero-length");
    let _ = fs::create_dir_all(&zero_root);
    let _ = fs::write(zero_root.join("zero.mp3"), b"ID3");
    let _ = write_index(
        &zero_root,
        vec![VoiceEntry {
            id: text_normalizer::digest("zero"),
            file: "zero.mp3".to_string(),
            order: None,
            video_time_sec: None,
            signatures: vec![VoiceSignature {
                digest: text_normalizer::digest_normalized(""),
                length: 0,
                deletions: Vec::new(),
                ngrams: Vec::new(),
            }],
        }],
    );
    ctx.expect(
        pack_loader::load_voice_pack(&zero_root).is_err(),
        "length 为 0 的空签名被拒绝",
    );
}

fn test_paths_logger_and_models(ctx: &mut TestContext, workspace: &Path) {
    section("10. 启动目录、日志格式与可选 OCR 模型清单元数据");

    let mac_bundle_exe = Path::new("/Applications/提瓦特伴音.app/Contents/MacOS/teyvat-dub");
    ctx.equal(
        app_paths::launch_dir_from_exe(mac_bundle_exe),
        Some(PathBuf::from("/Applications")),
        "macOS .app 包启动目录定位到 .app 所在父目录",
    );

    let bare_exe = Path::new("/tmp/teyvat-portable/teyvat-dub");
    ctx.equal(
        app_paths::launch_dir_from_exe(bare_exe),
        Some(PathBuf::from("/tmp/teyvat-portable")),
        "普通可执行文件启动目录定位到程序所在目录",
    );

    let date_str = logger::format_local_date(SystemTime::now());
    ctx.expect(
        date_str.len() == 10 && &date_str[4..5] == "-" && &date_str[7..8] == "-",
        "日志本地日期格式符合 YYYY-MM-DD",
    );
    let ts_str = logger::format_local_timestamp(SystemTime::now());
    ctx.expect(
        ts_str.len() == 23 && &ts_str[10..11] == " " && &ts_str[19..20] == ".",
        "日志本地时间戳格式符合 YYYY-MM-DD HH:MM:SS.mmm",
    );

    ctx.expect(ALL_MODELS.len() >= 4, "至少提供 4 个可选 OCR 模型选项");
    for spec in ALL_MODELS {
        ctx.expect(
            !spec.name.is_empty() && !spec.summary.is_empty() && !spec.detail.is_empty(),
            &format!("模型 {} 包含完整名称与中文说明", spec.id.as_str()),
        );
        if spec.id.is_external() {
            ctx.expect(
                spec.files.len() == 3,
                &format!("外置模型 {} 定义 det/rec/dict 三个文件", spec.id.as_str()),
            );
            let all_valid = spec.files.iter().all(|f| {
                f.url.starts_with("https://")
                    && f.expected_bytes > 0
                    && f.sha256.len() == 64
                    && f.sha256.bytes().all(|b| b.is_ascii_hexdigit())
            });
            ctx.expect(
                all_valid,
                &format!("外置模型 {} 的下载源与 SHA-256 校验元数据合法", spec.id.as_str()),
            );
        }
    }

    let models_root = workspace.join("models");
    let _ = fs::create_dir_all(&models_root);
    ctx.expect(
        ocr_engine::is_model_installed(&models_root, OcrModelId::SystemNative),
        "系统原生 OCR 默认始终处于已安装状态",
    );
    ctx.expect(
        !ocr_engine::is_model_installed(&models_root, OcrModelId::PpOcrV5Mobile),
        "未下载的 PP-OCRv5 Mobile 正确识别为未安装",
    );

    // Simulate installed model files and verify config persistence round-trip.
    let v5_dir = ocr_engine::model_dir(&models_root, OcrModelId::PpOcrV5Mobile);
    let _ = fs::create_dir_all(&v5_dir);
    let _ = fs::write(v5_dir.join("det.onnx"), b"stub");
    let _ = fs::write(v5_dir.join("rec.onnx"), b"stub");
    let _ = fs::write(v5_dir.join("dict.txt"), b"stub");
    ctx.expect(
        ocr_engine::is_model_installed(&models_root, OcrModelId::PpOcrV5Mobile),
        "模型目录齐全时正确识别为已下载",
    );
    ocr_engine::save_selection(&models_root, OcrModelId::PpOcrV5Mobile);
    ctx.equal(
        ocr_engine::load_saved_selection(&models_root),
        OcrModelId::PpOcrV5Mobile,
        "已选模型持久化配置可正确恢复",
    );

    // Deleting model should clean directory and fallback config to SystemNative.
    ctx.expect(
        ocr_engine::delete_model(&models_root, OcrModelId::PpOcrV5Mobile).is_ok(),
        "删除本地外置模型成功",
    );
    ctx.equal(
        ocr_engine::load_saved_selection(&models_root),
        OcrModelId::SystemNative,
        "已选模型被删除后自动回退到系统原生 OCR",
    );
}

fn test_bilibili_live_core(ctx: &mut TestContext, workspace: &Path) {
    section("11. B 站链接解析、时间轴格式、字幕解析与滑窗增量合并");

    ctx.equal(
        bilibili_live::parse_bili_input("BV1UDyCzAEY8", 1),
        Ok((
            "https://www.bilibili.com/video/BV1UDyCzAEY8/".to_string(),
            1,
            0.0,
        )),
        "纯 BV 号解析为标准视频链接",
    );
    ctx.equal(
        bilibili_live::parse_bili_input(
            "https://www.bilibili.com/video/BV1UDyCzAEY8/?p=2&t=1485",
            1,
        ),
        Ok((
            "https://www.bilibili.com/video/BV1UDyCzAEY8/?p=2".to_string(),
            2,
            1485.0,
        )),
        "带 ?p=2&t=1485 的链接正确提取分 P 与起点秒数",
    );
    ctx.equal(
        bilibili_live::parse_time_input("24:45"),
        Some(1485.0),
        "MM:SS 格式解析为秒数",
    );
    ctx.equal(
        bilibili_live::parse_time_input("01:02:03"),
        Some(3723.0),
        "HH:MM:SS 格式解析为秒数",
    );
    ctx.equal(
        bilibili_live::parse_time_input("24m45s"),
        Some(1485.0),
        "24m45s 格式解析为秒数",
    );
    ctx.equal(
        bilibili_live::format_time_hms(1485.0),
        "00:24:45".to_string(),
        "秒数格式化为 HH:MM:SS",
    );

    let sample_vtt = "\
WEBVTT

00:00:10.500 --> 00:00:14.200
派蒙：我们快去看看吧！

00:00:15.000 --> 00:00:19.500
前面好像有亮晶晶的东西。
";
    let cues = bilibili_live::parse_vtt_or_srt(sample_vtt);
    ctx.equal(cues.len(), 2, "WebVTT 解析出 2 条字幕事件");

    let mut ranges = Vec::new();
    bilibili_live::merge_range(&mut ranges, 0.0, 60.0);
    bilibili_live::merge_range(&mut ranges, 60.0, 120.0);
    ctx.equal(ranges.len(), 1, "相邻已解析区间自动合并");
    ctx.equal(
        bilibili_live::buffered_until_from(&ranges, 10.0),
        120.0,
        "连续缓冲前沿计算正确",
    );
    ctx.equal(
        bilibili_live::pick_next_unparsed_window(&ranges, 10.0, 500.0, 180.0, 60.0),
        Some((120.0, 180.0)),
        "滑窗自动挑选下一段未解析窗口 [120, 180]",
    );
    ctx.equal(
        bilibili_live::pick_next_unparsed_window(&ranges, 10.0, 500.0, 100.0, 60.0),
        None,
        "已达到超前缓冲上限时暂停新窗口",
    );

    let live_root = workspace.join("live-merge-pack");
    let _ = fs::create_dir_all(live_root.join("audio"));
    let p1 = live_root.join("audio/0001.mp3");
    let p2 = live_root.join("audio/0002.mp3");
    let _ = fs::write(&p1, b"ID3");
    let _ = fs::write(&p2, b"ID3");

    let base = VoicePack::new(live_root.clone(), Vec::new());
    let merged = base.with_merged_entries(vec![
        crate::core::pack_model::LoadedVoiceEntry {
            id: text_normalizer::digest("live-1"),
            file: "audio/0001.mp3".to_string(),
            path: p1,
            order: Some(1),
            video_time_sec: Some(10.5),
            signatures: vec![text_normalizer::make_signature("我们快去看看吧！")],
        },
        crate::core::pack_model::LoadedVoiceEntry {
            id: text_normalizer::digest("live-2"),
            file: "audio/0002.mp3".to_string(),
            path: p2,
            order: Some(2),
            video_time_sec: Some(15.0),
            signatures: vec![text_normalizer::make_signature("前面好像有亮晶晶的东西。")],
        },
    ]);
    ctx.equal(merged.entries.len(), 2, "增量合并生成含 2 个条目的实时语音包");
    let res = subtitle_extractor::resolve_subtitle(&["我们快去看看吧".to_string()], &merged);
    ctx.expect(
        matches!(res, SubtitleResolution::Matched(_)),
        "实时合并后的语音包可立即精确匹配字幕",
    );

    // Export cache as standalone pack and verify loadability
    let idx_bytes = serde_json::to_vec_pretty(&merged.to_player_index()).unwrap();
    let _ = fs::write(live_root.join("player-index.json"), idx_bytes);
    let export_dir = workspace.join("exported-standalone-pack");
    ctx.equal(
        bilibili_live::export_cache_as_pack(&live_root, &export_dir),
        Ok(2),
        "实时缓存可一键导出为 2 条目的独立本地语音包",
    );
    ctx.expect(
        pack_loader::load_voice_pack(&export_dir)
            .map(|p| p.entries.len() == 2)
            .unwrap_or(false),
        "导出的独立本地语音包通过完整 pack_loader 校验",
    );

    // Config persistence & recent history round-trip
    let cfg_dir = workspace.join("cfg-test");
    let _ = fs::create_dir_all(&cfg_dir);
    let mut cfg = AppConfig::default();
    cfg.source_mode = SavedSourceMode::BilibiliLive;
    cfg.volume = 1.45;
    cfg.push_recent_pack("/tmp/pack-a");
    cfg.upsert_recent_bili(RecentBiliItem {
        bvid: "BV1UDyCzAEY8".to_string(),
        url: "https://www.bilibili.com/video/BV1UDyCzAEY8/".to_string(),
        page: 1,
        title: "测试视频".to_string(),
        last_sec: 1485.0,
    });
    cfg.update_bili_resume_sec("BV1UDyCzAEY8", 1, 1520.0);
    app_config::save_to(&cfg_dir, &cfg);
    let loaded_cfg = app_config::load_from(&cfg_dir);
    ctx.equal(loaded_cfg.source_mode, SavedSourceMode::BilibiliLive, "配置记住配音来源模式");
    ctx.equal(loaded_cfg.last_bili_start_sec, 1520.0, "配置记住 B 站上次续播秒数");
    ctx.equal(loaded_cfg.recent_packs.len(), 1, "配置记住最近本地提取包历史");
    ctx.equal(loaded_cfg.recent_bili.len(), 1, "配置记住最近 B 站历史");

    // Global hotkey edge decoding
    let edges = platform::decode_hotkey_edges(0b0001, 0b0101);
    ctx.equal(
        edges,
        vec![platform::GlobalHotkeyAction::BiliSeekBack],
        "全局快捷键仅在按下上升沿触发对应动作",
    );

    // Silero VAD metadata integrity
    ctx.expect(
        vad_engine::SILERO_VAD_URL.starts_with("https://")
            && vad_engine::SILERO_VAD_SHA256.len() == 64
            && vad_engine::SILERO_VAD_BYTES > 1_000_000,
        "Silero VAD v5 下载源与 SHA-256 校验元数据合法",
    );
}

fn make_fixture(
    name: &str,
    workspace: &Path,
    entries: &[(&str, &str)],
) -> Result<VoicePack, String> {
    let root = workspace.join(name);
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let mut voice_entries = Vec::with_capacity(entries.len());
    for &(seed, text) in entries {
        let id = text_normalizer::digest(seed);
        let relative = format!("Genshin/packs/TEST/audio/{id}.mp3");
        let file_path = join_relative(&root, &relative);
        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&file_path, b"ID3").map_err(|e| e.to_string())?;
        voice_entries.push(VoiceEntry {
            id,
            file: relative,
            order: None,
            video_time_sec: None,
            signatures: vec![text_normalizer::make_signature(text)],
        });
    }
    write_index(&root, voice_entries)?;
    pack_loader::load_voice_pack(&root).map_err(|e| e.to_string())
}

fn make_ordered_fixture(
    name: &str,
    workspace: &Path,
    entries: &[(&str, &str, &str)],
) -> Result<VoicePack, String> {
    let root = workspace.join(name);
    fs::create_dir_all(&root).map_err(|e| e.to_string())?;
    let mut voice_entries = Vec::with_capacity(entries.len());
    for &(seed, filename, text) in entries {
        let id = text_normalizer::digest(seed);
        let relative = format!("Genshin/packs/TEST/audio/{filename}");
        let file_path = join_relative(&root, &relative);
        if let Some(parent) = file_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::write(&file_path, b"ID3").map_err(|e| e.to_string())?;
        voice_entries.push(VoiceEntry {
            id,
            file: relative,
            order: None,
            video_time_sec: None,
            signatures: vec![text_normalizer::make_signature(text)],
        });
    }
    let index = PlayerIndex {
        version: 2,
        entries: voice_entries,
    };
    let data = serde_json::to_vec_pretty(&index).map_err(|e| e.to_string())?;
    fs::write(root.join("player-index.json"), data).map_err(|e| e.to_string())?;
    pack_loader::load_voice_pack(&root).map_err(|e| e.to_string())
}

fn join_relative(root: &Path, relative: &str) -> PathBuf {
    let mut p = root.to_path_buf();
    for seg in relative.split('/') {
        p.push(seg);
    }
    p
}

fn make_entry(seed: &str, file: &str, texts: &[&str]) -> VoiceEntry {
    VoiceEntry {
        id: text_normalizer::digest(seed),
        file: file.to_string(),
        order: None,
        video_time_sec: None,
        signatures: texts
            .iter()
            .map(|t| text_normalizer::make_signature(t))
            .collect(),
    }
}

fn write_index(root: &Path, entries: Vec<VoiceEntry>) -> Result<(), String> {
    let index = PlayerIndex {
        version: 1,
        entries,
    };
    let data = serde_json::to_vec_pretty(&index).map_err(|e| e.to_string())?;
    fs::write(root.join("player-index.json"), data).map_err(|e| e.to_string())
}
