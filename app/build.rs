fn main() {
    #[cfg(target_os = "macos")]
    {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            println!("cargo:rerun-if-changed=native/macos_bridge.m");
            cc::Build::new()
                .file("native/macos_bridge.m")
                .flag("-fobjc-arc")
                .flag("-mmacosx-version-min=14.0")
                .compile("macos_bridge");

            for framework in [
                "AppKit",
                "Foundation",
                "CoreGraphics",
                "ScreenCaptureKit",
                "Vision",
            ] {
                println!("cargo:rustc-link-lib=framework={framework}");
            }
        }
    }
}
