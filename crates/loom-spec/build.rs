use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo:rerun-if-changed=csrc/loom_llama.c");
    println!("cargo:rerun-if-changed=csrc/loom_llama.h");

    let llama_dir = env::var_os("LLAMA_CPP_DIR").map(PathBuf::from).or_else(|| {
        env::var_os("HOME").map(|home| PathBuf::from(home).join("Engineering/llama.cpp"))
    });

    let mut build = cc::Build::new();
    build.file("csrc/loom_llama.c").warnings(false);

    if let Some(dir) = llama_dir.as_ref() {
        let llama_h = dir.join("include/llama.h");
        let ggml_h = dir.join("ggml/include/ggml-backend.h");
        if llama_h.is_file() && ggml_h.is_file() {
            build.include(dir.join("include"));
            build.include(dir.join("ggml/include"));
            build.define("LOOM_HAVE_LLAMA", None);
            println!("cargo:rustc-cfg=loom_have_llama");
            let libdir = dir.join("build/bin");
            if libdir.join("libllama.so").is_file() {
                println!("cargo:rustc-link-search=native={}", libdir.display());
                println!("cargo:rustc-link-lib=dylib=llama");
                println!("cargo:rustc-link-lib=dylib=ggml");
                println!("cargo:rustc-link-lib=dylib=ggml-base");
            }
        }
    }

    build.compile("loom_llama");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-check-cfg=cfg(loom_have_llama)");
}
