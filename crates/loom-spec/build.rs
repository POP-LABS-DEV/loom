use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=LLAMA_CPP_DIR");
    println!("cargo:rerun-if-changed=csrc/loom_llama.c");
    println!("cargo:rerun-if-changed=csrc/loom_llama.h");
    println!("cargo:rerun-if-changed=csrc/loom_speculative.cpp");
    println!("cargo:rerun-if-changed=csrc/loom_speculative.h");

    let llama_dir = env::var_os("LLAMA_CPP_DIR").map(PathBuf::from).or_else(|| {
        env::var_os("HOME").map(|home| PathBuf::from(home).join("Engineering/llama.cpp"))
    });

    let mut have_llama = false;
    let mut libdir = None;
    if let Some(dir) = llama_dir.as_ref() {
        let llama_h = dir.join("include/llama.h");
        let ggml_h = dir.join("ggml/include/ggml-backend.h");
        if llama_h.is_file() && ggml_h.is_file() {
            have_llama = true;
            println!("cargo:rustc-cfg=loom_have_llama");
            let candidate = dir.join("build/bin");
            if candidate.join("libllama.so").is_file() {
                libdir = Some(candidate);
            }
        }
    }

    let mut build = cc::Build::new();
    build.file("csrc/loom_llama.c").warnings(false);
    if have_llama && let Some(dir) = llama_dir.as_ref() {
        build.include(dir.join("include"));
        build.include(dir.join("ggml/include"));
        build.define("LOOM_HAVE_LLAMA", None);
    }
    build.compile("loom_llama");

    let mut spec = cc::Build::new();
    spec.cpp(true)
        .std("c++17")
        .file("csrc/loom_speculative.cpp")
        .warnings(false)
        .include("csrc");
    if have_llama && let Some(dir) = llama_dir.as_ref() {
        spec.include(dir);
        spec.include(dir.join("include"));
        spec.include(dir.join("ggml/include"));
        spec.include(dir.join("common"));
        spec.include(dir.join("vendor"));
        spec.define("LOOM_HAVE_LLAMA", None);
    }
    spec.compile("loom_speculative");

    if let Some(libdir) = libdir {
        println!("cargo:rustc-link-search=native={}", libdir.display());
        println!("cargo:rustc-link-lib=dylib=llama");
        println!("cargo:rustc-link-lib=dylib=ggml");
        println!("cargo:rustc-link-lib=dylib=ggml-base");
        if libdir.join("libllama-common.so").is_file() {
            println!("cargo:rustc-link-lib=dylib=llama-common");
        }
    }

    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-check-cfg=cfg(loom_have_llama)");
}
