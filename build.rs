//! Builds the engine through CMake and links what it produced.
//!
//! No C or C++ is compiled here directly: `src/CMakeLists.txt` owns the instantiation grid, the
//! per-target compiler flags, and the CUDA sibling, and duplicating any of that in Rust would be
//! a second source of truth that drifts. So this drives CMake and consumes its output, which is
//! what makes `cargo build` work against a clean checkout rather than against whatever a previous
//! in-tree build happened to leave behind.
//!
//! One implementation of the C interface is linked, never two. Each names a CMake target and the
//! directory it lands in; all of them answer the same verbs, and the engine and the stand-in even
//! hold the same library name, so choosing between them is a search path rather than a different
//! link line.
//!
//! File: build.rs
//! Author: Ash Vardanian
//! Date: April 29, 2023

use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};

/// Every CMake option this crate sets, so an implementation is the subset it switches on and
/// nothing is left to whatever CMake would otherwise detect on the host.
const KNOWN_OPTIONS: &[&str] = &["USEARCH_BUILD_STUB"];

/// One implementation of the C interface, and what CMake must be told to produce it.
#[derive(Clone, Copy)]
struct Implementation {
    /// The feature that selects it, and the name reported when two are asked for at once.
    feature: &'static str,
    /// The options switched on for it; every other one this crate knows is switched off.
    options: &'static [&'static str],
    /// The target CMake is asked to build.
    target: &'static str,
    /// Where the generator leaves the archive, relative to the build tree; empty names its root.
    directory: &'static str,
    /// The archive's name, without the platform's prefix or extension.
    library: &'static str,
    /// The directories whose contents rebuild it, beside the interface every one of them reads.
    sources: &'static [&'static str],
}

/// The engine, linked as a self-contained archive - what a caller gets by naming nothing.
const ENGINE: Implementation = Implementation {
    feature: "static",
    options: &[],
    target: "usearch_static",
    directory: "",
    library: "usearch_static",
    sources: &["src", "c"],
};

/// The engine with its CUDA backends compiled in.
const ENGINE_CUDA: Implementation = Implementation { feature: "cuda", ..ENGINE };

/// The brute-force stand-in, which answers the same verbs over the standard library alone.
const STUB: Implementation = Implementation {
    feature: "stub",
    options: &["USEARCH_BUILD_STUB"],
    target: "usearch_static_stub",
    directory: "stub",
    library: "usearch_static",
    sources: &["src_stub"],
};

/// Answers the one implementation the features select, refusing a pair rather than choosing.
///
/// Naming none is the engine, which is why `static` is not a feature: Cargo unions features across
/// the whole dependency graph and never subtracts, so a named default could only be turned off by
/// every consumer at once, and a `static` that no code reads would be a name that does nothing.
fn selected() -> Result<Implementation, String> {
    let named: Vec<Implementation> = [(cfg!(feature = "cuda"), ENGINE_CUDA), (cfg!(feature = "stub"), STUB)]
        .into_iter()
        .filter_map(|(enabled, implementation)| enabled.then_some(implementation))
        .collect();

    match named.len() {
        0 => Ok(ENGINE),
        1 => Ok(named[0]),
        _ => Err(format!(
            "the {} features are mutually exclusive, and both were enabled - each is a whole \
             implementation of the C interface, so only one can answer a call. Cargo unions \
             features across the dependency graph, so this usually means a second crate asked \
             for the other one.",
            named.iter().map(|implementation| implementation.feature).collect::<Vec<_>>().join(" and ")
        )),
    }
}

/// The tree a sibling crate reports through its `links` metadata.
fn sibling_source(links: &str) -> Result<String, String> {
    let variable = format!("DEP_{}_SOURCE", links.to_uppercase());
    env::var(&variable).map_err(|_| format!("{variable} is unset: this `{links}` crate predates reporting its tree"))
}

/// Rebuilds when a directory's contents change, recursing because Cargo watches only what it is
/// told and a nested source would otherwise go unnoticed.
fn watch(directory: &Path) {
    println!("cargo:rerun-if-changed={}", directory.display());
    for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
        let path = entry.path();
        match path.is_dir() {
            true => watch(&path),
            false => println!("cargo:rerun-if-changed={}", path.display()),
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    if env::var_os("DOCS_RS").is_some() {
        return Ok(());
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let chosen = selected()?;
    let target_os = env::var("CARGO_CFG_TARGET_OS")?;

    // CMake gives every archive the `lib` prefix, Windows included.
    let archive = match env::var("CARGO_CFG_TARGET_ENV")?.as_str() {
        "msvc" => format!("lib{}.lib", chosen.library),
        _ => format!("lib{}.a", chosen.library),
    };

    // A directory holding `usearch_static` that CMake already built, like the `lib/` of a prefix
    // `cmake --install` filled, skips the build here. Pass the archive's exact directory.
    println!("cargo:rerun-if-env-changed=USEARCH_LIBRARY_DIR");
    match env::var_os("USEARCH_LIBRARY_DIR") {
        Some(directory) => {
            let directory = PathBuf::from(directory);
            println!("cargo:rerun-if-changed={}", directory.join(&archive).display());
            println!("cargo:rustc-link-search=native={}", directory.display());
        }
        None => build_library(&manifest, chosen, &target_os)?,
    }
    // Apple's linker has no `-l:` form, so only MSVC links the archive by its verbatim name, which
    // keeps the `lib` prefix there too.
    match env::var("CARGO_CFG_TARGET_ENV")?.as_str() {
        "msvc" => println!("cargo:rustc-link-lib=static:+verbatim={archive}"),
        _ => println!("cargo:rustc-link-lib=static={}", chosen.library),
    }

    // The archive is C++, so the standard library it was compiled against has to come along; the
    // `numkong` crate emits its own directives for the SIMD kernels.
    match target_os.as_str() {
        "windows" => println!("cargo:rustc-link-lib=bcrypt"), // `BCryptGenRandom` - the NVMe layer's entropy
        "macos" | "ios" => println!("cargo:rustc-link-lib=dylib=c++"),
        // wasi-sdk ships libc++ and libc++abi as archives under its sysroot, in the `noeh` multilib the
        // toolchain file compiles against.
        "wasi" => {
            let sysroot = PathBuf::from(env::var("WASI_SDK_PATH")?).join("share/wasi-sysroot/lib/wasm32-wasip1/noeh");
            println!("cargo:rustc-link-search=native={}", sysroot.display());
            println!("cargo:rustc-link-lib=static=c++");
            println!("cargo:rustc-link-lib=static=c++abi");
        }
        _ => println!("cargo:rustc-link-lib=dylib=stdc++"),
    }

    // The whole tree, so a dependent's CMake adds the checkout Cargo resolved as a subdirectory.
    println!("cargo:source={}", manifest.display());
    Ok(())
}

/// Configures and builds the chosen implementation through CMake, and points the linker at it.
fn build_library(manifest: &Path, chosen: Implementation, target_os: &str) -> Result<(), Box<dyn Error>> {
    let mut engine = cmake::Config::new(manifest);
    // The crate reconfigures on every invocation by default, which on this tree is a fresh ISA
    // probe and submodule walk before a build that has nothing to do.
    // CMake's Debug configuration instruments for sanitizers whose runtimes rustc never links.
    engine
        .profile("RelWithDebInfo")
        .define("USEARCH_INSTALL", "OFF")
        .build_target(chosen.target)
        .always_configure(false);
    for option in KNOWN_OPTIONS {
        let wanted = chosen.options.contains(option);
        engine.define(option, if wanted { "ON" } else { "OFF" });
    }
    // `FetchContent` builds each sibling crate's tree rather than downloading the pinned revision again.
    for (variable, links) in [
        ("FETCHCONTENT_SOURCE_DIR_FORKUNION", "forkunion"),
        ("FETCHCONTENT_SOURCE_DIR_NUMKONG", "numkong"),
        ("FETCHCONTENT_SOURCE_DIR_SMASHTABLE", "smashtable"),
        ("FETCHCONTENT_SOURCE_DIR_STRINGZILLA", "stringzilla"),
    ] {
        engine.define(variable, sibling_source(links)?);
    }

    // A changed list, or an unset one after a set one, must reach the cache, which a skipped
    // configure never rewrites; unset means `CMakeLists.txt`'s default.
    let cache = std::fs::read_to_string(PathBuf::from(env::var("OUT_DIR")?).join("build/CMakeCache.txt"));
    let mut matches_cache = true;
    for (list, default) in [
        ("USEARCH_DENSE_DTYPES", "bf16;u1x8;i8;e4m3"),
        ("USEARCH_SHAPES_METRICS", ""),
        ("USEARCH_SHAPES_DTYPES", "f16;f32"),
        ("USEARCH_SEQUENCE_METRICS", ""),
        ("USEARCH_GEOSPATIAL_RELATIONS", ""),
    ] {
        println!("cargo:rerun-if-env-changed={list}");
        let members = match env::var(list) {
            Ok(members) => members,
            Err(env::VarError::NotPresent) => String::from(default),
            Err(error) => return Err(error.into()),
        };
        let entry = format!("{list}:STRING=");
        matches_cache &= cache.as_ref().is_ok_and(|contents| {
            contents.lines().any(|line| line.strip_prefix(entry.as_str()) == Some(members.as_str()))
        });
        engine.define(format!("{list}:STRING"), &members);
    }
    if !matches_cache {
        engine.always_configure(true);
    }

    // `cmake-rs` has no WASI system name to hand CMake, so the checked-in toolchain names the SDK and the
    // sysroot; the one thing a user sets is `WASI_SDK_PATH`.
    if target_os == "wasi" {
        println!("cargo:rerun-if-env-changed=WASI_SDK_PATH");
        println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_FEATURE");
        engine.define("CMAKE_TOOLCHAIN_FILE", manifest.join("cmake/toolchain-wasm32-wasi.cmake"));
        // An engine validates a module whole, so the SIMD tier is the one the Rust target declares; the flags
        // `cmake-rs` passes replace the toolchain's initial ones, so the tier and `-fno-exceptions` ride with them.
        let target_features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
        let declares = |feature: &str| target_features.split(',').any(|declared| declared == feature);
        if !declares("simd128") {
            return Err("USearch on WebAssembly needs `-C target-feature=+simd128`".into());
        }
        // Declared relaxed SIMD narrows to the strict class, since its wasm64 class needs threads no WASI target has.
        engine.cflag("-msimd128").cxxflag("-msimd128").cxxflag("-fno-exceptions");
    }

    // The CUDA code is the release set, or the one the environment names, like `USEARCH_CUDA_ARCH=100f`,
    // and empty without the feature, never left to the host. Every GPU build compiles its host side with
    // Clang, so an unset `CXX` takes `clang++` rather than the default.
    println!("cargo:rerun-if-env-changed=USEARCH_CUDA_ARCH");
    let cuda_arch = match chosen.feature == ENGINE_CUDA.feature {
        true => env::var("USEARCH_CUDA_ARCH").unwrap_or_else(|_| "all".into()),
        false => String::new(),
    };
    if !cuda_arch.is_empty() {
        println!("cargo:rerun-if-env-changed=CXX");
        if env::var_os("CXX").is_none() {
            engine.define("CMAKE_C_COMPILER", "clang").define("CMAKE_CXX_COMPILER", "clang++");
        }
    }
    engine.define("USEARCH_CUDA_ARCH", cuda_arch);

    // `build_target` stops short of installing, so the archive sits where the generator left it:
    // directly under the target's own directory, or one config deeper on the multi-config ones.
    let build = engine.build().join("build").join(chosen.directory);
    println!("cargo:rustc-link-search=native={}", build.display());
    println!("cargo:rustc-link-search=native={}", build.join("Release").display());

    // Only what the chosen implementation actually compiles, so a stand-in build ignores the
    // engine's sources and an engine build ignores the stand-in's.
    println!("cargo:rerun-if-changed={}", manifest.join("CMakeLists.txt").display());
    watch(&manifest.join("c"));
    watch(&manifest.join("cmake"));
    watch(&manifest.join("include"));
    for source in chosen.sources {
        watch(&manifest.join(source));
    }
    Ok(())
}
