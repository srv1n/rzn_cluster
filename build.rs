fn main() {
    // On macOS, many BLAS/LAPACK builds rely on Apple's Accelerate framework.
    // On other platforms this framework does not exist.
    if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
