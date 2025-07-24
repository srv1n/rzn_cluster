#[cfg(feature = "accelerate")]
fn main() {
    println!("cargo:rustc-link-lib=framework=Accelerate");
}

#[cfg(not(any(feature = "accelerate")))]
fn main() {
    println!("cargo:rustc-link-lib=framework=Accelerate");
}
