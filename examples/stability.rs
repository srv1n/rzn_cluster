//! Two seeds, then `compare`. Run: `cargo run --release --example stability`.
use rzn_cluster::{Control, Metric, TopicMapParams, Vectors, compare, topic_map};

fn main() -> Result<(), rzn_cluster::Error> {
    let (mut data, mut s) = (Vec::new(), 11u64);
    for i in 0..900 {
        for j in 0..12 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let jitter = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 3.0;
            data.push(if j % 4 == i % 4 { 8.0 } else { 0.0 } + jitter);
        }
    }
    let v = Vectors::new(&data, 12, Metric::Euclidean)?;
    let params = TopicMapParams { ram_cap: Some(4 << 30), ..Default::default() };
    let run = |seed| topic_map(&v, &params, &Control { seed, ..Default::default() });
    let (a, b) = (run(1)?, run(2)?);
    let st = compare(&a.clustering.labels, &b.clustering.labels)?;
    println!("clusters: {} and {}", a.clustering.labels.n_clusters(), b.clustering.labels.n_clusters());
    println!("ARI {:.3}, without noise {:.3}", st.ari, st.ari_without_noise);
    println!("noise share {:.3} and {:.3}", st.noise_a, st.noise_b);
    for (c, best, jaccard) in &st.matches {
        println!("cluster {c} of A best matches {best:?} of B (Jaccard {jaccard:.2})");
    }
    Ok(())
}
