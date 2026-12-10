//! Synthetic vectors to labels with `topic_map`. Run: `cargo run --release --example quickstart`.
use rzn_cluster::{Control, Label, Metric, TopicMapParams, Vectors, topic_map};

/// Three well separated blobs of 200 points in 16 dimensions (a tiny xorshift keeps the example dependency free).
fn blobs() -> Vec<f32> {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut noise = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let mut data = Vec::new();
    for i in 0..600 {
        let blob = i % 3;
        data.extend((0..16).map(|j| if j % 3 == blob { 10.0 } else { 0.0 } + noise()));
    }
    data
}

fn main() -> Result<(), rzn_cluster::Error> {
    let data = blobs();
    let v = Vectors::new(&data, 16, Metric::Euclidean)?;
    let params = TopicMapParams { ram_cap: Some(4 << 30), ..Default::default() };
    let tm = topic_map(&v, &params, &Control { seed: 42, ..Default::default() })?;

    println!("{} clusters", tm.clustering.labels.n_clusters());
    for i in 0..5 {
        let xy = tm.map.get(i).unwrap_or(&[]);
        match tm.clustering.labels.get(i) {
            Label::Cluster(c) => println!("row {i}: cluster {c} at {xy:?}"),
            other => println!("row {i}: {other:?}"),
        }
    }
    for note in &tm.report.plan.notes {
        println!("{note}");
    }
    Ok(())
}
