//! One transcript's passage vectors to topic segments. Run: `cargo run --release --example segments`.
use rzn_cluster::{Metric, SegmentParams, Vectors, segment};

fn main() -> Result<(), rzn_cluster::Error> {
    // 30 passages of 8 values: three topics of 10 passages each, each topic along its own axes.
    let (mut data, mut s) = (Vec::new(), 7u32);
    for i in 0..30 {
        for j in 0..8 {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let jitter = (s >> 16) as f32 / 65_536.0 * 0.15;
            let topic = i / 10;
            data.push(if j / 2 == topic { 1.0 + jitter } else { jitter });
        }
    }
    let passages = Vectors::new(&data, 8, Metric::Cosine)?;
    let starts = segment(&passages, &SegmentParams { window: 3, cutoff: -1.0, min_len: 3, max_len: None })?;
    println!("segments start at passages {starts:?}");
    for (i, &s) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(passages.len());
        println!("segment {i}: passages {s}..{end}");
    }
    Ok(())
}
