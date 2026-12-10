//! Fit on the first half of the rows, place the second half, print the drift measures.
//! Run: `cargo run --release --example place`.
use rzn_cluster::{
    Control, Metric, PlaceParams, StalenessThresholds, TopicMapParams, Vectors, place, staleness, topic_map,
};

fn main() -> Result<(), rzn_cluster::Error> {
    let (mut data, mut s) = (Vec::new(), 5u64);
    for i in 0..1200 {
        for j in 0..12 {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let jitter = ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0;
            data.push(if j % 3 == i % 3 { 8.0 } else { 0.0 } + jitter);
        }
    }
    let (first, second) = data.split_at(600 * 12);
    let fit = Vectors::new(first, 12, Metric::Euclidean)?;
    let new = Vectors::new(second, 12, Metric::Euclidean)?;

    let params = TopicMapParams { ram_cap: Some(4 << 30), embedder: "demo".into(), ..Default::default() };
    let c = Control::default();
    let tm = topic_map(&fit, &params, &c)?;
    println!("fitted {} rows into {} clusters", fit.len(), tm.model.n_clusters());

    // No reduction and no sampling here, so the fitted vectors are `fit` itself.
    let placed = place(&tm.model, &fit, &new, &PlaceParams::default(), &c)?;
    let d = &placed.drift;
    println!(
        "placed {} rows: {} noise, mean distance to nearest fitted row {:.3}",
        d.placed,
        d.noise,
        d.mean_nn_distance()
    );

    let thresholds = StalenessThresholds { max_placed_share: Some(0.6), ..Default::default() };
    let st = staleness(&tm.model, d, &thresholds);
    println!(
        "placed share {:.2}, noise gap {:+.3}, distance ratio {:.2}",
        st.placed_share, st.noise_gap, st.distance_ratio
    );
    println!("rebuild recommended: {}", st.rebuild_recommended);
    Ok(())
}
