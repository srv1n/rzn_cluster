use rand::distributions::Distribution;
use rand::SeedableRng;
use rand_distr::Normal;
use rand_xoshiro::Xoshiro256Plus;
use rzn_cluster::clustering::{
    group_by_cluster, hdbscan_clustering_with_params, HdbscanMetric, HdbscanParamsBuilder,
};
use rzn_cluster::utils::normalize_vectors;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    // Synthetic \"topic\" dataset: texts + precomputed embeddings.
    let mut texts: Vec<&'static str> = Vec::new();
    let mut embeddings: Vec<Vec<f64>> = Vec::new();

    let mut rng = Xoshiro256Plus::seed_from_u64(42);
    let noise = Normal::new(0.0, 0.05)?;

    let topics: Vec<(&str, Vec<&str>, Vec<f64>)> = vec![
        (
            "sleep training",
            vec![
                "Our 6-month-old wakes every hour at night.",
                "Does Ferber work for naps too?",
                "We started a bedtime routine and it helped a lot.",
                "Is night weaning the same as sleep training?",
                "Crib transitions are tough this week.",
            ],
            vec![1.0, 0.1, 0.0, 0.0, 0.0],
        ),
        (
            "feeding",
            vec![
                "Introducing solids at 5 months - advice?",
                "Baby led weaning vs purees?",
                "Our toddler is suddenly picky about vegetables.",
                "Is 24 oz of formula enough per day?",
                "How do you handle food allergies at daycare?",
            ],
            vec![0.0, 1.0, 0.1, 0.0, 0.0],
        ),
        (
            "school/childcare",
            vec![
                "First day of preschool tips?",
                "Separation anxiety at drop-off.",
                "What to pack for daycare lunches?",
                "Teacher said my kid won't nap at school.",
                "How to pick a Montessori program?",
            ],
            vec![0.0, 0.0, 1.0, 0.1, 0.0],
        ),
    ];

    for (_topic, samples, center) in topics {
        for sample in samples {
            let mut point = center.clone();
            for value in point.iter_mut() {
                *value += noise.sample(&mut rng);
            }
            texts.push(sample);
            embeddings.push(point);
        }
    }

    // Add a few outlier-ish posts.
    let outlier_noise = Normal::new(0.0, 1.0)?;
    for sample in [
        "We're moving across the country next month.",
        "Any tips for flying with a 2-year-old?",
    ] {
        let mut point = vec![0.0; 5];
        for value in point.iter_mut() {
            *value = outlier_noise.sample(&mut rng);
        }
        texts.push(sample);
        embeddings.push(point);
    }

    // Normalize for cosine distance.
    let normalized = normalize_vectors(&embeddings)?;

    let params = HdbscanParamsBuilder::new(3, 2)
        .metric(HdbscanMetric::Cosine)
        .build();

    let result = hdbscan_clustering_with_params(&normalized, &params)?;
    let grouped = group_by_cluster(&result.assignments, &texts)?;

    println!("Found {} clusters", grouped.clusters.len());
    for (cluster_id, items) in grouped.clusters.iter() {
        println!("\nCluster {} ({} items)", cluster_id, items.len());
        for text in items.iter().take(3) {
            println!("  - {}", text);
        }
    }

    if !grouped.outliers.is_empty() {
        println!("\nOutliers ({} items)", grouped.outliers.len());
        for text in grouped.outliers.iter() {
            println!("  - {}", text);
        }
    }

    Ok(())
}
