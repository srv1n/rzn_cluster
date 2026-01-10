use rzn_cluster::clustering::{hdbscan_clustering, kmeans_clustering};
use rzn_cluster::dimensionality_reduction::perform_dimension_reduction;
use std::time::Instant;

fn generate_test_data(n_points: usize, n_dims: usize) -> Vec<Vec<f64>> {
    let mut data = Vec::with_capacity(n_points);
    for i in 0..n_points {
        let mut point = Vec::with_capacity(n_dims);
        for j in 0..n_dims {
            point.push((i as f64 * 0.1) + (j as f64 * 0.01));
        }
        data.push(point);
    }
    data
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Performance Test - Optimized rzn_cluster");
    println!("========================================\n");

    // Test with different data sizes
    let test_sizes = vec![(1000, 50), (5000, 100), (10000, 200)];

    for (n_points, n_dims) in test_sizes {
        println!("Testing with {} points, {} dimensions", n_points, n_dims);

        let data = generate_test_data(n_points, n_dims);

        // Test KMeans clustering
        let start = Instant::now();
        let result = kmeans_clustering(&data, 5, None, None, None)?;
        let kmeans_time = start.elapsed();
        println!("  KMeans clustering: {:?}", kmeans_time);
        println!("    Found {} clusters", result.clusters.len());

        // Test HDBSCAN clustering
        let start = Instant::now();
        let result = hdbscan_clustering(&data, 5, 5, None, None)?;
        let hdbscan_time = start.elapsed();
        println!("  HDBSCAN clustering: {:?}", hdbscan_time);
        println!(
            "    Found {} clusters, {} outliers",
            result.clusters.len(),
            result.outliers.len()
        );

        // Test dimensionality reduction
        let start = Instant::now();
        let result = perform_dimension_reduction(&data, 2, Some(n_points.min(1000)))?;
        let dim_red_time = start.elapsed();
        println!("  Dimensionality reduction to 2D: {:?}", dim_red_time);
        println!("    Reduced {} points", result.embeddings.len());

        println!();
    }

    println!("Performance test completed successfully!");
    Ok(())
}
