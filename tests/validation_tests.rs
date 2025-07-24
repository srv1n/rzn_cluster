use rzn_cluster::clustering::{hdbscan_clustering, gmm_clustering, kmeans_clustering, group_by_cluster};
use rzn_cluster::dimensionality_reduction::perform_dimension_reduction;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clustering_empty_data() {
        let empty_data: Vec<Vec<f64>> = vec![];
        
        // Test HDBSCAN with empty data
        let hdbscan_result = hdbscan_clustering(&empty_data, 5, 5, None, None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("Input data is empty"));
        
        // Test GMM with empty data
        let gmm_result = gmm_clustering(&empty_data, 2, None, None, None);
        assert!(gmm_result.is_err());
        assert!(gmm_result.unwrap_err().to_string().contains("Input data is empty"));
        
        // Test K-means with empty data
        let kmeans_result = kmeans_clustering(&empty_data, 2, None, None, None);
        assert!(kmeans_result.is_err());
        assert!(kmeans_result.unwrap_err().to_string().contains("Input data is empty"));
    }

    #[test]
    fn test_clustering_inconsistent_columns() {
        let inconsistent_data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0],  // Different number of columns
            vec![7.0, 8.0, 9.0],
        ];
        
        // Test HDBSCAN with inconsistent data
        let hdbscan_result = hdbscan_clustering(&inconsistent_data, 2, 2, None, None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("Inconsistent number of columns"));
        
        // Test GMM with inconsistent data
        let gmm_result = gmm_clustering(&inconsistent_data, 2, None, None, None);
        assert!(gmm_result.is_err());
        assert!(gmm_result.unwrap_err().to_string().contains("Inconsistent number of columns"));
        
        // Test K-means with inconsistent data
        let kmeans_result = kmeans_clustering(&inconsistent_data, 2, None, None, None);
        assert!(kmeans_result.is_err());
        assert!(kmeans_result.unwrap_err().to_string().contains("Inconsistent number of columns"));
    }

    #[test]
    fn test_clustering_invalid_parameters() {
        let valid_data = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
            vec![7.0, 8.0],
        ];
        
        // Test HDBSCAN with invalid min_cluster_size
        let hdbscan_result = hdbscan_clustering(&valid_data, 1, 2, None, None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("min_cluster_size must be at least 2"));
        
        // Test HDBSCAN with invalid min_samples
        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 0, None, None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("min_samples must be at least 1"));
        
        // Test HDBSCAN with min_samples > data points
        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 10, None, None);
        assert!(hdbscan_result.is_err());
        let error_msg = hdbscan_result.unwrap_err().to_string();
        assert!(error_msg.contains("min_samples") && error_msg.contains("cannot be greater than the number of data points"));
        
        // Test HDBSCAN with negative epsilon
        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 2, Some(-0.1), None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("epsilon must be non-negative"));
        
        // Test HDBSCAN with non-positive alpha
        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 2, None, Some(0.0));
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("alpha must be positive"));
        
        // Test GMM with 0 clusters
        let gmm_result = gmm_clustering(&valid_data, 0, None, None, None);
        assert!(gmm_result.is_err());
        assert!(gmm_result.unwrap_err().to_string().contains("n_clusters must be greater than 0"));
        
        // Test GMM with more clusters than data points
        let gmm_result = gmm_clustering(&valid_data, 10, None, None, None);
        assert!(gmm_result.is_err());
        let error_msg = gmm_result.unwrap_err().to_string();
        assert!(error_msg.contains("n_clusters") && error_msg.contains("cannot be greater than the number of data points"));
        
        // Test GMM with 0 runs
        let gmm_result = gmm_clustering(&valid_data, 2, Some(0), None, None);
        assert!(gmm_result.is_err());
        assert!(gmm_result.unwrap_err().to_string().contains("n_runs must be greater than 0"));
        
        // Test GMM with non-positive tolerance
        let gmm_result = gmm_clustering(&valid_data, 2, None, Some(0.0), None);
        assert!(gmm_result.is_err());
        assert!(gmm_result.unwrap_err().to_string().contains("tolerance must be positive"));
        
        // Test K-means with 0 clusters
        let kmeans_result = kmeans_clustering(&valid_data, 0, None, None, None);
        assert!(kmeans_result.is_err());
        assert!(kmeans_result.unwrap_err().to_string().contains("n_clusters must be greater than 0"));
        
        // Test K-means with more clusters than data points
        let kmeans_result = kmeans_clustering(&valid_data, 10, None, None, None);
        assert!(kmeans_result.is_err());
        let error_msg = kmeans_result.unwrap_err().to_string();
        assert!(error_msg.contains("n_clusters") && error_msg.contains("cannot be greater than the number of data points"));
        
        // Test K-means with 0 iterations
        let kmeans_result = kmeans_clustering(&valid_data, 2, Some(0), None, None);
        assert!(kmeans_result.is_err());
        assert!(kmeans_result.unwrap_err().to_string().contains("max_iterations must be greater than 0"));
        
        // Test K-means with non-positive tolerance
        let kmeans_result = kmeans_clustering(&valid_data, 2, None, Some(0.0), None);
        assert!(kmeans_result.is_err());
        assert!(kmeans_result.unwrap_err().to_string().contains("tolerance must be positive"));
    }

    #[test]
    fn test_clustering_nan_infinity_values() {
        let data_with_nan = vec![
            vec![1.0, 2.0],
            vec![f64::NAN, 4.0],
            vec![5.0, 6.0],
        ];
        
        let data_with_infinity = vec![
            vec![1.0, 2.0],
            vec![3.0, f64::INFINITY],
            vec![5.0, 6.0],
        ];
        
        // Test HDBSCAN with NaN
        let hdbscan_result = hdbscan_clustering(&data_with_nan, 2, 2, None, None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("Invalid value (NaN or infinite)"));
        
        // Test HDBSCAN with infinity
        let hdbscan_result = hdbscan_clustering(&data_with_infinity, 2, 2, None, None);
        assert!(hdbscan_result.is_err());
        assert!(hdbscan_result.unwrap_err().to_string().contains("Invalid value (NaN or infinite)"));
        
        // Test GMM with NaN
        let gmm_result = gmm_clustering(&data_with_nan, 2, None, None, None);
        assert!(gmm_result.is_err());
        assert!(gmm_result.unwrap_err().to_string().contains("Invalid value (NaN or infinite)"));
        
        // Test K-means with infinity
        let kmeans_result = kmeans_clustering(&data_with_infinity, 2, None, None, None);
        assert!(kmeans_result.is_err());
        assert!(kmeans_result.unwrap_err().to_string().contains("Invalid value (NaN or infinite)"));
    }

    #[test]
    fn test_dimension_reduction_empty_data() {
        let empty_data: Vec<Vec<f64>> = vec![];
        
        let result = perform_dimension_reduction(&empty_data, 2, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Input data is empty"));
    }

    #[test]
    fn test_dimension_reduction_invalid_output_dim() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        
        // Test with output_dim = 0
        let result = perform_dimension_reduction(&data, 0, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("output_dim must be greater than 0"));
        
        // Test with output_dim > input dimensions
        let result = perform_dimension_reduction(&data, 5, None);
        assert!(result.is_err());
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("output_dim") && error_msg.contains("cannot be greater than input dimensions"));
    }

    #[test]
    fn test_dimension_reduction_invalid_sample_size() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        
        // Test with sample_size = 0
        let result = perform_dimension_reduction(&data, 2, Some(0));
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("sample_size must be greater than 0"));
        
        // Test with sample_size = 1
        let result = perform_dimension_reduction(&data, 2, Some(1));
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("sample_size must be at least 2"));
    }

    #[test]
    fn test_dimension_reduction_insufficient_data() {
        let data = vec![
            vec![1.0, 2.0, 3.0],  // Only one data point
        ];
        
        let result = perform_dimension_reduction(&data, 2, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Need at least 2 data points"));
    }

    #[test]
    fn test_dimension_reduction_inconsistent_columns() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0],  // Different number of columns
            vec![7.0, 8.0, 9.0],
        ];
        
        let result = perform_dimension_reduction(&data, 2, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Inconsistent number of columns"));
    }

    #[test]
    fn test_dimension_reduction_nan_values() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, f64::NAN, 6.0],
            vec![7.0, 8.0, 9.0],
        ];
        
        let result = perform_dimension_reduction(&data, 2, None);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("Invalid value (NaN or infinite)"));
    }

    #[test]
    fn test_group_by_cluster_empty_inputs() {
        let empty_assignments: Vec<usize> = vec![];
        let empty_items: Vec<&str> = vec![];
        let items = vec!["a", "b", "c"];
        let assignments = vec![0, 1, 0];
        
        // Test with empty assignments
        let result = group_by_cluster(&empty_assignments, &items);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("cluster_assignments is empty"));
        
        // Test with empty items
        let result = group_by_cluster(&assignments, &empty_items);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("items is empty"));
    }

    #[test]
    fn test_group_by_cluster_length_mismatch() {
        let assignments = vec![0, 1, 0];
        let items = vec!["a", "b"];  // Length mismatch
        
        let result = group_by_cluster(&assignments, &items);
        assert!(result.is_err());
        let error_msg = result.unwrap_err().to_string();
        assert!(error_msg.contains("cluster_assignments length") && error_msg.contains("does not match items length"));
    }

    #[test]
    fn test_group_by_cluster_valid_input() {
        let assignments = vec![0, 1, 0, 2, 1];
        let items = vec!["a", "b", "c", "d", "e"];
        
        let result = group_by_cluster(&assignments, &items);
        assert!(result.is_ok());
        
        let grouped = result.unwrap();
        assert_eq!(grouped.get(&0).unwrap(), &vec!["a", "c"]);
        assert_eq!(grouped.get(&1).unwrap(), &vec!["b", "e"]);
        assert_eq!(grouped.get(&2).unwrap(), &vec!["d"]);
    }
}