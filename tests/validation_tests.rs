use rzn_cluster::clustering::{
    gmm_clustering, group_by_cluster, hdbscan_clustering, kmeans_clustering, ClusteringError,
};
use rzn_cluster::dimensionality_reduction::{
    perform_dimension_reduction, DimensionalityReductionError,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clustering_empty_data() {
        let empty_data: Vec<Vec<f64>> = vec![];

        let hdbscan_result = hdbscan_clustering(&empty_data, 5, 5, None, None);
        assert!(matches!(hdbscan_result, Err(ClusteringError::EmptyData)));

        let gmm_result = gmm_clustering(&empty_data, 2, None, None, None);
        assert!(matches!(gmm_result, Err(ClusteringError::EmptyData)));

        let kmeans_result = kmeans_clustering(&empty_data, 2, None, None, None);
        assert!(matches!(kmeans_result, Err(ClusteringError::EmptyData)));
    }

    #[test]
    fn test_clustering_inconsistent_columns() {
        let inconsistent_data = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0], vec![7.0, 8.0, 9.0]];

        let hdbscan_result = hdbscan_clustering(&inconsistent_data, 2, 2, None, None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::InconsistentDimensions { .. })
        ));

        let gmm_result = gmm_clustering(&inconsistent_data, 2, None, None, None);
        assert!(matches!(
            gmm_result,
            Err(ClusteringError::InconsistentDimensions { .. })
        ));

        let kmeans_result = kmeans_clustering(&inconsistent_data, 2, None, None, None);
        assert!(matches!(
            kmeans_result,
            Err(ClusteringError::InconsistentDimensions { .. })
        ));
    }

    #[test]
    fn test_clustering_invalid_parameters() {
        let valid_data = vec![
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![5.0, 6.0],
            vec![7.0, 8.0],
        ];

        let hdbscan_result = hdbscan_clustering(&valid_data, 1, 2, None, None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 0, None, None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 10, None, None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::InvalidConfiguration(_))
        ));

        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 2, Some(-0.1), None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let hdbscan_result = hdbscan_clustering(&valid_data, 2, 2, None, Some(0.0));
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let gmm_result = gmm_clustering(&valid_data, 0, None, None, None);
        assert!(matches!(
            gmm_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let gmm_result = gmm_clustering(&valid_data, 10, None, None, None);
        assert!(matches!(
            gmm_result,
            Err(ClusteringError::InvalidConfiguration(_))
        ));

        let gmm_result = gmm_clustering(&valid_data, 2, Some(0), None, None);
        assert!(matches!(
            gmm_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let gmm_result = gmm_clustering(&valid_data, 2, None, Some(0.0), None);
        assert!(matches!(
            gmm_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let kmeans_result = kmeans_clustering(&valid_data, 0, None, None, None);
        assert!(matches!(
            kmeans_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let kmeans_result = kmeans_clustering(&valid_data, 10, None, None, None);
        assert!(matches!(
            kmeans_result,
            Err(ClusteringError::InvalidConfiguration(_))
        ));

        let kmeans_result = kmeans_clustering(&valid_data, 2, Some(0), None, None);
        assert!(matches!(
            kmeans_result,
            Err(ClusteringError::InvalidParameter(_))
        ));

        let kmeans_result = kmeans_clustering(&valid_data, 2, None, Some(0.0), None);
        assert!(matches!(
            kmeans_result,
            Err(ClusteringError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_clustering_nan_infinity_values() {
        let data_with_nan = vec![vec![1.0, 2.0], vec![f64::NAN, 4.0], vec![5.0, 6.0]];
        let data_with_infinity = vec![vec![1.0, 2.0], vec![3.0, f64::INFINITY], vec![5.0, 6.0]];

        let hdbscan_result = hdbscan_clustering(&data_with_nan, 2, 2, None, None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::NonFinite { .. })
        ));

        let hdbscan_result = hdbscan_clustering(&data_with_infinity, 2, 2, None, None);
        assert!(matches!(
            hdbscan_result,
            Err(ClusteringError::NonFinite { .. })
        ));

        let gmm_result = gmm_clustering(&data_with_nan, 2, None, None, None);
        assert!(matches!(gmm_result, Err(ClusteringError::NonFinite { .. })));

        let kmeans_result = kmeans_clustering(&data_with_infinity, 2, None, None, None);
        assert!(matches!(
            kmeans_result,
            Err(ClusteringError::NonFinite { .. })
        ));
    }

    #[test]
    fn test_dimension_reduction_empty_data() {
        let empty_data: Vec<Vec<f64>> = vec![];

        let result = perform_dimension_reduction(&empty_data, 2, None);
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::EmptyData)
        ));
    }

    #[test]
    fn test_dimension_reduction_invalid_output_dim() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];

        let result = perform_dimension_reduction(&data, 0, None);
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::InvalidParameter(_))
        ));

        let result = perform_dimension_reduction(&data, 5, None);
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_dimension_reduction_invalid_sample_size() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, 5.0, 6.0],
            vec![7.0, 8.0, 9.0],
        ];

        let result = perform_dimension_reduction(&data, 2, Some(0));
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::InvalidParameter(_))
        ));

        let result = perform_dimension_reduction(&data, 2, Some(1));
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_dimension_reduction_insufficient_data() {
        let data = vec![vec![1.0, 2.0, 3.0]];

        let result = perform_dimension_reduction(&data, 2, None);
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_dimension_reduction_inconsistent_columns() {
        let data = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0], vec![7.0, 8.0, 9.0]];

        let result = perform_dimension_reduction(&data, 2, None);
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::InconsistentDimensions { .. })
        ));
    }

    #[test]
    fn test_dimension_reduction_nan_values() {
        let data = vec![
            vec![1.0, 2.0, 3.0],
            vec![4.0, f64::NAN, 6.0],
            vec![7.0, 8.0, 9.0],
        ];

        let result = perform_dimension_reduction(&data, 2, None);
        assert!(matches!(
            result,
            Err(DimensionalityReductionError::NonFinite { .. })
        ));
    }

    #[test]
    fn test_group_by_cluster_empty_inputs() {
        let empty_assignments: Vec<Option<usize>> = vec![];
        let empty_items: Vec<&str> = vec![];
        let items = vec!["a", "b", "c"];
        let assignments = vec![Some(0), Some(1), Some(0)];

        let result = group_by_cluster(&empty_assignments, &items);
        assert!(matches!(result, Err(ClusteringError::InvalidParameter(_))));

        let result = group_by_cluster(&assignments, &empty_items);
        assert!(matches!(result, Err(ClusteringError::InvalidParameter(_))));
    }

    #[test]
    fn test_group_by_cluster_length_mismatch() {
        let assignments = vec![Some(0), Some(1), Some(0)];
        let items = vec!["a", "b"];

        let result = group_by_cluster(&assignments, &items);
        assert!(matches!(result, Err(ClusteringError::InvalidParameter(_))));
    }

    #[test]
    fn test_group_by_cluster_valid_input() {
        let assignments = vec![Some(0), Some(1), Some(0), None, Some(1)];
        let items = vec!["a", "b", "c", "d", "e"];

        let result = group_by_cluster(&assignments, &items);
        assert!(result.is_ok());

        if let Ok(grouped) = result {
            assert_eq!(grouped.clusters.get(&0), Some(&vec!["a", "c"]));
            assert_eq!(grouped.clusters.get(&1), Some(&vec!["b", "e"]));
            assert_eq!(grouped.outliers, vec!["d"]);
        }
    }
}
