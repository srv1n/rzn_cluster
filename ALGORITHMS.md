# Clustering Algorithms Guide

This document provides a comprehensive overview of the clustering algorithms and dimensionality reduction techniques available in rzn_cluster.

## Table of Contents
- [Clustering Algorithms](#clustering-algorithms)
  - [HDBSCAN](#hdbscan)
  - [Gaussian Mixture Model (GMM)](#gaussian-mixture-model-gmm)
  - [K-means](#k-means)
- [Dimensionality Reduction](#dimensionality-reduction)
  - [UMAP-inspired Algorithm](#umap-inspired-algorithm)
- [Algorithm Comparison](#algorithm-comparison)
- [Decision Guide](#decision-guide)
- [Mathematical Foundations](#mathematical-foundations)
- [References](#references)

## Clustering Algorithms

### HDBSCAN

**Hierarchical Density-Based Spatial Clustering of Applications with Noise**

#### How it Works

HDBSCAN builds upon DBSCAN by converting it into a hierarchical clustering algorithm, then extracting a flat clustering based on the stability of clusters.

1. **Transform space**: Compute mutual reachability distance between points
2. **Build hierarchy**: Construct a minimum spanning tree of the distance weighted graph
3. **Condense hierarchy**: Create a cluster tree with minimum cluster size
4. **Extract clusters**: Select clusters based on stability

#### When to Use

- **Ideal for**: Datasets with varying density clusters
- **Use when**:
  - Cluster shapes are arbitrary (non-spherical)
  - Number of clusters is unknown
  - Noise/outliers are present
  - Clusters have different densities

#### Parameters

- `min_cluster_size` (default: 5): Minimum number of points to form a cluster
  - Larger values = fewer, larger clusters
  - Smaller values = more, smaller clusters
- `min_samples` (default: 5): Number of points in neighborhood for core points
  - Controls how conservative clustering is
  - Larger values = more points labeled as noise

#### Advantages
- No need to specify number of clusters
- Handles noise and outliers well
- Finds clusters of varying densities
- Produces hierarchical structure

#### Limitations
- Memory intensive for large datasets
- Sensitive to parameter choices
- May struggle with high-dimensional data

### Gaussian Mixture Model (GMM)

**Probabilistic model assuming data comes from mixture of Gaussian distributions**

#### Theory

GMM assumes data is generated from K Gaussian distributions:
- Each cluster is modeled as a multivariate Gaussian
- Points belong to clusters with certain probabilities
- Uses Expectation-Maximization (EM) algorithm for fitting

#### How it Works

1. **Initialize**: Set initial parameters (means, covariances, weights)
2. **E-step**: Calculate probability of each point belonging to each Gaussian
3. **M-step**: Update parameters based on probabilities
4. **Iterate**: Repeat until convergence

#### Use Cases

- **Ideal for**: Elliptical/spherical clusters
- **Use when**:
  - Clusters have Gaussian-like distributions
  - Soft clustering is needed (probabilistic assignments)
  - You need uncertainty estimates
  - Data is well-separated

#### Configuration

- `n_clusters`: Number of Gaussian components
- `covariance_type`: Shape of covariance matrix
  - `full`: Each component has own general covariance
  - `tied`: All components share same covariance
  - `diag`: Diagonal covariance (axis-aligned clusters)
  - `spherical`: Spherical clusters (equal variance)
- `init_method`: Initialization strategy
  - `kmeans`: Initialize with K-means centers
  - `random`: Random initialization

#### Advantages
- Provides probability of cluster membership
- Can model elliptical clusters
- Solid statistical foundation
- Works well for well-separated clusters

#### Limitations
- Requires specifying number of clusters
- Assumes Gaussian distributions
- Sensitive to initialization
- Can converge to local optima

### K-means

**Partition-based clustering minimizing within-cluster sum of squares**

#### Algorithm Details

1. **Initialize**: Choose K initial cluster centers
2. **Assign**: Assign each point to nearest center
3. **Update**: Recalculate centers as mean of assigned points
4. **Iterate**: Repeat until convergence

#### Best Practices

- **Preprocessing**: Normalize/standardize features
- **Initialization**: Use k-means++ for better starting points
- **Multiple runs**: Run several times with different seeds
- **Validation**: Use elbow method or silhouette score

#### When to Use

- **Ideal for**: Spherical, well-separated clusters
- **Use when**:
  - Clusters are roughly equal size
  - Clusters are convex shaped
  - You know the number of clusters
  - Speed is important

#### Limitations

- Assumes spherical clusters
- Requires knowing K in advance
- Sensitive to outliers
- Can converge to local minima
- Struggles with varying cluster sizes

## Dimensionality Reduction

### UMAP-inspired Algorithm

**Uniform Manifold Approximation and Projection - adapted for Rust**

#### How it Works

Our UMAP-inspired implementation follows these principles:

1. **Construct graph**: Build k-nearest neighbor graph
2. **Compute similarities**: Calculate fuzzy simplicial set
3. **Optimize layout**: Minimize cross-entropy between high and low dimensional representations
4. **Force-directed layout**: Use attractive and repulsive forces

#### Parameters and Effects

- `n_neighbors` (default: 15): Size of local neighborhood
  - Larger = more global structure
  - Smaller = more local structure
- `min_dist` (default: 0.1): Minimum distance between points
  - Larger = more spread out embedding
  - Smaller = more clumped embedding
- `n_components` (default: 2): Output dimensions
- `learning_rate` (default: 1.0): Step size for optimization
- `n_epochs` (default: 200): Number of optimization iterations

#### When to Use vs Other Methods

**Use UMAP when**:
- Preserving both local and global structure
- Working with high-dimensional data
- Need faster results than t-SNE
- Want deterministic results (with fixed seed)

**Use PCA when**:
- Linear relationships are important
- Need interpretable components
- Working with smaller datasets

**Use t-SNE when**:
- Only local structure matters
- Visualizing cluster separation
- Have time for longer computation

## Algorithm Comparison

| Algorithm | Type | Cluster Shape | Need K? | Handles Noise | Speed | Memory | Use Case |
|-----------|------|---------------|---------|---------------|-------|---------|----------|
| HDBSCAN | Density | Arbitrary | No | Yes | Medium | High | Varying density, unknown K |
| GMM | Model-based | Elliptical | Yes | Moderate | Medium | Medium | Probabilistic, Gaussian data |
| K-means | Partition | Spherical | Yes | No | Fast | Low | Quick results, equal clusters |

### Performance Characteristics

| Algorithm | Time Complexity | Space Complexity |
|-----------|----------------|------------------|
| HDBSCAN | O(n² log n) | O(n²) |
| GMM | O(kn) per iteration | O(kn) |
| K-means | O(kn) per iteration | O(kn) |

## Decision Guide

### Choose HDBSCAN if:
- [ ] Number of clusters is unknown
- [ ] Clusters have varying densities
- [ ] Outlier detection is important
- [ ] Clusters have irregular shapes
- [ ] You have sufficient memory

### Choose GMM if:
- [ ] Need probability of cluster membership
- [ ] Clusters are roughly Gaussian
- [ ] Soft clustering is required
- [ ] Number of clusters is known/estimated
- [ ] Need uncertainty quantification

### Choose K-means if:
- [ ] Speed is critical
- [ ] Clusters are spherical and similar size
- [ ] Number of clusters is known
- [ ] Working with very large datasets
- [ ] Need simple, interpretable results

### Dimensionality Reduction Decision:
- [ ] Use UMAP for: Non-linear manifolds, preserving topology
- [ ] Use PCA for: Linear reduction, interpretability
- [ ] Consider t-SNE for: Pure visualization (not implemented)

## Mathematical Foundations

### HDBSCAN

**Mutual Reachability Distance**:
```
d_mreach(a,b) = max(core_dist(a), core_dist(b), d(a,b))
```

**Stability**: Measures persistence of clusters across scale parameter λ:
```
stability = Σ(λ_max - λ_min) × size
```

### GMM

**Likelihood**: Probability of data given parameters:
```
L(θ|X) = Π Σ π_k × N(x_i|μ_k, Σ_k)
```

**EM Update Rules**:
- E-step: `γ_ik = π_k × N(x_i|μ_k, Σ_k) / Σ π_j × N(x_i|μ_j, Σ_j)`
- M-step: Update μ, Σ, π based on γ

### K-means

**Objective Function**:
```
J = Σ Σ ||x_i - μ_k||²
```

**Update Rule**:
```
μ_k = (1/|C_k|) × Σ x_i
```

### UMAP

**High-dimensional probability**:
```
p_ij = exp(-||x_i - x_j||² / σ_i) / Σ exp(-||x_i - x_k||² / σ_i)
```

**Low-dimensional probability**:
```
q_ij = (1 + a||y_i - y_j||^(2b))^(-1)
```

## References

### Original Papers

1. **HDBSCAN**:
   - Campello, R. J., Moulavi, D., & Sander, J. (2013). "Density-based clustering based on hierarchical density estimates." Pacific-Asia Conference on Knowledge Discovery and Data Mining.
   - [Paper Link](https://link.springer.com/chapter/10.1007/978-3-642-37456-2_14)

2. **Gaussian Mixture Models**:
   - Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). "Maximum likelihood from incomplete data via the EM algorithm." Journal of the Royal Statistical Society.
   - Reynolds, D. (2009). "Gaussian mixture models." Encyclopedia of biometrics.

3. **K-means**:
   - Lloyd, S. (1982). "Least squares quantization in PCM." IEEE transactions on information theory.
   - Arthur, D., & Vassilvitskii, S. (2007). "k-means++: The advantages of careful seeding." Proceedings of the eighteenth annual ACM-SIAM symposium on Discrete algorithms.

4. **UMAP**:
   - McInnes, L., Healy, J., & Melville, J. (2018). "UMAP: Uniform manifold approximation and projection for dimension reduction." arXiv preprint arXiv:1802.03426.
   - [Paper Link](https://arxiv.org/abs/1802.03426)

### Additional Resources

- **HDBSCAN Documentation**: https://hdbscan.readthedocs.io/
- **Scikit-learn Clustering**: https://scikit-learn.org/stable/modules/clustering.html
- **UMAP Documentation**: https://umap-learn.readthedocs.io/

### Implementation References

- **Rust ML Libraries**: 
  - linfa: https://github.com/rust-ml/linfa
  - smartcore: https://smartcorelib.org/
- **Algorithm Comparisons**:
  - "Comparing different clustering algorithms on toy datasets" - Scikit-learn
  - "Density-Based Clustering Validation" - Moulavi et al., 2014

---

*This guide provides both theoretical understanding and practical insights for effectively using the clustering algorithms in rzn_cluster. For implementation details, refer to the source code and API documentation.*