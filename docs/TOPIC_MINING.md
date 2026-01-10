# Topic Mining from Embeddings

This crate is best used as the **clustering + reduction** component of a topic discovery pipeline. You provide embeddings; it groups them.

## Recommended pipeline

1. **Collect text**: documents, posts, threads, or chunks.
2. **Embed**: use a sentence embedding model (outside this crate).
3. **Normalize**: recommended if using cosine distance.
4. **Reduce (optional)**: use graph-based reduction for visualization or more stable clustering.
5. **Cluster**: HDBSCAN is often best for unknown topic counts.
6. **Label**: extract keywords or summarize representative samples.

## Post vs thread vs chunk

- **Thread-level clustering**: good for top-level themes across discussions.
- **Post-level clustering**: more granular; can surface subtopics.
- **Chunk-level clustering**: best for long documents; requires consistent chunking.

## Distance choice for embeddings

- **Cosine** is common for transformer embeddings.
- If you use cosine distance, normalize embeddings first.
- HDBSCAN supports cosine via `HdbscanMetric::Cosine`.

## Practical HDBSCAN settings

Start simple:

- `min_cluster_size`: 10 to 50 depending on dataset size
- `min_samples`: around `min_cluster_size / 2` for conservative clusters
- `epsilon`: usually keep default unless you understand the geometry

Then iterate based on cluster quality and outlier rate.

## Example: topic discovery

See `examples/topic_mining_demo.rs` for a runnable example using synthetic embeddings.

## Labeling clusters

This crate does not label topics; it only clusters. Common labeling strategies:

- TF-IDF top terms per cluster
- Keyphrase extraction (KeyBERT)
- LLM summarization of representative samples

For sensitive data, prefer local models and avoid sending raw content to third-party APIs.
