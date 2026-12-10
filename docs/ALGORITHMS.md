# Algorithm notes and measurements

## S10: Topic segments

Implementation: `src/segment.rs` (TextTiling on passage embeddings, spec 2.9). Reference: an independent NumPy version in `tests/reference/segment/make_reference.py` (float64, direct window means). `tests/segment.rs::boundaries_match_numpy_reference` compares 4 transcripts times 8 parameter sets (32 runs; bad rows, exact duplicates, bad first and last rows, `max_len` splits included) and requires identical boundaries.

Choices the spec left open: windows are cut short at the ends of the transcript; "nearest peak" stops where the walk stops rising (strictly); the standard deviation is the population one; a gap needs depth above 1e-9 as well as above the cutoff rule (identical passages otherwise give rounding noise as depth); `min_len` and `max_len` count kept passages; when two candidate boundaries are closer than `min_len` the deeper one wins (ties to the earlier gap), and a boundary closer than `min_len` to either end is dropped. Excluded rows (2.11) are skipped and never start a segment; exact duplicates are kept in place. Rows are compared as unit vectors under either metric.

### Quality evaluation

Data: 126 Lex Fridman episodes, 10,622 passages (about 340 words each, packed inside creator chapters, so a passage never straddles a chapter), 18.8 creator chapters per episode on average (episodes under 6 passages dropped; none was). 768-dimension EmbeddingGemma 2 vectors, two sets: the "Clustering" prompt and the "Document" prompt. Truth: a boundary wherever the creator chapter changes between consecutive passages. This data is private; only aggregate numbers are recorded here. Reproduce with `cargo test --release --test segment -- --ignored --nocapture quality` (reads `RZN_SEGMENT_DATA`, default the path of the experiment folder).

Metrics: Pk (Beeferman and others 1999) and WindowDiff (Pevzner and Hearst 2002), both with k = half the mean true segment length of the episode (floored at 1 passage), averaged over episodes; lower is better. Baselines: equal-length splitting into the same number of segments the method produced (the fair comparison), into the true number of segments, and one segment.

Protocol: even-numbered episodes tune, odd-numbered episodes are held out. Sweep: window 1, 2, 3, 4, 6; cutoff -2 to 1 in steps of 0.5; min_len 1, 2, 3, 4, 6; score = mean of Pk and WindowDiff averaged over both embedding sets on the tuning half.

Best setting per window (score, lower is better): window 1 0.2634 (cutoff -1, min_len 2); window 2 0.2800; window 3 0.2820; window 4 0.2936; window 6 0.2976. Larger windows lose here because the passages are already long (340 words) and chapters are short (about 4.5 passages); window 1 still uses the depth rule against both neighbouring peaks, so it is not a plain threshold on adjacent similarity.

Fixed from this run: `window` 1, `cutoff` -1.0 (a gap must be one standard deviation deeper than the mean depth), `min_len` 2, no `max_len`. The method then produces about 13 segments per episode against 18.8 true chapters.

| Embeddings | Set | Segments per episode | Method Pk | Method WindowDiff | Equal-length, same count Pk / WD | Equal-length, true count Pk / WD | One segment Pk / WD |
|---|---|---|---|---|---|---|---|
| Document | tuning half | 14.2 | 0.256 | 0.264 | 0.444 / 0.447 | 0.458 / 0.460 | 0.352 / 0.352 |
| Document | held out | 13.7 | 0.252 | 0.260 | 0.436 / 0.437 | 0.462 / 0.467 | 0.361 / 0.361 |
| Clustering | tuning half | 13.2 | 0.263 | 0.270 | 0.439 / 0.442 | 0.458 / 0.460 | 0.352 / 0.352 |
| Clustering | held out | 12.7 | 0.289 | 0.296 | 0.432 / 0.433 | 0.462 / 0.467 | 0.361 / 0.361 |

Result: on held-out episodes the method beats equal-length splitting on both metrics, by 0.14 to 0.18 absolute (about 34 to 42 percent lower error), and beats the single-segment baseline by 0.07 to 0.11. The earlier spec default (window 3, cutoff 0.5, min_len 3) was clearly worse (held-out Pk 0.334 to 0.343, about 20 segments per episode), so the fixed defaults matter. Absolute error is moderate (Pk about 0.25 to 0.29): chapters are short and creator chapter cuts are not always where the embedding changes. Document-prompt vectors segment a little better than Clustering-prompt vectors. Timing context: the sweep ran on a machine at load average 60 to 70.
