use ndarray::ArrayView1;
use num_traits::{Float, Zero};
use petal_neighbors::distance::Metric;
use std::ops::AddAssign;

/// Cosine distance (1 - cosine similarity).
#[derive(Default, Clone, Debug)]
pub struct CosineDistance;

impl<A> Metric<A> for CosineDistance
where
    A: Float + Zero + AddAssign,
{
    fn distance(&self, x1: &ArrayView1<A>, x2: &ArrayView1<A>) -> A {
        let mut dot = A::zero();
        let mut norm1 = A::zero();
        let mut norm2 = A::zero();

        for (&a, &b) in x1.iter().zip(x2.iter()) {
            dot += a * b;
            norm1 += a * a;
            norm2 += b * b;
        }

        if norm1.is_zero() || norm2.is_zero() {
            return A::infinity();
        }

        let denom = norm1.sqrt() * norm2.sqrt();
        let mut cos_sim = dot / denom;
        if cos_sim > A::one() {
            cos_sim = A::one();
        }
        if cos_sim < -A::one() {
            cos_sim = -A::one();
        }

        A::one() - cos_sim
    }

    fn rdistance(&self, x1: &ArrayView1<A>, x2: &ArrayView1<A>) -> A {
        self.distance(x1, x2)
    }

    fn rdistance_to_distance(&self, d: A) -> A {
        d
    }

    fn distance_to_rdistance(&self, d: A) -> A {
        d
    }
}
