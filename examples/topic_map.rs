//! Reads a raw f32 file and a text file; writes the map, labels, tree, representatives and keywords as TSV.
//!
//! `cargo run --release --example topic_map -- vectors.f32 <dim> texts.txt out_dir`
//!
//! `vectors.f32` is little-endian f32, row-major, no header; `texts.txt` has one document per line, in row
//! order. Writes `map.tsv`, `labels.tsv`, `tree.tsv`, `representatives.tsv` and `keywords.tsv` into `out_dir`;
//! `plot.py` (beside this file) draws `map.tsv` coloured by `labels.tsv`.
use rzn_cluster::{Control, KeywordParams, Label, Metric, TermIds, TopicMapParams, Vectors, keywords, topic_map};
use std::fmt::Write as _;
use std::{env, fs};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = env::args().collect();
    if a.len() != 5 {
        return Err("usage: topic_map <vectors.f32> <dim> <texts.txt> <out_dir>".into());
    }
    let dim: usize = a[2].parse()?;
    let data: Vec<f32> =
        fs::read(&a[1])?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let text = fs::read_to_string(&a[3])?;
    let lines: Vec<&str> = text.lines().collect();
    let v = Vectors::new(&data, dim, Metric::Cosine)?;
    if lines.len() != v.len() {
        return Err(format!("{} vectors but {} text lines", v.len(), lines.len()).into());
    }
    fs::create_dir_all(&a[4])?;

    let tm = topic_map(&v, &TopicMapParams::default(), &Control::default())?;
    let (mut map, mut labels) = (String::from("row\tx\ty\n"), String::from("row\tlabel\tstrength\n"));
    for i in 0..v.len() {
        let xy = tm.map.get(i).map_or("NaN\tNaN".to_string(), |c| format!("{}\t{}", c[0], c[1]));
        writeln!(map, "{i}\t{xy}")?;
        let label = match tm.clustering.labels.get(i) {
            Label::Cluster(c) => c.to_string(),
            Label::Noise => "noise".into(),
            Label::Excluded => "excluded".into(),
        };
        writeln!(labels, "{i}\t{label}\t{}", tm.clustering.strength.get(i).copied().unwrap_or(0.0))?;
    }
    let mut tree = String::from("level\tnode\tparent\tsize\n");
    for l in 0..tm.tree.n_levels() {
        for (node, size) in tm.tree.sizes(l).iter().enumerate() {
            let parent = tm.tree.parents(l).get(node).map_or("-".to_string(), |p| p.to_string());
            writeln!(tree, "{l}\t{node}\t{parent}\t{size}")?;
        }
    }
    let mut reps = String::from("cluster\trows\n");
    for (c, rows) in tm.representatives.iter().enumerate() {
        writeln!(reps, "{c}\t{}", rows.iter().map(u32::to_string).collect::<Vec<_>>().join(","))?;
    }
    let ids = TermIds::from_texts(&lines, &["the", "a", "an", "and", "of", "to", "in", "is", "it", "for"]);
    let kw = keywords(&ids.docs()?, &tm.clustering.labels, &KeywordParams::default())?;
    let mut words = String::from("cluster\tkeywords\n");
    for (c, list) in kw.iter().enumerate() {
        let top: Vec<&str> = list.iter().filter_map(|k| ids.vocab().get(k.term as usize)).map(String::as_str).collect();
        writeln!(words, "{c}\t{}", top.join(" "))?;
    }
    for (name, body) in
        [("map", map), ("labels", labels), ("tree", tree), ("representatives", reps), ("keywords", words)]
    {
        fs::write(format!("{}/{name}.tsv", a[4]), body)?;
    }
    println!("{} rows, {} clusters; files in {}", v.len(), tm.clustering.labels.n_clusters(), a[4]);
    Ok(())
}
