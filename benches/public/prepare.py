"""Converts the downloaded public sets (story S18, docs/BENCHMARKS.md) into the raw files the benchmarks read.

  python3 -I prepare.py dbpedia <data_dir> <out_dir>
  python3 -I prepare.py dbpedia-terms <data_dir> <out_dir>
  python3 -I prepare.py arxiv <data_dir> <out_dir>

`<data_dir>` holds the Hugging Face snapshots that fetch.sh downloads (dbpedia/, arxiv-instructorxl/,
arxiv-meta/). Everything written goes to `<out_dir>`:

- `<set>.f32`: one-line header `f32 <rows> <cols>`, then the rows, row-major little-endian f32 (the format
  of benches/pipeline.rs and tests/common), in the order of the sorted parquet files.
- dbpedia: `dbpedia.titles.tsv` (row, id, title) and the documents as term ids for the crate's c-TF-IDF
  (`prepare.py dbpedia-terms` rewrites only these):
  `dbpedia.terms.u32` and `dbpedia.offsets.u64` (one-line header `u32 <len>` / `u64 <len>`, then data) and
  `dbpedia.vocab.txt` (one term per line, line i is term id i). Tokens: lower-case runs of letters and
  digits (Unicode), at least 3 characters, starting with a letter, scikit-learn's English stop words removed, kept
  when they occur in at least 20 documents. Title and text are tokenised together, as they were embedded.
- arxiv: `arxiv.meta.tsv` (row, arXiv id, first category, archive), the categories joined by arXiv id from
  nomadicsynth/arxiv-dataset-abstract-embeddings (its `id` and `categories` columns only). The InstructorXL
  set keeps the arXiv id in its `DOI` column; both sides are normalised (trimmed, version suffix dropped).
  An unmatched row has empty category fields.
"""
import collections, glob, json, os, re, sys, time

import numpy as np
import pyarrow.parquet as pq

TOKEN = re.compile(r"[^\W\d_][^\W_]{2,}")  # Unicode letters and digits, starting with a letter


def write_header(f, kind, *dims):
    f.write((kind + " " + " ".join(str(d) for d in dims) + "\n").encode())


def dbpedia(data, out):
    files = sorted(glob.glob(os.path.join(data, "dbpedia", "data", "*.parquet")))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    col = "text-embedding-3-large-1536-embedding"
    d = 1536
    t0 = time.time()
    with open(os.path.join(out, "dbpedia.f32"), "wb") as fv, open(os.path.join(out, "dbpedia.titles.tsv"), "w") as ft:
        write_header(fv, "f32", n, d)
        row = 0
        for path in files:
            t = pq.read_table(path, columns=["_id", "title", col])
            x = t.column(col).combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, d).astype("<f4")
            assert x.shape[0] == t.num_rows
            fv.write(x.tobytes())
            for i, title in zip(t.column("_id").to_pylist(), t.column("title").to_pylist()):
                ft.write(f"{row}\t{i}\t{(title or '').replace(chr(9), ' ').replace(chr(10), ' ')}\n")
                row += 1
            print(f"{os.path.basename(path)}: {row} rows, {time.time() - t0:.0f} s", flush=True)
    dbpedia_terms(data, out)


def dbpedia_terms(data, out):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    files = sorted(glob.glob(os.path.join(data, "dbpedia", "data", "*.parquet")))
    t0 = time.time()

    def docs():
        for path in files:
            t = pq.read_table(path, columns=["title", "text"])
            for title, text in zip(t.column("title").to_pylist(), t.column("text").to_pylist()):
                yield TOKEN.findall(f"{title or ''} {text or ''}".lower())
    df = collections.Counter()
    n = 0
    for toks in docs():
        df.update(set(toks) - ENGLISH_STOP_WORDS)
        n += 1
    vocab = sorted(w for w, c in df.items() if c >= 20)
    ids = {w: j for j, w in enumerate(vocab)}
    with open(os.path.join(out, "dbpedia.vocab.txt"), "w") as f:
        f.write("\n".join(vocab) + "\n")
    terms, offsets = [], [0]
    for toks in docs():
        doc = [ids[w] for w in toks if w in ids]
        terms.append(np.asarray(doc, dtype="<u4"))
        offsets.append(offsets[-1] + len(doc))
    terms = np.concatenate(terms)
    with open(os.path.join(out, "dbpedia.terms.u32"), "wb") as f:
        write_header(f, "u32", len(terms))
        f.write(terms.tobytes())
    with open(os.path.join(out, "dbpedia.offsets.u64"), "wb") as f:
        write_header(f, "u64", len(offsets))
        f.write(np.asarray(offsets, dtype="<u8").tobytes())
    info = {"rows": n, "dim": 1536, "vocab": len(vocab), "tokens": int(len(terms)), "terms_seconds": round(time.time() - t0, 1)}
    print(json.dumps(info), flush=True)
    json.dump(info, open(os.path.join(out, "dbpedia.info.json"), "w"), indent=1)


VERSION = re.compile(r"v\d+$")


def norm_id(s):
    return VERSION.sub("", (s or "").strip())


def arxiv(data, out):
    t0 = time.time()
    cats = {}
    for path in sorted(glob.glob(os.path.join(data, "arxiv-meta", "data", "*.parquet"))):
        t = pq.read_table(path, columns=["id", "categories"])
        for i, c in zip(t.column("id").to_pylist(), t.column("categories").to_pylist()):
            if c:
                cats[norm_id(i)] = c.split()[0]
    print(f"metadata: {len(cats)} ids with categories, {time.time() - t0:.0f} s", flush=True)
    files = sorted(glob.glob(os.path.join(data, "arxiv-instructorxl", "data", "*.parquet")))
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    d = 768
    joined, unmatched, seen, dup = 0, [], set(), 0
    with open(os.path.join(out, "arxiv.f32"), "wb") as fv, open(os.path.join(out, "arxiv.meta.tsv"), "w") as fm:
        write_header(fv, "f32", n, d)
        row = 0
        for path in files:
            t = pq.read_table(path, columns=["DOI", "vector"])
            x = t.column("vector").combine_chunks().flatten().to_numpy(zero_copy_only=False).reshape(-1, d).astype("<f4")
            assert x.shape[0] == t.num_rows
            fv.write(x.tobytes())
            for raw in t.column("DOI").to_pylist():
                a = norm_id(raw)
                dup += a in seen
                seen.add(a)
                c = cats.get(a)
                if c is None:
                    if len(unmatched) < 20:
                        unmatched.append(raw)
                    fm.write(f"{row}\t{a}\t\t\n")
                else:
                    joined += 1
                    fm.write(f"{row}\t{a}\t{c}\t{c.split('.')[0]}\n")
                row += 1
            print(f"{os.path.basename(path)}: {row} rows, {time.time() - t0:.0f} s", flush=True)
    info = {"rows": n, "dim": d, "joined": joined, "join_rate": round(joined / n, 5), "duplicate_ids": dup,
            "unmatched_examples": unmatched, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(info), flush=True)
    json.dump(info, open(os.path.join(out, "arxiv.info.json"), "w"), indent=1)


if __name__ == "__main__":
    which, data, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    {"dbpedia": dbpedia, "dbpedia-terms": dbpedia_terms, "arxiv": arxiv}[which](data, out)
