# Reproduce the snapshot comparison

Use Python 3.12 on Linux. Allow about 2 GiB of disk for the data and indexes in
addition to the Python environment. Run these commands from the repository
root. Each preparation command creates a new output directory.

```sh
python -m pip install '.[ann,dense]' 'usearch==2.26.6' 'sqlite-vec==0.1.9' \
    'chromadb==1.5.9' 'vectorlite-py==0.2.0' 'msgspec==0.23.0' h5py
curl -fLO https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
unzip -q scifact.zip
curl -fLO https://ann-benchmarks.com/glove-100-angular.hdf5

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
export ANONYMIZED_TELEMETRY=False TOKENIZERS_PARALLELISM=false TQDM_DISABLE=1
python benchmarks/snapshot/prepare.py scifact scifact results-scifact
python benchmarks/snapshot/prepare.py glove glove-100-angular.hdf5 results-glove
python benchmarks/snapshot/measure.py results-scifact results-glove > search.jsonl
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    python benchmarks/snapshot/workloads.py results-scifact scifact > workloads.jsonl
```

SciFact uses all 5,183 abstracts and 96 queries sampled from the test
judgments with seed 42. The encoder uses all-MiniLM-L6-v2 on CPU, a
128-token limit, no query prefix, and 384 output dimensions. Pass a model
directory with `--model` to use the same local files for preparation and
interactive search. The measured weights had SHA-256
`53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db`.
GloVe uses the first 100,000 training rows and the first 96 test rows
from ANN-Benchmarks. Four zero coordinates make the 100 dimensions fit
sqlite-vec's packed binary format. All engines receive the same padded vectors.
GloVe document text and titles are generated from row numbers.

Each engine returns ten IDs, distances or scores, and document data.
Chroma returns the text and title in its native result columns. Its timing
ends before the benchmark checks the reconstructed document. The exact
reference is ScryDB float cosine search. Recall@10 counts how many of
those ten IDs a method returns. The queries for this comparison already
have embeddings. The separate interactive workload also measures inference.

Use the median and 95th percentile of the 480 individual query times per
method in `search.jsonl`. For batches, take the median of the five elapsed
times for 96 queries. The harness warms every method and shuffles trial order.
Snapshot publication, index construction, model loading and the first query
are outside the search timers. Independent Chroma collections use search
depths 64 and 128. All three HNSW implementations use 16 neighbors and a
construction depth of 128. Vectorlite uses a resident graph and joins results
to the SQLite payload table.

`workloads.py` compares the default JSON decoder with `fast_json=False`
for stored document reads and JSONL ingestion. It checks indexed documents
and float vectors for both the SciFact corpus and 1,024 rows with embeddings.
It also checks returned hits or TREC bytes after the paired search trials.
It uses scratch copies for metadata writes and FTS compaction. It also
reports the one-time costs of encoding 16 queries and merging FTS segments.
