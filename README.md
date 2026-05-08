# VectorDb

A vector database implemented from scratch in C# (.NET 8). Stores and searches vector embeddings using approximate nearest-neighbour search via a hand-written HNSW index, with binary file persistence, a brute-force correctness baseline, and a full test suite.

---

## Features

- **HNSW index** — Hierarchical Navigable Small World graph (Malkov & Yashunin 2018) built from scratch; no third-party ANN library
- **FlatIndex** — brute-force O(n×d) baseline used for correctness verification and benchmarking
- **Pluggable similarity metrics** — `CosineSimilarity` and `EuclideanDistance` via `ISimilarityMetric`
- **Binary file persistence** — compact custom format with `BinaryWriter`/`BinaryReader`; no JSON dependency
- **Soft-delete** — HNSW nodes are marked deleted without rebuilding graph edges
- **119 automated tests** — 112 unit tests + 7 integration tests, all passing
- **BenchmarkDotNet benchmarks** — `FlatIndex` vs `HnswIndex` across vector counts (1k / 10k / 100k) and dimensions (32 / 128 / 384)
- **GitHub Actions CI** — builds and runs the full test suite on every push and pull request

---

## Project Structure

```
VectorDatabase/
├── src/
│   └── VectorDb/                   # Core library
│       ├── Models/
│       │   ├── VectorEntry.cs      # Id, Vector, Metadata
│       │   └── SearchResult.cs     # Entry + similarity Score
│       ├── Similarity/
│       │   ├── ISimilarityMetric.cs
│       │   ├── CosineSimilarity.cs
│       │   └── EuclideanDistance.cs
│       ├── Index/
│       │   ├── IVectorIndex.cs
│       │   ├── FlatIndex.cs        # Brute-force baseline
│       │   └── HnswIndex.cs        # HNSW approximate index
│       ├── Storage/
│       │   ├── IVectorStore.cs
│       │   └── BinaryFileVectorStore.cs
│       └── VectorDatabase.cs       # Public facade
├── demo/
│   └── VectorDb.Demo/              # Console demo (see below)
├── tests/
│   ├── VectorDb.UnitTests/         # 112 xUnit tests
│   ├── VectorDb.IntegrationTests/  # 7 end-to-end tests
│   └── VectorDb.Benchmarks/        # BenchmarkDotNet benchmarks
├── .github/workflows/ci.yml
└── VectorDatabase.sln
```

---

## Requirements

- [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0)

---

## Quick Start

### Build

```bash
dotnet build
```

### Run the demo

The demo walks through five capabilities with no external dependencies:

```bash
dotnet run --project demo/VectorDb.Demo
```

**Demo sections:**

1. **Semantic similarity** — 8 concept vectors (Machine Learning, Jazz Music, Stock Markets, etc.) encoded in 8-D topic space
2. **Ranked search** — cosine similarity scores for a query vector close to "Machine Learning"
3. **Remove** — soft-deletes an entry and confirms it never appears in results
4. **Persistence round-trip** — saves to `demo_vectors.bin`, reloads into a fresh `VectorDatabase` instance, and verifies every ID, vector, and metadata entry is byte-identical
5. **HNSW vs FlatIndex at scale** — inserts 10,000 random 32-D vectors, times 200 search queries on each index, then computes recall@10 against the brute-force ground truth

### Run the tests

```bash
dotnet test --configuration Release --filter "Category!=Benchmark"
```

Expected output:

```
Passed!  - Failed: 0, Passed: 112  - VectorDb.UnitTests
Passed!  - Failed: 0, Passed:   7  - VectorDb.IntegrationTests
```

### Run the benchmarks

Benchmarks must be run in Release mode:

```bash
dotnet run --project tests/VectorDb.Benchmarks -c Release
```

BenchmarkDotNet will run `FlatSearch` and `HnswSearch` across all parameter combinations and write results to `BenchmarkDotNet.Artifacts/`.

---

## Usage

```csharp
using VectorDb;
using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;
using VectorDb.Storage;

var metric = new CosineSimilarity();
var store  = new BinaryFileVectorStore("vectors.bin");
var index  = new HnswIndex(metric, m: 16, efConstruction: 200, efSearch: 50);
var db     = new VectorDatabase(store, index);

// Add entries
var id = Guid.NewGuid();
db.Add(new VectorEntry(id, new float[] { 0.1f, 0.9f, 0.3f }, new() { ["label"] = "example" }));

// Search
var results = db.Search(query: new float[] { 0.1f, 0.8f, 0.4f }, topK: 5);
foreach (var r in results)
    Console.WriteLine($"{r.Score:F4}  {r.Entry.Metadata["label"]}");

// Persist and reload
db.Save();

var db2 = new VectorDatabase(new BinaryFileVectorStore("vectors.bin"), new HnswIndex(metric));
db2.Load(); // rebuilds the HNSW graph from the stored entries
```

---

## Architecture

### Separation of concerns

| Layer | Type | Responsibility |
|-------|------|----------------|
| Store | `IVectorStore` | Durable serialisation to disk |
| Index | `IVectorIndex` | Fast in-memory nearest-neighbour search |
| Facade | `VectorDatabase` | Keeps store and index in sync; single public API |

### HNSW implementation

The index follows the paper algorithm exactly:

- **Insert** — samples an insertion layer from an exponential distribution, wires bidirectional edges using `SelectNeighboursHeuristic` (Algorithm 4), and prunes over-connected nodes
- **Search** — greedy descent from the top layer, then a beam search (`SearchLayer`) at layer 0
- **Remove** — soft-delete via an `IsDeleted` flag; deleted nodes are skipped during graph traversal and excluded from results. Re-inserting a previously deleted ID un-deletes the node without rebuilding graph edges
- **Parameters** — `M` (16), `MMax0` (32), `efConstruction` (200), `efSearch` (50), all constructor-injected with sensible defaults

### Similarity metrics

Both metrics implement `ISimilarityMetric`:

| Metric | `HigherIsBetter` | Notes |
|--------|-----------------|-------|
| `CosineSimilarity` | `true` | Vectors are pre-normalised at insert time in HNSW |
| `EuclideanDistance` | `false` | Raw L2 distance |

HNSW stores distances internally (lower-is-better) and converts back to the caller's score convention in `Search` output.

### Binary file format

```
[int32]  record_count
foreach record:
    [int32]   id_byte_length
    [bytes]   id (UTF-8 Guid string)
    [int32]   dimension
    [float32] vector[0..dimension-1]
    [int32]   metadata_entry_count
    foreach metadata entry:
        [int32]  key_byte_length  [bytes]  key (UTF-8)
        [int32]  value_byte_length [bytes] value (UTF-8)
```

Writes are atomic: the new file is written to a `.tmp` path and renamed over the target to avoid corrupt reads on crash.

---

## CI

GitHub Actions runs on every push to `main` and on every pull request:

- Restores dependencies
- Builds in Release
- Runs all tests except benchmarks (`--filter "Category!=Benchmark"`)
- Uploads `.trx` test results as an artifact

See [.github/workflows/ci.yml](.github/workflows/ci.yml).

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| HNSW over KD-tree | KD-tree degrades to O(n) at high dimensions (curse of dimensionality); HNSW is the production-realistic ANN algorithm |
| No third-party ANN library | Built from scratch to demonstrate the algorithm |
| Binary file format over JSON | Compact, fast, no serialisation library dependency |
| Soft-delete on HNSW | Rebuilding all neighbour connections after a hard removal is expensive; soft-delete is the standard trade-off for read-heavy workloads |
| Graph is memory-only | HNSW graph is rebuilt from the store on `Load()`. Avoids serialising complex pointer structures; correctness is simpler to verify |
| `float` throughout | Real embedding models output `float32`; using `double` would waste memory and bandwidth |
