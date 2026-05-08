## Phase 1 — Models and Interfaces

### `VectorEntry`
- Properties: `Guid Id`, `float[] Vector`, `Dictionary<string, string> Metadata`
- `Metadata` defaults to an empty dictionary, never null.
- The `Vector` must not be null or empty; throw `ArgumentException` if violated.
- Provide a constructor that accepts all three fields.

### `SearchResult`
- Properties: `VectorEntry Entry`, `float Score`
- Score semantics depend on the metric used: higher is better for cosine similarity, lower is better for Euclidean distance. The consuming code must be aware which metric is in use.

### `IVectorIndex`
```csharp
public interface IVectorIndex
{
    void Insert(VectorEntry entry);
    void Remove(Guid id);
    IReadOnlyList<SearchResult> Search(float[] query, int topK);
    int Count { get; }
}
```

### `IVectorStore`
```csharp
public interface IVectorStore
{
    void Upsert(VectorEntry entry);
    VectorEntry? Get(Guid id);
    void Delete(Guid id);
    IEnumerable<VectorEntry> GetAll();
    void Persist();
    void Load();
}
```

The store and index are intentionally separate concerns:
- The **store** handles durability (disk I/O).
- The **index** handles fast querying (in-memory data structure).
- `VectorDatabase.cs` composes both behind a single facade.

---

## Phase 2 — Similarity Metrics

### `ISimilarityMetric`
```csharp
public interface ISimilarityMetric
{
    float Compute(ReadOnlySpan<float> a, ReadOnlySpan<float> b);
    bool HigherIsBetter { get; }
}
```

### `CosineSimilarity`
- Formula: `dot(A, B) / (|A| * |B|)`
- Pre-normalise vectors at insert time in any index that uses cosine similarity to reduce per-query cost.
- If either vector has zero magnitude, return 0f.
- Use `ReadOnlySpan<float>` and manual loops — do **not** use LINQ for inner loops.
- `HigherIsBetter = true`

### `EuclideanDistance`
- Formula: `sqrt(sum((A_i - B_i)^2))`
- `HigherIsBetter = false`

---

## Phase 3 — Storage (BinaryFileVectorStore)

### File Format
Use a custom binary format via `BinaryWriter` / `BinaryReader`. Do **not** use JSON serialisation for the primary store.

**File layout:**
```
[int32]  record_count
foreach record:
    [int32]   id_byte_length
    [bytes]   id (UTF-8 encoded Guid string)
    [int32]   dimension
    [float32] vector[0] .. vector[dimension-1]
    [int32]   metadata_entry_count
    foreach metadata entry:
        [int32]  key_byte_length
        [bytes]  key (UTF-8)
        [int32]  value_byte_length
        [bytes]  value (UTF-8)
```

### Behaviour
- `Persist()` writes the entire in-memory collection to disk, overwriting the file.
- `Load()` reads the file into memory. If the file does not exist, treat as empty (no exception).
- `Upsert()` updates the in-memory state only; call `Persist()` explicitly to flush.
- File path is injected via constructor. No static paths.

**Adjustable:** If SQLite persistence is preferred instead, implement a `SqliteVectorStore : IVectorStore` using `Microsoft.Data.Sqlite`. The schema stores `Id TEXT PRIMARY KEY`, `Vector BLOB`, and metadata as a JSON text column.

---

## Phase 4 — Flat Index (FlatIndex)

The flat index is the **correctness baseline**. All other index implementations must produce results consistent with this index (modulo approximation for HNSW).

### Behaviour
- Uses a `Dictionary<Guid, VectorEntry>` internally for O(1) insert and delete.
- `Search` iterates all entries, computes the metric against every vector, returns the top-K by score using a min-heap or `OrderBy` (correctness over performance here is acceptable).
- Thread safety is **not** required unless explicitly requested.

### Note on performance
`FlatIndex.Search` is O(n × d) per query, which is intentional. Its purpose is correctness verification and a benchmark baseline, not production throughput.

---

## Phase 5 — HNSW Index (HnswIndex)

Implement the Hierarchical Navigable Small World algorithm from scratch. Do **not** use a third-party HNSW library (e.g. HNSW.Net). The implementation should follow:

> Malkov, Y., Yashunin, D. (2018). "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs." IEEE TPAMI. https://arxiv.org/abs/1603.09320

Parameters (all constructor-injected, with sensible defaults):

| Parameter | Symbol in paper | Default | Effect |
|-----------|----------------|---------|--------|
| `M` | M | 16 | Max neighbours per node per layer |
| `MMax0` | M_max0 | 32 | Max neighbours at layer 0 (2×M) |
| `EfConstruction` | ef_construction | 200 | Candidate list size during insert |
| `EfSearch` | ef | 50 | Candidate list size during search |
| `Ml` | m_L | 1/ln(M) | Level generation normaliser |

---

### Phase 5.1 — Node Structure + Index Skeleton

**Deliverables:** `HnswNode.cs` and the scaffolded `HnswIndex.cs` (no algorithm logic yet).

**`HnswNode` (internal)**
```csharp
internal sealed class HnswNode
{
    public Guid Id { get; }
    public float[] Vector { get; }           // stored as-is; normalised externally if needed
    public List<Guid>[] Connections { get; } // one list per layer this node exists on
    public int TopLayer => Connections.Length - 1;
    public bool IsDeleted { get; set; }      // Phase 5.6 soft-delete flag
}
```

**`HnswIndex` skeleton**
- Fields: `_nodes` (`Dictionary<Guid, HnswNode>`), `_entryPointId` (`Guid?`), `_metric`, and all constructor parameters.
- A private `Distance(float[] a, float[] b)` helper that converts `ISimilarityMetric.Compute` to a lower-is-better distance (`1f - similarity` for cosine, direct result for Euclidean).
- A private `Normalise(float[])` helper for pre-normalisation when the metric is cosine (`HigherIsBetter == true`).
- `Count` property returns the number of non-deleted nodes.
- `Insert`, `Remove`, and `Search` all throw `NotImplementedException` at this stage.

**Verification:** Solution builds. No tests yet.

---

### Phase 5.2 — SearchLayer Subroutine

**Deliverable:** Private `SearchLayer(float[] query, Guid entryId, int ef, int layer)` method on `HnswIndex`.

**Algorithm:**
1. Initialise a `HashSet<Guid> visited` containing `entryId`.
2. Compute `d = Distance(query, entryNode.Vector)`.
3. Push `(entryId, d)` onto `candidates` (min-heap — `PriorityQueue<Guid, float>` keyed by distance ascending).
4. Push `(entryId, d)` onto `found` (max-heap — `PriorityQueue<Guid, float>` keyed by **negated** distance so the worst/furthest is at the top).
5. Loop until `candidates` is empty:
   - Dequeue the closest candidate `(c, dC)`.
   - If `found.Count == ef`, peek at the worst in `found` (`dWorst`). If `dC > dWorst`, break early.
   - For each non-deleted neighbour `n` of `c` at `layer`:
     - If already visited, skip.
     - Mark visited, compute `dN = Distance(query, n.Vector)`.
     - If `found.Count < ef` or `dN < dWorst`: enqueue `n` onto both heaps; if `found.Count > ef`, dequeue from `found`.
6. Return all items in `found` as `List<(Guid id, float distance)>`.

**Verification:** Unit test — `SearchLayer` on a hand-crafted 5-node graph returns the correct closest neighbour.

---

### Phase 5.3 — Heuristic Neighbour Selection (Algorithm 4)

**Deliverable:** Private `SelectNeighboursHeuristic(float[] query, IEnumerable<(Guid, float)> candidates, int M)` method on `HnswIndex`.

**Algorithm (paper Algorithm 4):**
1. Sort candidates ascending by distance from `query`.
2. Maintain a `selected` list (initially empty).
3. For each candidate `e` in order:
   - Compute `dE = Distance(query, e.Vector)`.
   - Accept `e` only if `dE` is less than the distance from `e` to every node already in `selected`.
   - If accepted, add to `selected`; stop when `selected.Count == M`.
4. Return `selected`.

**Why this matters:** Simple nearest-neighbour selection (Algorithm 3) would create a star topology around one dense cluster. The heuristic ensures diverse, long-range connections — the "small world" property.

**Verification:** Unit test — given a known set of candidates clustered in two groups, the heuristic picks one from each group rather than all from the closest cluster.

---

### Phase 5.4 — Insert Algorithm

**Deliverable:** `Insert(VectorEntry entry)` fully implemented on `HnswIndex`.

**Algorithm:**
1. If `entry.Id` already exists in `_nodes`, return (idempotent).
2. Pre-normalise the vector if `_metric.HigherIsBetter` (cosine path).
3. Generate insertion layer `l = (int)Math.Floor(-Math.Log(_rng.NextDouble()) * _ml)`.
4. Build `HnswNode` with `l + 1` connection lists; add to `_nodes`.
5. If the graph was empty, set as entry point and return.
6. **Greedy descent above layer `l`:** starting from the current entry point at the top layer, at each layer above `l` run a single-element greedy step (find the closest neighbour of the current node, advance if it's closer than current).
7. **Wiring layers `l` down to 0:** for each layer `lc` from `l` to `0`:
   - Run `SearchLayer` with `ef = EfConstruction` to get candidates.
   - Run `SelectNeighboursHeuristic` with `M = (lc == 0 ? MMax0 : M)` to pick neighbours.
   - Add bidirectional connections.
   - Prune each neighbour's connection list if it now exceeds the layer cap using `SelectNeighboursHeuristic`.
   - Use the candidates as the entry set for the next layer down.
8. If `l > entryPoint.TopLayer`, update the global entry point to the new node.

**Verification:** Insert 10 known vectors; assert `Count == 10` and a spot-check search returns the expected top-1.

---

### Phase 5.5 — Search Algorithm

**Deliverable:** `Search(float[] query, int topK)` fully implemented on `HnswIndex`.

**Algorithm:**
1. Return empty list if the index is empty or `topK <= 0`.
2. Pre-normalise the query if `_metric.HigherIsBetter`.
3. Greedy descent from the entry point's top layer down to layer 1: at each layer, find the single closest neighbour and advance.
4. At layer 0, run `SearchLayer` with `ef = max(EfSearch, topK)`.
5. Sort the results by distance ascending, take the top-K.
6. Convert each result back to a `SearchResult`: score = similarity (`1f - distance` for cosine, raw distance for Euclidean).
7. Return the list ordered best-first.

**Verification:** Insert the same 50 vectors into both `FlatIndex` and `HnswIndex`; assert top-1 from each index matches for a set of random queries.

---

### Phase 5.6 — Remove (Soft-Delete)

**Deliverable:** `Remove(Guid id)` implemented on `HnswIndex`.

**Approach:** Soft-delete via the `IsDeleted` flag on `HnswNode`. Soft-delete is the standard choice here because rebuilding all neighbour connections after a hard removal is expensive and complex to implement correctly.

**Behaviour:**
- Set `node.IsDeleted = true` on the target node.
- Soft-deleted nodes are skipped in `SearchLayer` when expanding neighbours and are never returned in `Search` results.
- `Count` excludes deleted nodes.
- If the deleted node is the current entry point, scan `_nodes` for the next non-deleted node and promote it. If no non-deleted node exists, set `_entryPointId = null`.

**Trade-off recorded in decision log:** Soft-delete leaves stale edges in the graph. For read-heavy workloads with rare deletes this is acceptable. A `Rebuild()` method that re-inserts all live nodes could be added later to compact the graph.

**Verification:** Insert 20 vectors, remove 5, assert none of the 5 appear in any search result.

---

### Cross-cutting notes for all sub-phases

- **Similarity in HNSW:** always convert to distance internally (`1f - cosine` or raw Euclidean). Convert back to similarity score only in `Search` output.
- **Thread safety:** not required. Add `// NOTE: place ReaderWriterLockSlim here for concurrent access` at the top of any mutating method.
- **Serialisation:** graph state is memory-only. Rebuild from store on startup.

---

## Phase 6 — VectorDatabase Facade

`VectorDatabase` is the single public entry point for consuming code.

```csharp
public sealed class VectorDatabase
{
    public VectorDatabase(IVectorStore store, IVectorIndex index) { }

    public void Add(VectorEntry entry);
    public void Remove(Guid id);
    public IReadOnlyList<SearchResult> Search(float[] query, int topK = 10);
    public void Save();
    public void Load();
    public int Count { get; }
}
```

- `Add` calls both `store.Upsert` and `index.Insert`.
- `Remove` calls both `store.Delete` and `index.Remove`.
- `Load` calls `store.Load()`, then re-inserts all entries from `store.GetAll()` into the index.
- `Save` calls `store.Persist()`.

---

## Phase 7 — Unit Tests

Use xUnit. No Moq or mocking frameworks unless the test genuinely requires it. Prefer concrete in-memory implementations.

### Similarity Tests (`SimilarityTests.cs`)
- Identical vectors → cosine = 1.0
- Orthogonal vectors → cosine = 0.0
- Opposite vectors → cosine = -1.0
- Zero vector → cosine = 0.0 (not NaN, not exception)
- Verify Euclidean distance between identical vectors = 0.0
- Verify triangle inequality holds for a known triple

### Flat Index Tests (`FlatIndexTests.cs`)
- Insert one vector, search returns it as top-1
- Insert N vectors with known distances, assert top-K are returned in correct ranked order
- Remove a vector, assert it no longer appears in search results
- `Count` reflects inserts and removes correctly
- Empty index search returns empty list (no exception)
- topK > Count returns all results without error

### HNSW Index Tests (`HnswIndexTests.cs`)
Use the `FlatIndex` as a correctness oracle.

- Insert the same set of vectors into both a `FlatIndex` and an `HnswIndex`.
- For a set of query vectors, assert that the HNSW top-1 result matches the flat index top-1 result (exact match expected for small datasets where approximation has no effect).
- For larger datasets (e.g., 1000 vectors, 32 dimensions), assert recall@10 ≥ 0.90 (i.e. 9 out of 10 HNSW results appear in the flat index top-10).
- Test that removing a vector from HNSW causes it to not appear in subsequent search results.

### Persistence Tests (`PersistenceTests.cs`)
- Write N vectors to a temp file path, reload from that path, assert all entries are equal by value.
- Assert that a missing file on Load produces an empty store (no exception).
- Assert that vectors with metadata round-trip correctly.
- Clean up temp files in `IDisposable` teardown.

---

## Phase 8 — Integration Tests

File: `EndToEndTests.cs`

- Full pipeline: construct `VectorDatabase` with `BinaryFileVectorStore` + `HnswIndex`, add vectors, save, construct a new instance, load, search — assert results are consistent.
- Use `[Collection("NoDiskParallelism")]` to prevent concurrent file access across tests.
- Use `System.IO.Path.GetTempFileName()` for test file paths; delete in `IDisposable`.

---

## Phase 9 — Benchmarks

File: `SearchBenchmarks.cs`  
Attribute the class with `[MemoryDiagnoser]`.

```csharp
[Params(1_000, 10_000, 100_000)]
public int VectorCount { get; set; }

[Params(32, 128, 384)]
public int Dimensions { get; set; }
```

Benchmarks to include:
- `FlatSearch` — baseline
- `HnswSearch` — primary benchmark

Global setup (`[GlobalSetup]`): generate `VectorCount` random unit vectors of size `Dimensions`, insert into both indexes.

**Do not run benchmarks in CI.** Tag benchmark test projects with `<IsPackable>false</IsPackable>` and exclude them from `dotnet test` in the CI workflow using `--filter "Category!=Benchmark"`. Benchmark results should be run locally and committed to a `BenchmarkResults/` folder as markdown artifacts if desired.

---

## Phase 10 — GitHub Actions CI

File: `.github/workflows/ci.yml`

```yaml
name: CI

on:
  push:
    branches: [ main ]
  pull_request:

jobs:
  build-and-test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-dotnet@v4
        with:
          dotnet-version: '8.0.x'

      - name: Restore
        run: dotnet restore

      - name: Build
        run: dotnet build --configuration Release --no-restore

      - name: Test
        run: >
          dotnet test
          --configuration Release
          --no-build
          --filter "Category!=Benchmark"
          --logger "trx;LogFileName=results.trx"
          --results-directory ./TestResults

      - name: Upload test results
        uses: actions/upload-artifact@v4
        if: always()
        with:
          name: test-results
          path: "**/*.trx"
```

**Adjustable:** Add a code coverage step using `--collect "XPlat Code Coverage"` and the `coverlet` package if coverage reporting is desired.

---

## Embedding Mocking

Real AI model calls are not required. Use the following helper when test data or demo data is needed:

```csharp
public static class MockEmbedding
{
    private static readonly Random _rng = new(42);

    /// Returns a random unit vector of the given dimension.
    public static float[] Random(int dimensions)
    {
        var v = Enumerable.Range(0, dimensions)
            .Select(_ => (float)(_rng.NextDouble() * 2 - 1))
            .ToArray();
        return Normalise(v);
    }

    /// Returns a unit vector with a spike at the given index (useful for deterministic tests).
    public static float[] OneHot(int dimensions, int index)
    {
        var v = new float[dimensions];
        v[index] = 1f;
        return v;
    }

    private static float[] Normalise(float[] v)
    {
        var mag = MathF.Sqrt(v.Sum(x => x * x));
        return mag == 0f ? v : v.Select(x => x / mag).ToArray();
    }
}
```

---

## General Coding Conventions

- Use `float` (not `double`) for all vector arithmetic. Real embedding models output `float32`.
- Prefer `ReadOnlySpan<float>` in hot paths over `IEnumerable<float>` or `float[]` parameters.
- All public types must have XML doc comments on public members.
- Internal algorithm types (e.g., `HnswNode`) do not require XML docs.
- No third-party vector math libraries (e.g. MathNet). All SIMD or arithmetic code is written manually.
- No use of `dynamic` or reflection.
- Target `<Nullable>enable</Nullable>` and `<ImplicitUsings>enable</ImplicitUsings>` in all project files.
- Priority queues should use `System.Collections.Generic.PriorityQueue<TElement, TPriority>`.