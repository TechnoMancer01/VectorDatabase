using BenchmarkDotNet.Attributes;
using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;

/// <summary>
/// Benchmarks comparing <see cref="FlatIndex"/> (brute-force O(n*d)) against
/// <see cref="HnswIndex"/> (approximate O(log n)) for a top-10 nearest-neighbour
/// search at various dataset sizes and embedding dimensions.
/// </summary>
/// <remarks>
/// Run in Release mode only. Do NOT run via <c>dotnet test</c>; use:
///   <c>dotnet run --project tests/VectorDb.Benchmarks -c Release</c>
/// </remarks>
[MemoryDiagnoser]
public class SearchBenchmarks
{
    // ------------------------------------------------------------------ //
    //  Parameters                                                          //
    // ------------------------------------------------------------------ //

    /// <summary>Total number of vectors inserted into each index before benchmarking.</summary>
    [Params(1_000, 10_000, 100_000)]
    public int VectorCount { get; set; }

    /// <summary>Embedding dimensionality (matches common model output sizes).</summary>
    [Params(32, 128, 384)]
    public int Dimensions { get; set; }

    // ------------------------------------------------------------------ //
    //  State                                                               //
    // ------------------------------------------------------------------ //

    private FlatIndex _flat = null!;
    private HnswIndex _hnsw = null!;

    /// <summary>Pre-computed query vector, reused across all iterations.</summary>
    private float[] _query = null!;

    // ------------------------------------------------------------------ //
    //  Setup                                                               //
    // ------------------------------------------------------------------ //

    /// <summary>
    /// Generates <see cref="VectorCount"/> random unit vectors of size
    /// <see cref="Dimensions"/> and inserts them into both indexes.
    /// Also generates the query vector used during the benchmark iterations.
    /// </summary>
    [GlobalSetup]
    public void Setup()
    {
        var rng    = new Random(42);
        var metric = new CosineSimilarity();

        _flat = new FlatIndex(metric);
        _hnsw = new HnswIndex(
            metric,
            m: 16, mMax0: 32,
            efConstruction: 200, efSearch: 50,
            seed: 42);

        for (int i = 0; i < VectorCount; i++)
        {
            var entry = new VectorEntry(Guid.NewGuid(), RandomUnitVector(Dimensions, rng));
            _flat.Insert(entry);
            _hnsw.Insert(entry);
        }

        _query = RandomUnitVector(Dimensions, rng);
    }

    // ------------------------------------------------------------------ //
    //  Benchmarks                                                          //
    // ------------------------------------------------------------------ //

    /// <summary>
    /// Brute-force O(n × d) search. Acts as the correctness and speed baseline.
    /// </summary>
    [Benchmark(Baseline = true)]
    public IReadOnlyList<SearchResult> FlatSearch() => _flat.Search(_query, topK: 10);

    /// <summary>
    /// HNSW approximate nearest-neighbour search. Expected to be significantly
    /// faster than <see cref="FlatSearch"/> for large <see cref="VectorCount"/>.
    /// </summary>
    [Benchmark]
    public IReadOnlyList<SearchResult> HnswSearch() => _hnsw.Search(_query, topK: 10);

    // ------------------------------------------------------------------ //
    //  Helpers                                                             //
    // ------------------------------------------------------------------ //

    private static float[] RandomUnitVector(int dimensions, Random rng)
    {
        var v      = new float[dimensions];
        float sumSq = 0f;
        for (int i = 0; i < dimensions; i++)
        {
            v[i]   = (float)(rng.NextDouble() * 2.0 - 1.0);
            sumSq += v[i] * v[i];
        }
        float mag = MathF.Sqrt(sumSq);
        for (int i = 0; i < dimensions; i++)
            v[i] /= mag;
        return v;
    }
}
