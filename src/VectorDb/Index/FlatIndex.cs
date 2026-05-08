using VectorDb.Models;
using VectorDb.Similarity;

namespace VectorDb.Index;

/// <summary>
/// A brute-force linear-scan index that scores every stored vector against the
/// query on each <see cref="Search"/> call. O(n × d) per query.
/// </summary>
/// <remarks>
/// <para>
/// This index is the correctness baseline. All other index implementations
/// must produce results consistent with this one (modulo approximation).
/// </para>
/// <para>
/// Thread safety is not provided. If concurrent access is needed, wrap
/// <see cref="Search"/> calls in a read lock and <see cref="Insert"/> /
/// <see cref="Remove"/> calls in a write lock using a
/// <c>ReaderWriterLockSlim</c>.
/// </para>
/// </remarks>
public sealed class FlatIndex : IVectorIndex
{
    private readonly Dictionary<Guid, VectorEntry> _entries = new();
    private readonly ISimilarityMetric _metric;

    /// <summary>
    /// Initialises a new <see cref="FlatIndex"/> using the given similarity metric.
    /// </summary>
    /// <param name="metric">The metric used to score candidates during search.</param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="metric"/> is <c>null</c>.
    /// </exception>
    public FlatIndex(ISimilarityMetric metric)
    {
        ArgumentNullException.ThrowIfNull(metric);
        _metric = metric;
    }

    /// <inheritdoc/>
    public int Count => _entries.Count;

    /// <inheritdoc/>
    /// <remarks>
    /// If an entry with the same <see cref="VectorEntry.Id"/> already exists it
    /// is silently replaced (upsert semantics).
    /// </remarks>
    public void Insert(VectorEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        _entries[entry.Id] = entry;
    }

    /// <inheritdoc/>
    /// <remarks>Has no effect if <paramref name="id"/> is not present.</remarks>
    public void Remove(Guid id) => _entries.Remove(id);

    /// <inheritdoc/>
    /// <remarks>
    /// Scores every stored entry against <paramref name="query"/> using the
    /// injected <see cref="ISimilarityMetric"/>, then returns the best
    /// <paramref name="topK"/> results ordered from best to worst.
    /// Returns an empty list when the index is empty or <paramref name="topK"/>
    /// is zero or negative.
    /// </remarks>
    public IReadOnlyList<SearchResult> Search(float[] query, int topK)
    {
        if (_entries.Count == 0 || topK <= 0)
            return Array.Empty<SearchResult>();

        // Score all entries. float[] implicitly converts to ReadOnlySpan<float>
        // satisfying the hot-path convention; the metric handles the inner loop.
        var scored = _entries.Values
            .Select(e => new SearchResult(e, _metric.Compute(e.Vector, query)));

        // Order direction is determined by the metric: higher is better for
        // cosine similarity, lower is better for Euclidean distance.
        var ordered = _metric.HigherIsBetter
            ? scored.OrderByDescending(r => r.Score)
            : scored.OrderBy(r => r.Score);

        return ordered.Take(topK).ToList();
    }
}
