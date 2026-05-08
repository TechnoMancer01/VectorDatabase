using VectorDb.Models;

namespace VectorDb.Index;

/// <summary>
/// Defines an in-memory index that supports fast vector similarity search.
/// </summary>
/// <remarks>
/// <para>
/// The index is responsible for query performance only. Durability (persistence
/// to disk) is handled separately by <see cref="Storage.IVectorStore"/>.
/// </para>
/// <para>
/// Thread safety is not required by this contract. Implementations that need
/// concurrent access should document their own synchronisation strategy.
/// </para>
/// </remarks>
public interface IVectorIndex
{
    /// <summary>Inserts an entry into the index.</summary>
    /// <param name="entry">The entry to insert.</param>
    void Insert(VectorEntry entry);

    /// <summary>Removes the entry with the given <paramref name="id"/> from the index.</summary>
    /// <param name="id">The identifier of the entry to remove.</param>
    void Remove(Guid id);

    /// <summary>
    /// Returns the <paramref name="topK"/> most similar entries to the query vector.
    /// </summary>
    /// <param name="query">The query vector. Must have the same dimension as indexed vectors.</param>
    /// <param name="topK">Maximum number of results to return.</param>
    /// <returns>
    /// A list of at most <paramref name="topK"/> results, ordered from best to worst score.
    /// Returns an empty list if the index is empty.
    /// </returns>
    IReadOnlyList<SearchResult> Search(float[] query, int topK);

    /// <summary>Gets the number of entries currently held in the index.</summary>
    int Count { get; }
}
