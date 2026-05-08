using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Storage;

namespace VectorDb;

/// <summary>
/// The primary entry point for the vector database.
/// Composes a durable <see cref="IVectorStore"/> with a queryable
/// <see cref="IVectorIndex"/> behind a single, easy-to-use API.
/// </summary>
/// <remarks>
/// <para>
/// The store and index are kept in sync by this facade:
/// every mutating call (<see cref="Add"/>, <see cref="Remove"/>)
/// is applied to both layers atomically from the caller's perspective.
/// </para>
/// <para>
/// Persistence is explicit: call <see cref="Save"/> to flush to disk and
/// <see cref="Load"/> to reload from disk (which also rebuilds the index).
/// </para>
/// <para>
/// Thread safety is not provided. If concurrent reads and writes are needed,
/// wrap the public methods with a <c>ReaderWriterLockSlim</c>.
/// </para>
/// </remarks>
public sealed class VectorDatabase
{
    private readonly IVectorStore _store;
    private readonly IVectorIndex _index;

    /// <summary>
    /// Initialises a new <see cref="VectorDatabase"/> backed by the supplied
    /// store and index implementations.
    /// </summary>
    /// <param name="store">
    /// The durability layer. Responsible for persisting <see cref="VectorEntry"/>
    /// records to disk.
    /// </param>
    /// <param name="index">
    /// The query layer. Responsible for fast approximate nearest-neighbour search.
    /// </param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when either <paramref name="store"/> or <paramref name="index"/> is null.
    /// </exception>
    public VectorDatabase(IVectorStore store, IVectorIndex index)
    {
        ArgumentNullException.ThrowIfNull(store);
        ArgumentNullException.ThrowIfNull(index);

        _store = store;
        _index = index;
    }

    /// <summary>
    /// Gets the number of entries currently in the index.
    /// </summary>
    /// <remarks>
    /// Delegates to <see cref="IVectorIndex.Count"/>.
    /// Soft-deleted entries are excluded.
    /// </remarks>
    public int Count => _index.Count;

    /// <summary>
    /// Adds <paramref name="entry"/> to both the store and the index.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The store is upserted first so that a crash between the two operations
    /// leaves the durable layer ahead of the in-memory layer — a safe state that
    /// is corrected on the next <see cref="Load"/> call.
    /// </para>
    /// <para>
    /// If an entry with the same <see cref="VectorEntry.Id"/> already exists in
    /// the index, the index call is silently ignored (idempotent for HNSW).
    /// The store is always upserted.
    /// </para>
    /// </remarks>
    /// <param name="entry">The entry to add.</param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="entry"/> is null.
    /// </exception>
    public void Add(VectorEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);

        _store.Upsert(entry);
        _index.Insert(entry);
    }

    /// <summary>
    /// Removes the entry with the given <paramref name="id"/> from both the
    /// store and the index.
    /// </summary>
    /// <remarks>
    /// If <paramref name="id"/> does not exist in either layer, the call is a
    /// no-op for that layer — no exception is thrown.
    /// </remarks>
    /// <param name="id">The id of the entry to remove.</param>
    public void Remove(Guid id)
    {
        _store.Delete(id);
        _index.Remove(id);
    }

    /// <summary>
    /// Returns the <paramref name="topK"/> approximate nearest neighbours of
    /// <paramref name="query"/>.
    /// </summary>
    /// <remarks>
    /// Delegates directly to <see cref="IVectorIndex.Search"/>. Score semantics
    /// depend on the metric configured in the index.
    /// </remarks>
    /// <param name="query">The query vector.</param>
    /// <param name="topK">Maximum number of results to return. Defaults to 10.</param>
    /// <returns>
    /// An ordered list of the best matches, with at most <paramref name="topK"/> entries.
    /// </returns>
    public IReadOnlyList<SearchResult> Search(float[] query, int topK = 10)
        => _index.Search(query, topK);

    /// <summary>Returns all entries currently in the store.</summary>
    public IEnumerable<VectorEntry> GetAll() => _store.GetAll();

    /// <summary>
    /// Persists the current in-memory store contents to disk.
    /// </summary>
    /// <remarks>
    /// Delegates to <see cref="IVectorStore.Persist"/>. The index itself is not
    /// serialised; it is always rebuilt from the store on <see cref="Load"/>.
    /// </remarks>
    public void Save() => _store.Persist();

    /// <summary>
    /// Loads all entries from the store into memory and rebuilds the index.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The load sequence is:
    /// <list type="number">
    ///   <item><description>Call <see cref="IVectorStore.Load"/> to populate the store from disk.</description></item>
    ///   <item><description>Iterate <see cref="IVectorStore.GetAll"/> and insert each entry into the index.</description></item>
    /// </list>
    /// </para>
    /// <para>
    /// If the backing file does not exist, the store and index are left empty — no
    /// exception is thrown.
    /// </para>
    /// <para>
    /// <b>Important:</b> calling <see cref="Load"/> on an index that already
    /// contains entries will insert duplicates unless the index implementation
    /// handles idempotent inserts (HNSW does; FlatIndex performs an upsert).
    /// Callers that want a clean reload should use a fresh index instance.
    /// </para>
    /// </remarks>
    public void Load()
    {
        _store.Load();

        foreach (var entry in _store.GetAll())
            _index.Insert(entry);
    }
}
