using VectorDb.Models;

namespace VectorDb.Storage;

/// <summary>
/// Defines a durable store for vector entries.
/// </summary>
/// <remarks>
/// <para>
/// The store is responsible for persistence only. Fast similarity search is
/// handled separately by <see cref="Index.IVectorIndex"/>.
/// </para>
/// <para>
/// Write operations (<see cref="Upsert"/>, <see cref="Delete"/>) mutate the
/// in-memory collection immediately but do <b>not</b> automatically flush to
/// the backing medium. Call <see cref="Persist"/> explicitly when durability
/// is required.
/// </para>
/// </remarks>
public interface IVectorStore
{
    /// <summary>
    /// Inserts <paramref name="entry"/> if its <c>Id</c> is not already present,
    /// or replaces the existing record if it is. Changes are in-memory only until
    /// <see cref="Persist"/> is called.
    /// </summary>
    /// <param name="entry">The entry to insert or update.</param>
    void Upsert(VectorEntry entry);

    /// <summary>
    /// Returns the entry with the given <paramref name="id"/>, or <c>null</c>
    /// if no such entry exists.
    /// </summary>
    /// <param name="id">The identifier to look up.</param>
    VectorEntry? Get(Guid id);

    /// <summary>
    /// Removes the entry with the given <paramref name="id"/> from the in-memory
    /// collection. Has no effect if the identifier does not exist.
    /// </summary>
    /// <param name="id">The identifier of the entry to remove.</param>
    void Delete(Guid id);

    /// <summary>Returns all entries currently held in memory.</summary>
    IEnumerable<VectorEntry> GetAll();

    /// <summary>
    /// Writes the entire in-memory collection to the backing medium,
    /// overwriting any previously persisted state.
    /// </summary>
    void Persist();

    /// <summary>
    /// Reads entries from the backing medium into memory, replacing the
    /// current in-memory collection. If the backing medium does not yet
    /// exist, the collection is left empty without throwing an exception.
    /// </summary>
    void Load();
}
