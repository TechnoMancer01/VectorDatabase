namespace VectorDb.Models;

/// <summary>
/// Represents a single record stored in the vector database.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="Vector"/> stores the raw embedding as supplied by the caller.
/// Pre-normalisation for similarity metrics is the responsibility of the
/// index implementation, not this model.
/// </para>
/// <para>
/// <see cref="Metadata"/> is never null; if none is supplied the property
/// defaults to an empty dictionary.
/// </para>
/// </remarks>
public sealed class VectorEntry
{
    /// <summary>Unique identifier for this entry.</summary>
    public Guid Id { get; }

    /// <summary>
    /// The vector embedding. Must contain at least one element.
    /// </summary>
    public float[] Vector { get; }

    /// <summary>
    /// Arbitrary key/value metadata attached to this entry.
    /// Never null; defaults to an empty dictionary.
    /// </summary>
    public Dictionary<string, string> Metadata { get; }

    /// <summary>
    /// Initialises a new <see cref="VectorEntry"/>.
    /// </summary>
    /// <param name="id">Unique identifier.</param>
    /// <param name="vector">The embedding vector. Must be non-null and non-empty.</param>
    /// <param name="metadata">
    /// Optional key/value metadata. Pass <c>null</c> to use an empty dictionary.
    /// </param>
    /// <exception cref="ArgumentException">
    /// Thrown when <paramref name="vector"/> is null or has zero length.
    /// </exception>
    public VectorEntry(Guid id, float[] vector, Dictionary<string, string>? metadata = null)
    {
        if (vector is null || vector.Length == 0)
            throw new ArgumentException("Vector must be non-null and contain at least one element.", nameof(vector));

        Id = id;
        Vector = vector;
        Metadata = metadata ?? new Dictionary<string, string>();
    }
}
