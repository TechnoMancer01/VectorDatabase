namespace VectorDb.Similarity;

/// <summary>
/// Computes a scalar similarity or distance score between two vectors.
/// </summary>
/// <remarks>
/// <para>
/// Implementations define both the arithmetic formula and the interpretation
/// of the returned score via <see cref="HigherIsBetter"/>.
/// </para>
/// <para>
/// Hot-path implementations should use <see cref="ReadOnlySpan{T}"/> parameters
/// and manual loops — do not use LINQ inside <see cref="Compute"/>.
/// </para>
/// </remarks>
public interface ISimilarityMetric
{
    /// <summary>
    /// Computes a score between vectors <paramref name="a"/> and <paramref name="b"/>.
    /// </summary>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector. Must be the same length as <paramref name="a"/>.</param>
    /// <returns>A scalar score whose direction is described by <see cref="HigherIsBetter"/>.</returns>
    float Compute(ReadOnlySpan<float> a, ReadOnlySpan<float> b);

    /// <summary>
    /// <c>true</c> if a higher score means more similar (e.g. cosine similarity);
    /// <c>false</c> if a lower score means more similar (e.g. Euclidean distance).
    /// </summary>
    bool HigherIsBetter { get; }
}
