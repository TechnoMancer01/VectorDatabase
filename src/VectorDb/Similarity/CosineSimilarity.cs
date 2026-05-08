namespace VectorDb.Similarity;

/// <summary>
/// Computes cosine similarity between two vectors.
/// </summary>
/// <remarks>
/// <para>
/// Formula: <c>dot(A, B) / (|A| × |B|)</c>
/// </para>
/// <para>
/// The dot product and both magnitudes are accumulated in a single loop to
/// minimise memory reads. Vectors need not be pre-normalised when using this
/// class directly, but index implementations may choose to normalise at insert
/// time so that each query only requires a dot product (magnitude = 1).
/// </para>
/// <para>
/// If either input has zero magnitude, <see cref="Compute"/> returns <c>0f</c>
/// rather than <c>NaN</c> or throwing.
/// </para>
/// </remarks>
public sealed class CosineSimilarity : ISimilarityMetric
{
    /// <inheritdoc/>
    /// <remarks>Higher scores (closer to 1) indicate greater similarity.</remarks>
    public bool HigherIsBetter => true;

    /// <summary>
    /// Returns the cosine similarity of <paramref name="a"/> and <paramref name="b"/>.
    /// Result is in [−1, 1]. Returns <c>0f</c> if either vector has zero magnitude.
    /// </summary>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector. Must be the same length as <paramref name="a"/>.</param>
    public float Compute(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float dot = 0f;
        float magA = 0f;
        float magB = 0f;

        for (int i = 0; i < a.Length; i++)
        {
            dot  += a[i] * b[i];
            magA += a[i] * a[i];
            magB += b[i] * b[i];
        }

        magA = MathF.Sqrt(magA);
        magB = MathF.Sqrt(magB);

        if (magA == 0f || magB == 0f)
            return 0f;

        return dot / (magA * magB);
    }
}
