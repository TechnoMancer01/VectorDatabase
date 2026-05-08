namespace VectorDb.Similarity;

/// <summary>
/// Computes the Euclidean (L2) distance between two vectors.
/// </summary>
/// <remarks>
/// <para>
/// Formula: <c>sqrt( sum( (A_i − B_i)² ) )</c>
/// </para>
/// <para>
/// A distance of 0 means the vectors are identical. Lower values indicate
/// greater similarity, so <see cref="HigherIsBetter"/> is <c>false</c>.
/// </para>
/// </remarks>
public sealed class EuclideanDistance : ISimilarityMetric
{
    /// <inheritdoc/>
    /// <remarks>Lower scores indicate greater similarity for Euclidean distance.</remarks>
    public bool HigherIsBetter => false;

    /// <summary>
    /// Returns the Euclidean distance between <paramref name="a"/> and <paramref name="b"/>.
    /// Result is in [0, ∞). Returns <c>0f</c> for identical vectors.
    /// </summary>
    /// <param name="a">First vector.</param>
    /// <param name="b">Second vector. Must be the same length as <paramref name="a"/>.</param>
    public float Compute(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float sum = 0f;

        for (int i = 0; i < a.Length; i++)
        {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }

        return MathF.Sqrt(sum);
    }
}
