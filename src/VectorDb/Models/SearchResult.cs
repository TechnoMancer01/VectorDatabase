namespace VectorDb.Models;

/// <summary>
/// A single result returned by a similarity search.
/// </summary>
/// <remarks>
/// Score semantics are determined by the similarity metric in use:
/// <list type="bullet">
///   <item><description>
///     <b>Cosine similarity</b> — higher is better (range: −1 to 1).
///   </description></item>
///   <item><description>
///     <b>Euclidean distance</b> — lower is better (range: 0 to ∞).
///   </description></item>
/// </list>
/// Callers must be aware of which metric is active when interpreting scores.
/// </remarks>
public sealed class SearchResult
{
    /// <summary>The matched vector entry.</summary>
    public VectorEntry Entry { get; }

    /// <summary>
    /// The similarity or distance score between the query and this entry.
    /// See the class-level remarks for score semantics per metric.
    /// </summary>
    public float Score { get; }

    /// <summary>
    /// Initialises a new <see cref="SearchResult"/>.
    /// </summary>
    /// <param name="entry">The matched entry.</param>
    /// <param name="score">The score for this match.</param>
    public SearchResult(VectorEntry entry, float score)
    {
        Entry = entry;
        Score = score;
    }
}
