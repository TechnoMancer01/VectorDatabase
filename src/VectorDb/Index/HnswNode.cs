namespace VectorDb.Index;

/// Internal graph node for the HNSW index.
/// Stores the vector and per-layer adjacency lists.
/// No XML docs — internal algorithm type per project conventions.
internal sealed class HnswNode
{
    public Guid Id { get; }

    /// The vector as stored in the index (may be pre-normalised by HnswIndex).
    public float[] Vector { get; }

    /// Adjacency lists indexed by layer. Connections[0] is the base layer (densest).
    /// The array length equals the number of layers this node participates in.
    public List<Guid>[] Connections { get; }

    /// The highest layer this node exists on (Connections.Length - 1).
    public int TopLayer => Connections.Length - 1;

    /// Soft-delete flag. When true the node is invisible to search and counts.
    /// Set by HnswIndex.Remove(); the node remains in _nodes to keep graph edges intact.
    public bool IsDeleted { get; set; }

    public HnswNode(Guid id, float[] vector, int layerCount)
    {
        Id = id;
        Vector = vector;
        Connections = new List<Guid>[layerCount];
        for (int i = 0; i < layerCount; i++)
            Connections[i] = new List<Guid>();
    }
}
