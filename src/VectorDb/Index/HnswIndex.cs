using VectorDb.Models;
using VectorDb.Similarity;

namespace VectorDb.Index;

/// <summary>
/// An approximate nearest-neighbour index based on the Hierarchical Navigable
/// Small World (HNSW) graph algorithm.
/// </summary>
/// <remarks>
/// <para>
/// Implementation follows: Malkov &amp; Yashunin (2018),
/// "Efficient and robust approximate nearest neighbor search using Hierarchical
/// Navigable Small World graphs", IEEE TPAMI.
/// https://arxiv.org/abs/1603.09320
/// </para>
/// <para>
/// The index converts every similarity score to a lower-is-better distance at
/// its boundary via <see cref="Distance"/>. Results are converted back to the
/// caller-facing score convention in <see cref="Search"/>.
/// </para>
/// <para>
/// Graph state is held in memory only. Rebuild the index by re-inserting all
/// entries from the backing <see cref="Storage.IVectorStore"/> on startup.
/// </para>
/// <para>
/// Thread safety: not provided. If concurrent reads and writes are needed,
/// wrap the public methods with a <c>ReaderWriterLockSlim</c>.
/// </para>
/// </remarks>
public sealed class HnswIndex : IVectorIndex
{
    // ------------------------------------------------------------------ //
    //  Graph state                                                         //
    // ------------------------------------------------------------------ //

    // internal so unit tests can seed a hand-crafted graph for SearchLayer verification.
    internal readonly Dictionary<Guid, HnswNode> _nodes = new();
    internal Guid? _entryPointId;

    // Parallel store of the original (un-normalised) VectorEntry supplied by the caller.
    // Required so Search can populate SearchResult.Entry with the original data, including
    // metadata and the raw vector rather than the potentially pre-normalised copy in HnswNode.
    private readonly Dictionary<Guid, VectorEntry> _entries = new();

    // ------------------------------------------------------------------ //
    //  Algorithm parameters                                                //
    // ------------------------------------------------------------------ //

    private readonly ISimilarityMetric _metric;

    /// <summary>Max neighbours per node per layer above layer 0.</summary>
    private readonly int _m;

    /// <summary>Max neighbours at layer 0 (typically 2 × M).</summary>
    private readonly int _mMax0;

    /// <summary>Candidate list size during graph construction (ef_construction).</summary>
    private readonly int _efConstruction;

    /// <summary>Candidate list size during search (ef).</summary>
    private readonly int _efSearch;

    /// <summary>
    /// Level-generation normaliser (m_L = 1 / ln(M)).
    /// Stored as double to preserve the precision of Math.Log.
    /// </summary>
    private readonly double _ml;

    /// <summary>Random number generator used for level assignment during Insert.</summary>
    private readonly Random _rng;

    // ------------------------------------------------------------------ //
    //  Constructor                                                         //
    // ------------------------------------------------------------------ //

    /// <summary>
    /// Initialises a new <see cref="HnswIndex"/> with the given metric and
    /// optional algorithm parameters.
    /// </summary>
    /// <param name="metric">
    /// The similarity or distance metric. Used to compute distances between vectors.
    /// </param>
    /// <param name="m">
    /// Maximum number of bidirectional connections per node per layer (M in the paper).
    /// Default: 16.
    /// </param>
    /// <param name="mMax0">
    /// Maximum connections at layer 0 (M_max0 in the paper). Default: 32 (2 × M).
    /// </param>
    /// <param name="efConstruction">
    /// Size of the dynamic candidate list during insertion (ef_construction). Default: 200.
    /// </param>
    /// <param name="efSearch">
    /// Size of the dynamic candidate list during search (ef). Default: 50.
    /// </param>
    /// <param name="seed">
    /// Optional seed for the internal random number generator. Supply a fixed value
    /// for reproducible graphs (useful in tests). Defaults to a time-based seed.
    /// </param>
    /// <exception cref="ArgumentNullException">
    /// Thrown when <paramref name="metric"/> is <c>null</c>.
    /// </exception>
    public HnswIndex(
        ISimilarityMetric metric,
        int m = 16,
        int mMax0 = 32,
        int efConstruction = 200,
        int efSearch = 50,
        int? seed = null)
    {
        ArgumentNullException.ThrowIfNull(metric);

        _metric        = metric;
        _m             = m;
        _mMax0         = mMax0;
        _efConstruction = efConstruction;
        _efSearch      = efSearch;
        _ml            = 1.0 / Math.Log(m);
        _rng           = seed.HasValue ? new Random(seed.Value) : new Random();
    }

    // ------------------------------------------------------------------ //
    //  IVectorIndex — public surface                                       //
    // ------------------------------------------------------------------ //

    /// <summary>
    /// Gets the number of non-deleted entries currently held in the index.
    /// </summary>
    public int Count => _nodes.Values.Count(n => !n.IsDeleted);

    /// <summary>
    /// Inserts <paramref name="entry"/> into the HNSW graph.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Implements Algorithm 1 of Malkov &amp; Yashunin (2018).
    /// The insertion layer is sampled from a geometric distribution using
    /// the level normaliser <c>m_L = 1 / ln(M)</c>.
    /// </para>
    /// <para>
    /// If an entry with the same <see cref="VectorEntry.Id"/> already exists, the
    /// call is silently ignored (idempotent).
    /// </para>
    /// </remarks>
    public void Insert(VectorEntry entry)
    {
        // NOTE: place ReaderWriterLockSlim write-lock here for concurrent access.
        ArgumentNullException.ThrowIfNull(entry);

        // Idempotent: ignore duplicate ids. If the node was previously soft-deleted,
        // un-delete it so it becomes visible again without rebuilding graph edges.
        if (_nodes.TryGetValue(entry.Id, out var existing))
        {
            existing.IsDeleted = false;
            return;
        }

        // Pre-normalise for cosine similarity so Distance() reduces to 1 - dot product.
        float[] vector = _metric.HigherIsBetter ? Normalise(entry.Vector) : entry.Vector;

        // Sample insertion layer: l = floor(-ln(U) * m_L), U ~ Uniform(0, 1).
        // Guard against U = 0.0 (extremely rare) which produces -ln(0) = +Infinity and
        // an overflow on the int cast.
        double u = _rng.NextDouble();
        if (u == 0.0) u = double.Epsilon;
        int insertionLayer = (int)Math.Floor(-Math.Log(u) * _ml);

        var newNode = new HnswNode(entry.Id, vector, insertionLayer + 1);
        _nodes[entry.Id] = newNode;
        _entries[entry.Id] = entry; // keep the original (un-normalised) entry for Search results

        // First node ever: set as entry point and return; no connections to wire.
        if (_entryPointId is null)
        {
            _entryPointId = entry.Id;
            return;
        }

        Guid currentEntry = _entryPointId.Value;
        int topLayer = _nodes[currentEntry].TopLayer;

        // ----------------------------------------------------------------
        // Phase 1 — Greedy descent above insertionLayer (ef = 1 per layer).
        // No connections are made here; we are only finding the best entry
        // point to use when wiring starts.
        // ----------------------------------------------------------------
        for (int lc = topLayer; lc > insertionLayer; lc--)
        {
            var w = SearchLayer(vector, currentEntry, ef: 1, layer: lc);
            if (w.Count > 0)
                currentEntry = w.MinBy(r => r.distance).id;
        }

        // ----------------------------------------------------------------
        // Phase 2 — Wire the new node into layers min(topLayer, l) … 0.
        // ----------------------------------------------------------------
        for (int lc = Math.Min(topLayer, insertionLayer); lc >= 0; lc--)
        {
            int cap = lc == 0 ? _mMax0 : _m;

            // Collect up to _efConstruction candidates via beam search.
            var w = SearchLayer(vector, currentEntry, ef: _efConstruction, layer: lc);

            // Pick the M most diverse neighbours.
            var neighbours = SelectNeighboursHeuristic(vector, w, cap);

            foreach (var (neighbourId, _) in neighbours)
            {
                if (!_nodes.TryGetValue(neighbourId, out var neighbourNode))
                    continue;

                // The neighbour may not participate in this layer (inserted at a
                // lower level). Guard before touching its connection list.
                if (lc >= neighbourNode.Connections.Length)
                    continue;

                // New node → neighbour.
                if (!newNode.Connections[lc].Contains(neighbourId))
                    newNode.Connections[lc].Add(neighbourId);

                // Neighbour → new node.
                if (!neighbourNode.Connections[lc].Contains(entry.Id))
                    neighbourNode.Connections[lc].Add(entry.Id);

                // Prune the neighbour's connection list if it now exceeds the cap.
                // Use the NEIGHBOUR's vector as the pivot so diverse connections are
                // chosen from the neighbour's perspective, not the inserted node's.
                if (neighbourNode.Connections[lc].Count > cap)
                {
                    var eConn = neighbourNode.Connections[lc]
                        .Where(id => _nodes.ContainsKey(id))
                        .Select(id => (id, Distance(neighbourNode.Vector, _nodes[id].Vector)));

                    var pruned = SelectNeighboursHeuristic(neighbourNode.Vector, eConn, cap);

                    neighbourNode.Connections[lc].Clear();
                    foreach (var (pId, _) in pruned)
                        neighbourNode.Connections[lc].Add(pId);
                }
            }

            // Advance entry point to the closest node found at this layer,
            // so the next layer's SearchLayer starts from a good position.
            if (w.Count > 0)
                currentEntry = w.MinBy(r => r.distance).id;
        }

        // Promote to global entry point if the new node reaches a higher layer.
        if (insertionLayer > topLayer)
            _entryPointId = entry.Id;
    }

    /// <summary>
    /// Soft-deletes the entry with the given <paramref name="id"/> from the index.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The node is marked with <c>IsDeleted = true</c> and removed from the
    /// original-entry store, but its <see cref="HnswNode"/> remains in the graph
    /// so that existing edges through it still function as traversal shortcuts.
    /// Stale edges pointing to deleted nodes are silently skipped by
    /// <see cref="SearchLayer"/> and <see cref="Search"/>.
    /// </para>
    /// <para>
    /// If the removed node happens to be the current global entry point, the
    /// next non-deleted node found in the internal dictionary is promoted to
    /// entry point. If no non-deleted nodes remain, the entry point is cleared
    /// and <see cref="Count"/> will return 0.
    /// </para>
    /// <para>
    /// Calling <c>Remove</c> with an id that was never inserted is a no-op.
    /// </para>
    /// </remarks>
    /// <param name="id">The id of the entry to remove.</param>
    public void Remove(Guid id)
    {
        // NOTE: place ReaderWriterLockSlim write-lock here for concurrent access.
        if (!_nodes.TryGetValue(id, out var node))
            return; // unknown id — no-op

        node.IsDeleted = true;

        // Release the original VectorEntry from memory; it is no longer reachable
        // through Search because IsDeleted nodes are filtered in the result loop.
        _entries.Remove(id);

        // If the deleted node was the global entry point, promote a replacement.
        // The entry point must always point to a live (non-deleted) node so that
        // Search and Insert have a valid starting position.
        if (_entryPointId == id)
        {
            _entryPointId = null;

            foreach (var (candidateId, candidateNode) in _nodes)
            {
                if (!candidateNode.IsDeleted)
                {
                    _entryPointId = candidateId;
                    break;
                }
            }
            // If _entryPointId is still null here, the index is now empty.
        }
    }

    /// <summary>
    /// Returns the <paramref name="topK"/> approximate nearest neighbours of
    /// <paramref name="query"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Implements Algorithm 5 of Malkov &amp; Yashunin (2018).
    /// </para>
    /// <para>
    /// The query is pre-normalised when the metric is cosine so that internal
    /// distance comparisons remain consistent with the normalised stored vectors.
    /// </para>
    /// <para>
    /// Scores returned in <see cref="SearchResult"/> follow the metric convention:
    /// cosine returns the raw similarity (1 − internal distance), Euclidean returns
    /// the raw Euclidean distance.  Results are ordered best-first in both cases
    /// (descending cosine score / ascending Euclidean distance).
    /// </para>
    /// </remarks>
    /// <param name="query">The query vector. Must be non-null and non-empty.</param>
    /// <param name="topK">The maximum number of results to return. Must be positive.</param>
    /// <returns>
    /// An ordered list of the best matches, with at most <paramref name="topK"/> entries.
    /// Returns an empty list when the index is empty.
    /// </returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="query"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="query"/> is empty.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="topK"/> is not positive.</exception>
    public IReadOnlyList<SearchResult> Search(float[] query, int topK)
    {
        // NOTE: place ReaderWriterLockSlim read-lock here for concurrent access.
        ArgumentNullException.ThrowIfNull(query);
        if (query.Length == 0)
            throw new ArgumentException("Query vector must not be empty.", nameof(query));
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK), "topK must be positive.");

        if (_entryPointId is null)
            return Array.Empty<SearchResult>();

        // Pre-normalise for cosine so Distance() reduces to 1 − dot product,
        // consistent with the normalised vectors stored during Insert.
        float[] q = _metric.HigherIsBetter ? Normalise(query) : query;

        Guid currentEntry = _entryPointId.Value;
        int topLayer = _nodes[currentEntry].TopLayer;

        // ----------------------------------------------------------------
        // Phase 1 — greedy single-candidate descent from top layer to layer 1.
        // ef=1: we only track the single closest node per layer, advancing
        // currentEntry toward the query before reaching the dense base layer.
        // ----------------------------------------------------------------
        for (int lc = topLayer; lc >= 1; lc--)
        {
            var w = SearchLayer(q, currentEntry, ef: 1, layer: lc);
            if (w.Count > 0)
                currentEntry = w.MinBy(r => r.distance).id;
        }

        // ----------------------------------------------------------------
        // Phase 2 — full beam search at layer 0.
        // ef = max(_efSearch, topK) so the candidate pool is always at least
        // as large as the requested result count.
        // ----------------------------------------------------------------
        int ef = Math.Max(_efSearch, topK);
        var candidates = SearchLayer(q, currentEntry, ef: ef, layer: 0);

        // Sort ascending by distance so best results come first regardless of metric.
        candidates.Sort((a, b) => a.distance.CompareTo(b.distance));

        var results = new List<SearchResult>(Math.Min(topK, candidates.Count));
        foreach (var (id, distance) in candidates)
        {
            if (results.Count == topK)
                break;

            // Skip soft-deleted nodes (Phase 5.6) and any stale graph references.
            if (!_nodes.TryGetValue(id, out var node) || node.IsDeleted)
                continue;

            if (!_entries.TryGetValue(id, out var entry))
                continue;

            // Convert internal distance back to the caller-facing score convention:
            //   cosine (HigherIsBetter=true):  score = 1 − distance  (original similarity)
            //   Euclidean (HigherIsBetter=false): score = distance    (raw distance)
            float score = _metric.HigherIsBetter ? 1f - distance : distance;
            results.Add(new SearchResult(entry, score));
        }

        return results;
    }

    // ------------------------------------------------------------------ //
    //  Private helpers                                                     //
    // ------------------------------------------------------------------ //

    /// Converts the metric's score to a lower-is-better distance.
    /// For cosine (HigherIsBetter): distance = 1 - similarity.
    /// For Euclidean (not HigherIsBetter): distance = raw result.
    /// All internal HNSW logic works exclusively in distance space.
    /// internal (not private) so unit tests can compute expected distances.
    internal float Distance(float[] a, float[] b)
    {
        float score = _metric.Compute(a, b);
        return _metric.HigherIsBetter ? 1f - score : score;
    }

    /// <summary>
    /// Greedy beam search within a single graph layer.
    /// Returns up to <paramref name="ef"/> candidate entries as
    /// <c>(Guid id, float distance)</c> pairs, ordered arbitrarily
    /// (callers sort as needed).
    /// </summary>
    /// <param name="query">The query vector (already normalised if required).</param>
    /// <param name="entryId">The node to start the search from.</param>
    /// <param name="ef">Maximum size of the result set (dynamic candidate list).</param>
    /// <param name="layer">The layer of the graph to search.</param>
    /// <remarks>
    /// internal (not private) to allow direct unit-testing with a hand-crafted graph.
    /// </remarks>
    internal List<(Guid id, float distance)> SearchLayer(
        float[] query, Guid entryId, int ef, int layer)
    {
        if (!_nodes.TryGetValue(entryId, out var entryNode))
            return new List<(Guid, float)>();

        float entryDist = Distance(query, entryNode.Vector);

        var visited = new HashSet<Guid> { entryId };

        // candidates: min-heap — dequeues the closest (lowest distance) first.
        var candidates = new PriorityQueue<Guid, float>();
        candidates.Enqueue(entryId, entryDist);

        // found: max-heap via negated priority — dequeues the furthest (highest distance) first,
        // so Dequeue() always removes the worst result when the set is full.
        var found = new PriorityQueue<Guid, float>();
        found.Enqueue(entryId, -entryDist);

        while (candidates.Count > 0)
        {
            candidates.TryDequeue(out Guid c, out float dC);

            // Compute dWorst: the distance of the furthest node currently in `found`.
            // Peeking gives the item with the smallest priority, which is the most-negated
            // (= largest real distance) because we store negated distances.
            float dWorst;
            if (found.Count >= ef)
            {
                found.TryPeek(out _, out float negDWorst);
                dWorst = -negDWorst;
                // Early termination: every remaining candidate is at least as far as dC,
                // so none can improve the result set.
                if (dC > dWorst)
                    break;
            }
            else
            {
                dWorst = float.MaxValue;
            }

            if (!_nodes.TryGetValue(c, out var cNode))
                continue;

            // Guard: this node may not have connections at `layer` (if it was inserted
            // at a lower level than `layer`, its Connections array is shorter).
            if (layer >= cNode.Connections.Length)
                continue;

            foreach (Guid nId in cNode.Connections[layer])
            {
                if (!visited.Add(nId))
                    continue; // already evaluated

                if (!_nodes.TryGetValue(nId, out var nNode) || nNode.IsDeleted)
                    continue;

                float dN = Distance(query, nNode.Vector);

                if (found.Count < ef || dN < dWorst)
                {
                    candidates.Enqueue(nId, dN);
                    found.Enqueue(nId, -dN);

                    if (found.Count > ef)
                        found.Dequeue(); // remove the furthest; found is now back to ef

                    // Refresh dWorst so subsequent neighbours in this iteration
                    // use the updated bound.
                    if (found.Count == ef)
                    {
                        found.TryPeek(out _, out float negNew);
                        dWorst = -negNew;
                    }
                }
            }
        }

        // Drain found into a plain list. Priorities are negated distances, so negate back.
        var result = new List<(Guid id, float distance)>(found.Count);
        while (found.TryDequeue(out Guid id, out float negDist))
            result.Add((id, -negDist));

        return result;
    }

    /// Selects up to <paramref name="m"/> diverse neighbours from
    /// <paramref name="candidates"/> using the heuristic from Algorithm 4 of the
    /// HNSW paper (Malkov &amp; Yashunin 2018, §4).
    ///
    /// <para>
    /// <b>Shadow-rejection rule:</b> a candidate <c>e</c> is accepted only if its
    /// precomputed distance to the query is strictly less than its distance to
    /// every node already in the selected set.  If any selected node <c>r</c> is
    /// closer to <c>e</c> than the query is, then <c>e</c> lies in the "shadow"
    /// of <c>r</c> and is discarded — it would create a redundant short-range edge
    /// instead of a useful long-range bridge.
    /// </para>
    ///
    /// <para>
    /// Contrast with the simple greedy (Algorithm 3): that approach just picks the
    /// M closest candidates, producing a star topology concentrated in one dense
    /// cluster.  The heuristic spreads connections across distinct neighbourhoods,
    /// which is what gives HNSW its "small world" low-diameter property.
    /// </para>
    ///
    /// <para>
    /// internal (not private) to allow direct unit-testing.
    /// </para>
    internal List<(Guid id, float distance)> SelectNeighboursHeuristic(
        float[] query,
        IEnumerable<(Guid id, float distance)> candidates,
        int m)
    {
        // Materialise and sort candidates ascending by their precomputed distance
        // to the query (closest first).  The list is bounded by ef_construction,
        // so this sort is over a small set.
        var sorted = candidates.OrderBy(c => c.distance).ToList();

        var selected = new List<(Guid id, float distance)>(m);

        foreach (var (candidateId, dE) in sorted)
        {
            if (!_nodes.TryGetValue(candidateId, out var candidateNode))
                continue;

            // Shadow-rejection: accept only if dE < d(candidate, r) for ALL r in selected.
            // The moment any selected node is at least as close to the candidate as the
            // query is, the candidate is in that node's shadow → reject.
            bool accept = true;
            foreach (var (selectedId, _) in selected)
            {
                if (!_nodes.TryGetValue(selectedId, out var selectedNode))
                    continue;

                float dToSelected = Distance(candidateNode.Vector, selectedNode.Vector);
                if (dE >= dToSelected)
                {
                    accept = false;
                    break;
                }
            }

            if (accept)
            {
                selected.Add((candidateId, dE));
                if (selected.Count == m)
                    break;
            }
        }

        return selected;
    }

    /// Returns a new unit-length copy of <paramref name="v"/>.
    /// If the magnitude is zero the original array is returned unchanged.
    /// Called at insert time when the metric is cosine (HigherIsBetter == true)
    /// so that every stored vector has magnitude 1 and distance reduces to a
    /// simple dot product.
    private static float[] Normalise(float[] v)
    {
        float mag = 0f;
        for (int i = 0; i < v.Length; i++)
            mag += v[i] * v[i];

        mag = MathF.Sqrt(mag);

        if (mag == 0f)
            return v;

        var result = new float[v.Length];
        for (int i = 0; i < v.Length; i++)
            result[i] = v[i] / mag;

        return result;
    }
}
