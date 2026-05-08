using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;

namespace VectorDb.UnitTests;

/// <summary>
/// Tests for HnswIndex, growing phase by phase.
/// Phase 5.2: SearchLayer on a hand-crafted graph.
/// </summary>
public sealed class HnswIndexTests
{
    // ------------------------------------------------------------------ //
    //  Helpers                                                             //
    // ------------------------------------------------------------------ //

    /// Builds a 1-D Euclidean HnswIndex seeded with 5 nodes wired in a chain.
    ///
    /// Node layout (position on the number line):
    ///   n0=0  n1=2  n2=5  n3=8  n4=10
    ///
    /// Chain connections at layer 0 (bidirectional):
    ///   n0-n1, n1-n2, n2-n3, n3-n4
    ///
    /// This topology means a greedy search from either end must traverse edges
    /// to reach the nodes closest to any interior query.
    private static (HnswIndex index, Guid[] ids) BuildChainGraph()
    {
        // Use a small efSearch/efConstruction; values don't matter for direct
        // SearchLayer calls because we bypass Insert entirely.
        var index = new HnswIndex(new EuclideanDistance(), m: 4, mMax0: 8,
                                  efConstruction: 10, efSearch: 10, seed: 0);

        float[] positions = [0f, 2f, 5f, 8f, 10f];
        var ids = new Guid[positions.Length];

        // Inject nodes directly via the internal _nodes dictionary.
        for (int i = 0; i < positions.Length; i++)
        {
            ids[i] = Guid.NewGuid();
            // Each node exists only on layer 0 (layerCount = 1).
            index._nodes[ids[i]] = new HnswNode(ids[i], [positions[i]], layerCount: 1);
        }

        // Wire chain bidirectionally at layer 0.
        for (int i = 0; i < positions.Length - 1; i++)
        {
            index._nodes[ids[i]].Connections[0].Add(ids[i + 1]);
            index._nodes[ids[i + 1]].Connections[0].Add(ids[i]);
        }

        index._entryPointId = ids[0]; // search will start from n0

        return (index, ids);
    }

    // ------------------------------------------------------------------ //
    //  Phase 5.2 — SearchLayer                                            //
    // ------------------------------------------------------------------ //

    [Fact]
    public void SearchLayer_ReturnsClosestNode_InChainGraph()
    {
        var (index, ids) = BuildChainGraph();

        // Query at 4.5  →  distances: n0=4.5, n1=2.5, n2=0.5, n3=3.5, n4=5.5
        float[] query = [4.5f];

        // ef=5 so the whole graph can be returned; start from n0 (ids[0]).
        var results = index.SearchLayer(query, ids[0], ef: 5, layer: 0);

        // The node at position 5 (ids[2]) must be the closest.
        var closest = results.MinBy(r => r.distance);
        Assert.Equal(ids[2], closest.id);
    }

    [Fact]
    public void SearchLayer_DistanceValues_AreCorrect()
    {
        var (index, ids) = BuildChainGraph();

        float[] query = [4.5f];
        var results = index.SearchLayer(query, ids[0], ef: 5, layer: 0);

        // Build a lookup for easy assertion.
        var byId = results.ToDictionary(r => r.id, r => r.distance);

        // All 5 nodes are reachable from n0 through the chain; ef=5 so none pruned.
        Assert.Equal(5, results.Count);

        // Distances must match Euclidean |position − 4.5|.
        Assert.Equal(4.5f, byId[ids[0]], precision: 4); // n0 = |0 − 4.5|
        Assert.Equal(2.5f, byId[ids[1]], precision: 4); // n1 = |2 − 4.5|
        Assert.Equal(0.5f, byId[ids[2]], precision: 4); // n2 = |5 − 4.5|
        Assert.Equal(3.5f, byId[ids[3]], precision: 4); // n3 = |8 − 4.5|
        Assert.Equal(5.5f, byId[ids[4]], precision: 4); // n4 = |10 − 4.5|
    }

    [Fact]
    public void SearchLayer_EfBound_LimitsResultCount()
    {
        var (index, ids) = BuildChainGraph();

        float[] query = [4.5f];

        // ef=2 — result must contain at most 2 nodes, and must include the closest (n2).
        var results = index.SearchLayer(query, ids[0], ef: 2, layer: 0);

        Assert.True(results.Count <= 2,
            $"Expected at most 2 results but got {results.Count}.");

        var closestId = results.MinBy(r => r.distance).id;
        Assert.Equal(ids[2], closestId);
    }

    [Fact]
    public void SearchLayer_SkipsDeletedNodes()
    {
        var (index, ids) = BuildChainGraph();

        // Mark n2 (position 5, closest to query 4.5) as deleted.
        index._nodes[ids[2]].IsDeleted = true;

        float[] query = [4.5f];
        var results = index.SearchLayer(query, ids[0], ef: 5, layer: 0);

        // n2 must not appear in results.
        Assert.DoesNotContain(results, r => r.id == ids[2]);

        // n1 (distance 2.5) becomes the closest non-deleted node.
        var closest = results.MinBy(r => r.distance);
        Assert.Equal(ids[1], closest.id);
    }

    [Fact]
    public void SearchLayer_EntryNodeNotInGraph_ReturnsEmpty()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);

        var results = index.SearchLayer([1f, 2f], Guid.NewGuid(), ef: 10, layer: 0);

        Assert.Empty(results);
    }

    [Fact]
    public void SearchLayer_SingleNode_ReturnsThatNode()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var id = Guid.NewGuid();
        index._nodes[id] = new HnswNode(id, [3f], layerCount: 1);
        index._entryPointId = id;

        var results = index.SearchLayer([5f], id, ef: 10, layer: 0);

        Assert.Single(results);
        Assert.Equal(id, results[0].id);
        Assert.Equal(2f, results[0].distance, precision: 4); // |5 - 3| = 2
    }

    // ------------------------------------------------------------------ //
    //  Phase 5.3 — SelectNeighboursHeuristic                              //
    // ------------------------------------------------------------------ //

    /// Builds a 1-D Euclidean index with three nodes at known positions
    /// and returns their ids alongside the index.
    ///
    /// Node positions: a=5.1, b=5.2, c=1.0
    /// These form two clusters relative to a query at 5.0:
    ///   close cluster:  a (d=0.1) and b (d=0.2)
    ///   distant cluster: c (d=4.0)
    private static (HnswIndex index, Guid idA, Guid idB, Guid idC) BuildTwoClusterGraph()
    {
        var index = new HnswIndex(new EuclideanDistance(), m: 4, mMax0: 8,
                                  efConstruction: 10, efSearch: 10, seed: 0);

        Guid idA = Guid.NewGuid(); // position 5.1
        Guid idB = Guid.NewGuid(); // position 5.2
        Guid idC = Guid.NewGuid(); // position 1.0

        index._nodes[idA] = new HnswNode(idA, [5.1f], layerCount: 1);
        index._nodes[idB] = new HnswNode(idB, [5.2f], layerCount: 1);
        index._nodes[idC] = new HnswNode(idC, [1.0f], layerCount: 1);

        return (index, idA, idB, idC);
    }

    [Fact]
    public void SelectNeighboursHeuristic_PicksOneFromEachCluster()
    {
        // Verifies the shadow-rejection rule produces diverse connectivity.
        // Query at 5.0.  Two clusters: {5.1, 5.2} and {1.0}.
        // With M=2, simple greedy would pick both from the close cluster.
        // The heuristic must pick one from each.
        var (index, idA, idB, idC) = BuildTwoClusterGraph();

        float[] query = [5.0f];
        var candidates = new List<(Guid id, float distance)>
        {
            (idA, 0.1f), // d(5.1, 5.0)
            (idB, 0.2f), // d(5.2, 5.0)
            (idC, 4.0f), // d(1.0, 5.0)
        };

        var selected = index.SelectNeighboursHeuristic(query, candidates, m: 2);

        Assert.Equal(2, selected.Count);

        var selectedIds = selected.Select(s => s.id).ToHashSet();

        // idA (5.1) must be selected — it's the closest.
        Assert.Contains(idA, selectedIds);

        // idC (1.0) must be selected — it's diverse (not in the shadow of idA).
        Assert.Contains(idC, selectedIds);

        // idB (5.2) must NOT be selected — it's in the shadow of idA.
        Assert.DoesNotContain(idB, selectedIds);
    }

    [Fact]
    public void SelectNeighboursHeuristic_RejectsNodeInShadow()
    {
        // Isolated shadow-rejection check: only 2 candidates, M=2.
        // idB (5.2) should be rejected because d(5.2, 5.0)=0.2 >= d(5.2, 5.1)=0.1.
        var (index, idA, idB, _) = BuildTwoClusterGraph();

        float[] query = [5.0f];
        var candidates = new List<(Guid id, float distance)>
        {
            (idA, 0.1f),
            (idB, 0.2f),
        };

        // M=2 but idB is in idA's shadow, so only 1 should be returned.
        var selected = index.SelectNeighboursHeuristic(query, candidates, m: 2);

        Assert.Single(selected);
        Assert.Equal(idA, selected[0].id);
    }

    [Fact]
    public void SelectNeighboursHeuristic_AcceptsAll_WhenFewerThanM()
    {
        var (index, idA, idB, idC) = BuildTwoClusterGraph();

        float[] query = [5.0f];
        var candidates = new List<(Guid id, float distance)>
        {
            (idA, 0.1f),
        };

        // M=5 but only 1 candidate — returns that 1 candidate.
        var selected = index.SelectNeighboursHeuristic(query, candidates, m: 5);

        Assert.Single(selected);
        Assert.Equal(idA, selected[0].id);
    }

    [Fact]
    public void SelectNeighboursHeuristic_EmptyCandidates_ReturnsEmpty()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);

        var selected = index.SelectNeighboursHeuristic(
            [1f], Enumerable.Empty<(Guid, float)>(), m: 4);

        Assert.Empty(selected);
    }

    [Fact]
    public void SelectNeighboursHeuristic_M1_ReturnsClosestOnly()
    {
        var (index, idA, idB, idC) = BuildTwoClusterGraph();

        float[] query = [5.0f];
        var candidates = new List<(Guid id, float distance)>
        {
            (idA, 0.1f),
            (idB, 0.2f),
            (idC, 4.0f),
        };

        var selected = index.SelectNeighboursHeuristic(query, candidates, m: 1);

        Assert.Single(selected);
        Assert.Equal(idA, selected[0].id);
    }

    [Fact]
    public void SelectNeighboursHeuristic_ResultsSortedClosestFirst()
    {
        // When M >= all-accepted candidates, verify the returned list is
        // ordered ascending by distance (closest first), because the implementation
        // processes candidates in sorted order and appends accepted ones.
        var (index, idA, _, idC) = BuildTwoClusterGraph();

        float[] query = [5.0f];
        // idA (d=0.1) and idC (d=4.0) — neither is in the other's shadow.
        // d(idA, idC) = |5.1 - 1.0| = 4.1; idA: 0.1 < 4.1 ✓; idC: 4.0 < 4.1 ✓
        var candidates = new List<(Guid id, float distance)>
        {
            (idC, 4.0f), // deliberately pass idC first to test that sorting occurs
            (idA, 0.1f),
        };

        var selected = index.SelectNeighboursHeuristic(query, candidates, m: 2);

        Assert.Equal(2, selected.Count);
        // idA (closer) must come first because the implementation sorts before iterating.
        Assert.Equal(idA, selected[0].id);
        Assert.Equal(idC, selected[1].id);
    }

    // ------------------------------------------------------------------ //
    //  Phase 5.4 — Insert                                                 //
    // ------------------------------------------------------------------ //

    /// Builds a small Euclidean index and inserts <paramref name="count"/>
    /// vectors at evenly spaced 1-D positions [0, 1, 2, …, count-1].
    /// Returns the index and the ordered list of inserted VectorEntry objects.
    private static (HnswIndex index, List<VectorEntry> entries) BuildInsertedIndex(
        int count, int m = 4, int mMax0 = 8, int efConstruction = 20, int seed = 42)
    {
        var index = new HnswIndex(
            new EuclideanDistance(),
            m: m, mMax0: mMax0, efConstruction: efConstruction, efSearch: 10, seed: seed);

        var entries = new List<VectorEntry>(count);
        for (int i = 0; i < count; i++)
        {
            var e = new VectorEntry(Guid.NewGuid(), [(float)i]);
            entries.Add(e);
            index.Insert(e);
        }

        return (index, entries);
    }

    [Fact]
    public void Insert_CountReflectsInsertedNodes()
    {
        var (index, _) = BuildInsertedIndex(10);
        Assert.Equal(10, index.Count);
    }

    [Fact]
    public void Insert_SingleNode_SetsEntryPoint()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [1f]);

        index.Insert(entry);

        Assert.Equal(entry.Id, index._entryPointId);
        Assert.Equal(1, index.Count);
    }

    [Fact]
    public void Insert_IsIdempotent()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [1f]);

        index.Insert(entry);
        index.Insert(entry); // second call must be ignored

        Assert.Equal(1, index.Count);
    }

    [Fact]
    public void Insert_AllNodesExistInGraph()
    {
        var (index, entries) = BuildInsertedIndex(10);

        foreach (var e in entries)
            Assert.True(index._nodes.ContainsKey(e.Id),
                $"Node {e.Id} missing from _nodes after Insert.");
    }

    [Fact]
    public void Insert_EntryPointIsSet()
    {
        var (index, _) = BuildInsertedIndex(10);
        Assert.NotNull(index._entryPointId);
        Assert.True(index._nodes.ContainsKey(index._entryPointId!.Value));
    }

    [Fact]
    public void Insert_ConnectionCapsNotExceeded()
    {
        // With M=4 and MMax0=8, no node should have more than 8 connections at layer 0
        // or more than 4 connections at any higher layer.
        var (index, _) = BuildInsertedIndex(count: 30, m: 4, mMax0: 8);

        foreach (var (_, node) in index._nodes)
        {
            for (int lc = 0; lc < node.Connections.Length; lc++)
            {
                int cap = lc == 0 ? 8 : 4;
                Assert.True(node.Connections[lc].Count <= cap,
                    $"Node at layer {lc} has {node.Connections[lc].Count} connections (cap={cap}).");
            }
        }
    }

    [Fact]
    public void Insert_Layer0_AllNodesHaveAtLeastOneConnection()
    {
        // With at least 2 nodes, every node should have at least one connection at layer 0.
        var (index, _) = BuildInsertedIndex(count: 10, m: 4, mMax0: 8);

        foreach (var (_, node) in index._nodes)
        {
            Assert.True(node.Connections[0].Count >= 1,
                "Node has no connections at layer 0.");
        }
    }

    [Fact]
    public void Insert_SpotCheck_SearchLayerFindsClosestNode()
    {
        // Insert 5 nodes at positions 0, 1, 2, 3, 4.
        // Query at 1.9 → closest is position 2 (d=0.1), next is position 1 (d=0.9).
        // SearchLayer from the entry point at layer 0 must identify the node at pos 2.
        var (index, entries) = BuildInsertedIndex(count: 5, m: 4, mMax0: 8, seed: 42);

        float[] query = [1.9f];
        var results = index.SearchLayer(query, index._entryPointId!.Value, ef: 5, layer: 0);

        Assert.NotEmpty(results);

        var closest = results.MinBy(r => r.distance);
        var closestVector = index._nodes[closest.id].Vector[0];

        Assert.Equal(2f, closestVector, precision: 3);
    }

    [Fact]
    public void Insert_CosineMetric_VectorsAreNormalised()
    {
        // When using CosineSimilarity (HigherIsBetter=true), Insert must pre-normalise
        // vectors before storing them, so stored magnitude should be ≈ 1.
        var index = new HnswIndex(new CosineSimilarity(), m: 4, mMax0: 8,
                                  efConstruction: 10, efSearch: 10, seed: 0);

        // Insert a non-unit-length vector.
        var entry = new VectorEntry(Guid.NewGuid(), [3f, 4f]); // magnitude = 5
        index.Insert(entry);

        var stored = index._nodes[entry.Id].Vector;
        float mag = MathF.Sqrt(stored[0] * stored[0] + stored[1] * stored[1]);

        Assert.Equal(1f, mag, precision: 5);
    }

    [Fact]
    public void Insert_EuclideanMetric_VectorsNotNormalised()
    {
        // When using EuclideanDistance (HigherIsBetter=false), vectors must be stored
        // as-is (no normalisation).
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [3f, 4f]);

        index.Insert(entry);

        var stored = index._nodes[entry.Id].Vector;
        Assert.Equal(3f, stored[0], precision: 5);
        Assert.Equal(4f, stored[1], precision: 5);
    }

    // ------------------------------------------------------------------ //
    //  Phase 5.5 — Search                                                 //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Search_EmptyIndex_ReturnsEmpty()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);

        var results = index.Search([1f], topK: 5);

        Assert.Empty(results);
    }

    [Fact]
    public void Search_NullQuery_ThrowsArgumentNullException()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);

        Assert.Throws<ArgumentNullException>(() => index.Search(null!, topK: 1));
    }

    [Fact]
    public void Search_EmptyQuery_ThrowsArgumentException()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);

        Assert.Throws<ArgumentException>(() => index.Search([], topK: 1));
    }

    [Fact]
    public void Search_ZeroTopK_ThrowsArgumentOutOfRangeException()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        index.Insert(new VectorEntry(Guid.NewGuid(), [1f]));

        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1f], topK: 0));
    }

    [Fact]
    public void Search_NegativeTopK_ThrowsArgumentOutOfRangeException()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        index.Insert(new VectorEntry(Guid.NewGuid(), [1f]));

        Assert.Throws<ArgumentOutOfRangeException>(() => index.Search([1f], topK: -1));
    }

    [Fact]
    public void Search_SingleNode_ReturnsThatNode()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [7f]);
        index.Insert(entry);

        var results = index.Search([99f], topK: 1);

        Assert.Single(results);
        Assert.Equal(entry.Id, results[0].Entry.Id);
    }

    [Fact]
    public void Search_TopK1_ReturnsClosestNode_Euclidean()
    {
        // Insert 5 nodes at positions 0, 1, 2, 3, 4.
        // Query at 3.1 — closest is position 3 (d=0.1).
        var (index, entries) = BuildInsertedIndex(count: 5, m: 4, mMax0: 8,
                                                  efConstruction: 20, seed: 42);

        var results = index.Search([3.1f], topK: 1);

        Assert.Single(results);
        Assert.Equal(entries[3].Id, results[0].Entry.Id);
    }

    [Fact]
    public void Search_TopKExceedsCount_ReturnsAllNodes()
    {
        var (index, _) = BuildInsertedIndex(count: 5, m: 4, mMax0: 8, seed: 42);

        var results = index.Search([2.5f], topK: 100);

        Assert.Equal(5, results.Count);
    }

    [Fact]
    public void Search_ResultsOrderedBestFirst_Euclidean()
    {
        // For Euclidean (lower=better), results must be in ascending distance order.
        var (index, _) = BuildInsertedIndex(count: 10, m: 4, mMax0: 8, seed: 42);

        var results = index.Search([4.5f], topK: 5);

        for (int i = 0; i < results.Count - 1; i++)
            Assert.True(results[i].Score <= results[i + 1].Score,
                $"Results not sorted: score[{i}]={results[i].Score} > score[{i+1}]={results[i+1].Score}");
    }

    [Fact]
    public void Search_ResultsOrderedBestFirst_Cosine()
    {
        // For cosine (higher=better), results must be in descending score order.
        // Insert 8 unit-circle 2-D vectors spread around the circle.
        var index = new HnswIndex(new CosineSimilarity(), m: 4, mMax0: 8,
                                  efConstruction: 20, efSearch: 10, seed: 42);
        for (int i = 0; i < 8; i++)
        {
            double angle = i * Math.PI / 4;
            var e = new VectorEntry(Guid.NewGuid(),
                [(float)Math.Cos(angle), (float)Math.Sin(angle)]);
            index.Insert(e);
        }

        var results = index.Search([1f, 0f], topK: 5);

        for (int i = 0; i < results.Count - 1; i++)
            Assert.True(results[i].Score >= results[i + 1].Score,
                $"Results not sorted: score[{i}]={results[i].Score} < score[{i+1}]={results[i+1].Score}");
    }

    [Fact]
    public void Search_EuclideanScore_EqualsRawDistance()
    {
        // For Euclidean, score must equal sqrt((q-v)^2) = |q - v|.
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [3f]);
        index.Insert(entry);

        var results = index.Search([7f], topK: 1);

        Assert.Single(results);
        Assert.Equal(4f, results[0].Score, precision: 5); // |7 - 3| = 4
    }

    [Fact]
    public void Search_CosineScore_EqualsSimilarity()
    {
        // For cosine, score must equal the raw cosine similarity (not 1-similarity).
        var index = new HnswIndex(new CosineSimilarity(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [3f, 4f]); // magnitude = 5
        index.Insert(entry);

        // Query in the same direction — cosine similarity should be 1.
        var results = index.Search([6f, 8f], topK: 1);

        Assert.Single(results);
        Assert.Equal(1f, results[0].Score, precision: 5);
    }

    [Fact]
    public void Search_OriginalEntryReturned_NotNormalisedVector_Cosine()
    {
        // Even though HnswIndex pre-normalises vectors internally for cosine,
        // the SearchResult.Entry.Vector must contain the original values.
        var index = new HnswIndex(new CosineSimilarity(), seed: 0);
        var entry = new VectorEntry(Guid.NewGuid(), [3f, 4f]);
        index.Insert(entry);

        var results = index.Search([1f, 0f], topK: 1);

        Assert.Single(results);
        Assert.Equal(3f, results[0].Entry.Vector[0], precision: 5);
        Assert.Equal(4f, results[0].Entry.Vector[1], precision: 5);
    }

    [Fact]
    public void Search_ReturnsOriginalMetadata()
    {
        // Verify that metadata attached at insert time is present in search results.
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var meta = new Dictionary<string, string> { ["label"] = "cat" };
        var entry = new VectorEntry(Guid.NewGuid(), [1f], meta);
        index.Insert(entry);

        var results = index.Search([1f], topK: 1);

        Assert.Equal("cat", results[0].Entry.Metadata["label"]);
    }

    [Fact]
    public void Search_ConsistentWithFlatIndex_Top1_Euclidean()
    {
        // Ground truth: for each of 10 query points, the top-1 result from
        // HnswIndex must match the top-1 result from the brute-force FlatIndex.
        // Uses 20 nodes at integer positions 0..19 with a fixed seed so the
        // HNSW graph is always the same.
        const int n = 20;
        var metric = new EuclideanDistance();
        var flat  = new FlatIndex(metric);
        var hnsw  = new HnswIndex(metric, m: 4, mMax0: 8,
                                  efConstruction: 30, efSearch: 15, seed: 42);

        for (int i = 0; i < n; i++)
        {
            var e = new VectorEntry(Guid.NewGuid(), [(float)i]);
            flat.Insert(e);
            hnsw.Insert(e);
        }

        // Query at points that are very close to a specific integer, so the
        // exact closest is unambiguous even for an approximate index.
        float[] queryPoints = [0.1f, 4.1f, 9.1f, 14.1f, 18.9f,
                               2.05f, 7.05f, 11.05f, 16.05f, 19.05f];

        foreach (float q in queryPoints)
        {
            var flatTop1 = flat.Search([q], topK: 1);
            var hnswTop1 = hnsw.Search([q], topK: 1);

            Assert.NotEmpty(flatTop1);
            Assert.NotEmpty(hnswTop1);
            Assert.Equal(flatTop1[0].Entry.Id, hnswTop1[0].Entry.Id);
        }
    }

    [Fact]
    public void Search_ConsistentWithFlatIndex_Top1_Cosine()
    {
        // Ground truth cross-check using cosine similarity with 2-D unit-circle
        // vectors, using unambiguous queries to guarantee the approximate index
        // still finds the correct top-1.
        var metric = new CosineSimilarity();
        var flat  = new FlatIndex(metric);
        var hnsw  = new HnswIndex(metric, m: 4, mMax0: 8,
                                  efConstruction: 30, efSearch: 20, seed: 99);

        // 12 evenly-spaced unit vectors around the circle (30° apart).
        const int n = 12;
        var entries = new VectorEntry[n];
        for (int i = 0; i < n; i++)
        {
            double angle = i * (2 * Math.PI / n);
            entries[i] = new VectorEntry(Guid.NewGuid(),
                [(float)Math.Cos(angle), (float)Math.Sin(angle)]);
            flat.Insert(entries[i]);
            hnsw.Insert(entries[i]);
        }

        // Each query is very close to one of the stored vectors, so the exact
        // top-1 is unambiguous even under approximation.
        for (int i = 0; i < n; i++)
        {
            double angle = i * (2 * Math.PI / n) + 0.01; // tiny offset from the stored vector
            float[] query = [(float)Math.Cos(angle), (float)Math.Sin(angle)];

            var flatTop1 = flat.Search(query, topK: 1);
            var hnswTop1 = hnsw.Search(query, topK: 1);

            Assert.NotEmpty(flatTop1);
            Assert.NotEmpty(hnswTop1);
            Assert.Equal(flatTop1[0].Entry.Id, hnswTop1[0].Entry.Id);
        }
    }

    // ------------------------------------------------------------------ //
    //  Phase 5.6 — Remove (soft-delete)                                   //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Remove_UnknownId_IsNoOp()
    {
        var (index, _) = BuildInsertedIndex(count: 5, seed: 42);

        // Remove an id that was never inserted — must not throw and count unchanged.
        index.Remove(Guid.NewGuid());

        Assert.Equal(5, index.Count);
    }

    [Fact]
    public void Remove_DecreasesCount()
    {
        var (index, entries) = BuildInsertedIndex(count: 10, seed: 42);

        index.Remove(entries[0].Id);
        index.Remove(entries[3].Id);
        index.Remove(entries[7].Id);

        Assert.Equal(7, index.Count);
    }

    [Fact]
    public void Remove_RemovedNode_IsDeletedInGraph()
    {
        var (index, entries) = BuildInsertedIndex(count: 5, seed: 42);
        var target = entries[2];

        index.Remove(target.Id);

        Assert.True(index._nodes[target.Id].IsDeleted);
    }

    [Fact]
    public void Remove_RemovedNode_DoesNotAppearInSearchResults()
    {
        // Insert 20 nodes at positions 0..19. Remove 5 of them.
        // Assert that none of the removed ids appear in any Search result.
        var (index, entries) = BuildInsertedIndex(count: 20, m: 4, mMax0: 8,
                                                  efConstruction: 30, seed: 42);

        var removedIds = new HashSet<Guid>
        {
            entries[0].Id,
            entries[4].Id,
            entries[9].Id,
            entries[14].Id,
            entries[19].Id,
        };

        foreach (var id in removedIds)
            index.Remove(id);

        // Query at several positions and verify removed ids never appear.
        float[][] queries = [[0f], [4f], [9f], [14f], [19f], [10f]];
        foreach (var q in queries)
        {
            var results = index.Search(q, topK: 15);
            foreach (var r in results)
                Assert.DoesNotContain(r.Entry.Id, removedIds);
        }
    }

    [Fact]
    public void Remove_EntryPoint_PromotesNewEntryPoint()
    {
        var (index, entries) = BuildInsertedIndex(count: 5, seed: 42);
        var originalEntry = index._entryPointId!.Value;

        index.Remove(originalEntry);

        // The entry point must now point to a different, non-deleted node.
        Assert.NotNull(index._entryPointId);
        Assert.NotEqual(originalEntry, index._entryPointId.Value);
        Assert.True(index._nodes.ContainsKey(index._entryPointId.Value));
        Assert.False(index._nodes[index._entryPointId.Value].IsDeleted);
    }

    [Fact]
    public void Remove_AllNodes_EntryPointBecomesNull()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var e1 = new VectorEntry(Guid.NewGuid(), [1f]);
        var e2 = new VectorEntry(Guid.NewGuid(), [2f]);
        index.Insert(e1);
        index.Insert(e2);

        index.Remove(e1.Id);
        index.Remove(e2.Id);

        Assert.Equal(0, index.Count);
        Assert.Null(index._entryPointId);
    }

    [Fact]
    public void Remove_AllNodes_SearchReturnsEmpty()
    {
        var index = new HnswIndex(new EuclideanDistance(), seed: 0);
        var e1 = new VectorEntry(Guid.NewGuid(), [1f]);
        var e2 = new VectorEntry(Guid.NewGuid(), [2f]);
        index.Insert(e1);
        index.Insert(e2);

        index.Remove(e1.Id);
        index.Remove(e2.Id);

        var results = index.Search([1.5f], topK: 5);
        Assert.Empty(results);
    }

    [Fact]
    public void Remove_NodeStillInGraph_EdgesThroughItStillWork()
    {
        // The node remains in _nodes even after soft-deletion so edges through
        // it can still be traversed as shortcuts. The node itself must not
        // appear in results, but search must still complete without error.
        var (index, entries) = BuildInsertedIndex(count: 10, m: 4, mMax0: 8, seed: 42);

        // Delete every other node to maximise stale-edge pressure.
        for (int i = 0; i < entries.Count; i += 2)
            index.Remove(entries[i].Id);

        // Search must not throw and must return only non-deleted nodes.
        var results = index.Search([5f], topK: 5);
        foreach (var r in results)
            Assert.False(index._nodes[r.Entry.Id].IsDeleted);
    }

    [Fact]
    public void Remove_ThenInsert_CountCorrect()
    {
        // Remove nodes and insert new ones; Count must reflect the live state.
        var (index, entries) = BuildInsertedIndex(count: 10, m: 4, mMax0: 8, seed: 42);

        index.Remove(entries[0].Id);
        index.Remove(entries[1].Id);

        var newEntry = new VectorEntry(Guid.NewGuid(), [99f]);
        index.Insert(newEntry);

        // 10 original - 2 removed + 1 inserted = 9
        Assert.Equal(9, index.Count);
    }

    // ------------------------------------------------------------------ //
    //  Phase 7 — Recall@10 large-dataset oracle test                      //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Search_Recall10_LargeDataset_MeetsThreshold()
    {
        // Phase 7 requirement: for 1000 vectors in 32 dimensions, at least 90 %
        // of each HNSW top-10 result set must appear in the FlatIndex top-10
        // (the ground-truth brute-force oracle).
        //
        // Average recall@10 = total_hits / (queryCount * topK) >= 0.90.
        const int vectorCount = 1000;
        const int dimensions  = 32;
        const int topK        = 10;
        const int queryCount  = 50;
        const float minRecall = 0.90f;

        var rng    = new Random(7777);
        var metric = new CosineSimilarity();
        var flat   = new FlatIndex(metric);
        var hnsw   = new HnswIndex(
            metric, m: 16, mMax0: 32, efConstruction: 200, efSearch: 50, seed: 42);

        // Insert the same 1000 random vectors into both indexes.
        for (int i = 0; i < vectorCount; i++)
        {
            var vector = new float[dimensions];
            for (int d = 0; d < dimensions; d++)
                vector[d] = (float)(rng.NextDouble() * 2.0 - 1.0);

            var entry = new VectorEntry(Guid.NewGuid(), vector);
            flat.Insert(entry);
            hnsw.Insert(entry);
        }

        // Measure recall across queryCount random queries.
        int totalHits = 0;
        for (int q = 0; q < queryCount; q++)
        {
            var query = new float[dimensions];
            for (int d = 0; d < dimensions; d++)
                query[d] = (float)(rng.NextDouble() * 2.0 - 1.0);

            var groundTruth = flat.Search(query, topK)
                                  .Select(r => r.Entry.Id)
                                  .ToHashSet();

            var hnswResults = hnsw.Search(query, topK);

            foreach (var result in hnswResults)
                if (groundTruth.Contains(result.Entry.Id))
                    totalHits++;
        }

        float recall = (float)totalHits / (queryCount * topK);
        Assert.True(recall >= minRecall,
            $"Recall@10 = {recall:P1} is below the required {minRecall:P0} threshold " +
            $"({totalHits}/{queryCount * topK} hits across {queryCount} queries).");
    }
}
