using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;

namespace VectorDb.UnitTests;

/// <summary>
/// Tests for <see cref="FlatIndex"/> covering insert, remove, count, and search
/// correctness for both cosine similarity and Euclidean distance.
/// </summary>
public class FlatIndexTests
{
    private static FlatIndex CosineIndex() => new(new CosineSimilarity());
    private static FlatIndex EuclideanIndex() => new(new EuclideanDistance());

    // ------------------------------------------------------------------ //
    //  Count                                                               //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Count_NewIndex_IsZero()
    {
        Assert.Equal(0, CosineIndex().Count);
    }

    [Fact]
    public void Count_AfterInserts_ReflectsAllEntries()
    {
        var index = CosineIndex();
        for (int i = 0; i < 5; i++)
            index.Insert(new VectorEntry(Guid.NewGuid(), new float[] { (float)i, 1f }));

        Assert.Equal(5, index.Count);
    }

    [Fact]
    public void Count_AfterRemove_Decrements()
    {
        var index = CosineIndex();
        var id = Guid.NewGuid();
        index.Insert(new VectorEntry(id, new float[] { 1f, 0f }));
        index.Remove(id);

        Assert.Equal(0, index.Count);
    }

    // ------------------------------------------------------------------ //
    //  Insert                                                              //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Insert_DuplicateId_OverwritesPreviousEntry()
    {
        var index = CosineIndex();
        var id = Guid.NewGuid();

        // Insert with [1, 0] then overwrite with [0, 1].
        index.Insert(new VectorEntry(id, new float[] { 1f, 0f }));
        index.Insert(new VectorEntry(id, new float[] { 0f, 1f }));

        Assert.Equal(1, index.Count);

        // Search for [0, 1] — the updated vector should be the top-1 match.
        var results = index.Search(new float[] { 0f, 1f }, topK: 1);
        Assert.Single(results);
        Assert.Equal(id, results[0].Entry.Id);
        Assert.Equal(1f, results[0].Score, precision: 5);
    }

    // ------------------------------------------------------------------ //
    //  Remove                                                              //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Remove_NonExistentId_DoesNotThrow()
    {
        // Must be a silent no-op.
        var index = CosineIndex();
        index.Remove(Guid.NewGuid());
    }

    [Fact]
    public void Remove_ExistingEntry_DoesNotAppearInSearch()
    {
        var index = CosineIndex();
        var id = Guid.NewGuid();
        index.Insert(new VectorEntry(id, new float[] { 1f, 0f }));
        index.Remove(id);

        var results = index.Search(new float[] { 1f, 0f }, topK: 10);
        Assert.DoesNotContain(results, r => r.Entry.Id == id);
    }

    // ------------------------------------------------------------------ //
    //  Search — empty index and edge cases                                 //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Search_EmptyIndex_ReturnsEmptyListWithoutException()
    {
        var results = CosineIndex().Search(new float[] { 1f, 0f }, topK: 5);
        Assert.Empty(results);
    }

    [Fact]
    public void Search_TopKZero_ReturnsEmptyList()
    {
        var index = CosineIndex();
        index.Insert(new VectorEntry(Guid.NewGuid(), new float[] { 1f, 0f }));

        var results = index.Search(new float[] { 1f, 0f }, topK: 0);
        Assert.Empty(results);
    }

    [Fact]
    public void Search_TopKGreaterThanCount_ReturnsAllEntries()
    {
        var index = CosineIndex();
        index.Insert(new VectorEntry(Guid.NewGuid(), new float[] { 1f, 0f }));
        index.Insert(new VectorEntry(Guid.NewGuid(), new float[] { 0f, 1f }));

        var results = index.Search(new float[] { 1f, 0f }, topK: 100);
        Assert.Equal(2, results.Count);
    }

    // ------------------------------------------------------------------ //
    //  Search — single entry                                               //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Search_SingleEntry_ReturnsItAsTopOne()
    {
        var index = CosineIndex();
        var id = Guid.NewGuid();
        index.Insert(new VectorEntry(id, new float[] { 1f, 0f }));

        var results = index.Search(new float[] { 1f, 0f }, topK: 1);

        Assert.Single(results);
        Assert.Equal(id, results[0].Entry.Id);
    }

    // ------------------------------------------------------------------ //
    //  Search — cosine similarity ordering                                 //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Search_CosineMetric_ResultsOrderedDescendingByScore()
    {
        // Three orthogonal one-hot vectors. Query [1,0,0] should rank:
        //   idA (score ≈ 1) > idB (score = 0) = idC (score = 0)
        var index = CosineIndex();
        var idA = Guid.NewGuid();
        var idB = Guid.NewGuid();
        var idC = Guid.NewGuid();

        index.Insert(new VectorEntry(idA, new float[] { 1f, 0f, 0f }));
        index.Insert(new VectorEntry(idB, new float[] { 0f, 1f, 0f }));
        index.Insert(new VectorEntry(idC, new float[] { 0f, 0f, 1f }));

        var results = index.Search(new float[] { 1f, 0f, 0f }, topK: 3);

        Assert.Equal(3, results.Count);
        Assert.Equal(idA, results[0].Entry.Id);
        Assert.Equal(1f, results[0].Score, precision: 5);
        Assert.True(results[0].Score >= results[1].Score);
        Assert.True(results[1].Score >= results[2].Score);
    }

    [Fact]
    public void Search_CosineMetric_TopK_LimitsResultCount()
    {
        var index = CosineIndex();
        for (int i = 0; i < 10; i++)
            index.Insert(new VectorEntry(Guid.NewGuid(), new float[] { (float)i + 1f, 1f }));

        var results = index.Search(new float[] { 1f, 0f }, topK: 3);
        Assert.Equal(3, results.Count);
    }

    [Fact]
    public void Search_CosineMetric_KnownRanking_IsCorrect()
    {
        // [1,1] has cosine similarity ~0.707 with [1,0]; [1,0] has similarity 1.0.
        var index = CosineIndex();
        var idExact = Guid.NewGuid();
        var idPartial = Guid.NewGuid();

        index.Insert(new VectorEntry(idExact,   new float[] { 1f, 0f }));
        index.Insert(new VectorEntry(idPartial, new float[] { 1f, 1f }));

        var results = index.Search(new float[] { 1f, 0f }, topK: 2);

        Assert.Equal(idExact, results[0].Entry.Id);
        Assert.Equal(idPartial, results[1].Entry.Id);
        Assert.True(results[0].Score > results[1].Score);
    }

    // ------------------------------------------------------------------ //
    //  Search — Euclidean distance ordering                                //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Search_EuclideanMetric_ResultsOrderedAscendingByScore()
    {
        // Distances from origin [0,0]: id1=1, id2=2, id3=3
        var index = EuclideanIndex();
        var id1 = Guid.NewGuid();
        var id2 = Guid.NewGuid();
        var id3 = Guid.NewGuid();

        // Insert in non-sorted order to confirm the index sorts them.
        index.Insert(new VectorEntry(id3, new float[] { 3f, 0f }));
        index.Insert(new VectorEntry(id1, new float[] { 1f, 0f }));
        index.Insert(new VectorEntry(id2, new float[] { 2f, 0f }));

        var results = index.Search(new float[] { 0f, 0f }, topK: 3);

        Assert.Equal(3, results.Count);
        Assert.Equal(id1, results[0].Entry.Id);
        Assert.Equal(id2, results[1].Entry.Id);
        Assert.Equal(id3, results[2].Entry.Id);
        Assert.True(results[0].Score <= results[1].Score);
        Assert.True(results[1].Score <= results[2].Score);
    }

    [Fact]
    public void Search_EuclideanMetric_IdenticalVector_ScoreIsZero()
    {
        var index = EuclideanIndex();
        var id = Guid.NewGuid();
        var v = new float[] { 3f, 4f };
        index.Insert(new VectorEntry(id, v));

        var results = index.Search(v, topK: 1);

        Assert.Single(results);
        Assert.Equal(id, results[0].Entry.Id);
        Assert.Equal(0f, results[0].Score, precision: 5);
    }
}
