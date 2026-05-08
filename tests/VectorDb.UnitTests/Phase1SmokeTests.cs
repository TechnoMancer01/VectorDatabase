using VectorDb.Models;
using VectorDb.Index;
using VectorDb.Similarity;
using VectorDb.Storage;

namespace VectorDb.UnitTests;

/// <summary>
/// Confirms that all Phase 1 types and interfaces exist, compile, and
/// enforce their documented contracts. These tests do not require any
/// Phase 2+ implementations; they verify models and interface shapes only.
/// </summary>
public class Phase1SmokeTests
{
    // -------------------------------------------------------------------------
    // VectorEntry
    // -------------------------------------------------------------------------

    [Fact]
    public void VectorEntry_Constructor_SetsAllProperties()
    {
        var id = Guid.NewGuid();
        var vector = new float[] { 1f, 2f, 3f };
        var metadata = new Dictionary<string, string> { ["key"] = "value" };

        var entry = new VectorEntry(id, vector, metadata);

        Assert.Equal(id, entry.Id);
        Assert.Equal(vector, entry.Vector);
        Assert.Equal(metadata, entry.Metadata);
    }

    [Fact]
    public void VectorEntry_NullMetadata_DefaultsToEmptyDictionary()
    {
        var entry = new VectorEntry(Guid.NewGuid(), new float[] { 1f }, null);

        Assert.NotNull(entry.Metadata);
        Assert.Empty(entry.Metadata);
    }

    [Fact]
    public void VectorEntry_OmittedMetadata_DefaultsToEmptyDictionary()
    {
        // Calls the constructor without the optional metadata parameter
        var entry = new VectorEntry(Guid.NewGuid(), new float[] { 1f });

        Assert.NotNull(entry.Metadata);
        Assert.Empty(entry.Metadata);
    }

    [Fact]
    public void VectorEntry_NullVector_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() =>
            new VectorEntry(Guid.NewGuid(), null!));
    }

    [Fact]
    public void VectorEntry_EmptyVector_ThrowsArgumentException()
    {
        Assert.Throws<ArgumentException>(() =>
            new VectorEntry(Guid.NewGuid(), Array.Empty<float>()));
    }

    // -------------------------------------------------------------------------
    // SearchResult
    // -------------------------------------------------------------------------

    [Fact]
    public void SearchResult_Constructor_SetsEntryAndScore()
    {
        var entry = new VectorEntry(Guid.NewGuid(), new float[] { 1f });
        var result = new SearchResult(entry, 0.95f);

        Assert.Equal(entry, result.Entry);
        Assert.Equal(0.95f, result.Score);
    }

    [Fact]
    public void SearchResult_Score_CanBeNegative()
    {
        // Cosine similarity is in [-1, 1]; negative scores must be representable.
        var entry = new VectorEntry(Guid.NewGuid(), new float[] { 1f });
        var result = new SearchResult(entry, -0.5f);

        Assert.Equal(-0.5f, result.Score);
    }

    // -------------------------------------------------------------------------
    // Interface shape verification (compile-time; presence of methods/properties)
    // These tests confirm the interfaces match the AGENTS.md contract exactly.
    // -------------------------------------------------------------------------

    [Fact]
    public void IVectorIndex_InterfaceHasRequiredMembers()
    {
        var type = typeof(IVectorIndex);

        Assert.NotNull(type.GetMethod("Insert"));
        Assert.NotNull(type.GetMethod("Remove"));
        Assert.NotNull(type.GetMethod("Search"));
        Assert.NotNull(type.GetProperty("Count"));
    }

    [Fact]
    public void IVectorStore_InterfaceHasRequiredMembers()
    {
        var type = typeof(IVectorStore);

        Assert.NotNull(type.GetMethod("Upsert"));
        Assert.NotNull(type.GetMethod("Get"));
        Assert.NotNull(type.GetMethod("Delete"));
        Assert.NotNull(type.GetMethod("GetAll"));
        Assert.NotNull(type.GetMethod("Persist"));
        Assert.NotNull(type.GetMethod("Load"));
    }

    [Fact]
    public void ISimilarityMetric_InterfaceHasRequiredMembers()
    {
        var type = typeof(ISimilarityMetric);

        Assert.NotNull(type.GetMethod("Compute"));
        Assert.NotNull(type.GetProperty("HigherIsBetter"));
    }
}
