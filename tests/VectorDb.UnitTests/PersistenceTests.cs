using VectorDb.Models;
using VectorDb.Storage;

namespace VectorDb.UnitTests;

/// <summary>
/// Tests for <see cref="BinaryFileVectorStore"/> round-trip persistence.
/// </summary>
public sealed class PersistenceTests : IDisposable
{
    private readonly string _tempFile = Path.GetTempFileName();

    public void Dispose()
    {
        if (File.Exists(_tempFile))
            File.Delete(_tempFile);

        // Clean up any leftover temp file from atomic-rename logic.
        string tmp = _tempFile + ".tmp";
        if (File.Exists(tmp))
            File.Delete(tmp);
    }

    // ------------------------------------------------------------------ //
    //  Load on missing file                                                //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Load_MissingFile_ProducesEmptyStore()
    {
        // Use a path that definitely doesn't exist.
        string missingPath = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".vdb");
        var store = new BinaryFileVectorStore(missingPath);

        // Must not throw.
        store.Load();

        Assert.Empty(store.GetAll());
    }

    // ------------------------------------------------------------------ //
    //  Basic round-trip                                                    //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Persist_ThenLoad_RestoresAllEntries()
    {
        var entries = new[]
        {
            new VectorEntry(Guid.NewGuid(), new float[] { 1f, 0f, 0f }, null),
            new VectorEntry(Guid.NewGuid(), new float[] { 0f, 1f, 0f }, null),
            new VectorEntry(Guid.NewGuid(), new float[] { 0f, 0f, 1f }, null),
        };

        // Write.
        var writeStore = new BinaryFileVectorStore(_tempFile);
        foreach (var e in entries)
            writeStore.Upsert(e);
        writeStore.Persist();

        // Read into a fresh store instance.
        var readStore = new BinaryFileVectorStore(_tempFile);
        readStore.Load();

        var loaded = readStore.GetAll().ToDictionary(e => e.Id);
        Assert.Equal(entries.Length, loaded.Count);

        foreach (var original in entries)
        {
            Assert.True(loaded.ContainsKey(original.Id));
            Assert.Equal(original.Vector, loaded[original.Id].Vector);
        }
    }

    // ------------------------------------------------------------------ //
    //  Metadata round-trip                                                 //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Persist_ThenLoad_PreservesMetadata()
    {
        var id = Guid.NewGuid();
        var metadata = new Dictionary<string, string>
        {
            ["source"] = "unit-test",
            ["label"]  = "cat",
            ["score"]  = "0.99",
        };
        var entry = new VectorEntry(id, new float[] { 1f, 2f, 3f }, metadata);

        var writeStore = new BinaryFileVectorStore(_tempFile);
        writeStore.Upsert(entry);
        writeStore.Persist();

        var readStore = new BinaryFileVectorStore(_tempFile);
        readStore.Load();

        var loaded = readStore.Get(id);
        Assert.NotNull(loaded);
        Assert.Equal(metadata.Count, loaded!.Metadata.Count);
        foreach (var kvp in metadata)
        {
            Assert.True(loaded.Metadata.ContainsKey(kvp.Key));
            Assert.Equal(kvp.Value, loaded.Metadata[kvp.Key]);
        }
    }

    // ------------------------------------------------------------------ //
    //  Empty metadata round-trip                                           //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Persist_ThenLoad_PreservesEmptyMetadata()
    {
        var id = Guid.NewGuid();
        var entry = new VectorEntry(id, new float[] { 0.5f, -0.5f }, null);

        var writeStore = new BinaryFileVectorStore(_tempFile);
        writeStore.Upsert(entry);
        writeStore.Persist();

        var readStore = new BinaryFileVectorStore(_tempFile);
        readStore.Load();

        var loaded = readStore.Get(id);
        Assert.NotNull(loaded);
        Assert.Empty(loaded!.Metadata);
    }

    // ------------------------------------------------------------------ //
    //  Vector values are byte-exact after round-trip                       //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Persist_ThenLoad_VectorValuesAreExact()
    {
        // Use a high-precision float that would degrade if stored as text.
        var vector = new float[] { MathF.PI, MathF.E, MathF.Sqrt(2f), -0.000001f, 1e30f };
        var id = Guid.NewGuid();
        var entry = new VectorEntry(id, vector, null);

        var writeStore = new BinaryFileVectorStore(_tempFile);
        writeStore.Upsert(entry);
        writeStore.Persist();

        var readStore = new BinaryFileVectorStore(_tempFile);
        readStore.Load();

        var loaded = readStore.Get(id);
        Assert.NotNull(loaded);
        Assert.Equal(vector.Length, loaded!.Vector.Length);
        for (int i = 0; i < vector.Length; i++)
            Assert.Equal(vector[i], loaded.Vector[i]); // bit-exact (binary storage)
    }

    // ------------------------------------------------------------------ //
    //  Upsert replaces existing entry in memory                           //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Upsert_SameId_ReplacesEntry()
    {
        var id = Guid.NewGuid();
        var store = new BinaryFileVectorStore(_tempFile);

        store.Upsert(new VectorEntry(id, new float[] { 1f, 0f }, null));
        store.Upsert(new VectorEntry(id, new float[] { 0f, 1f }, null));

        Assert.Single(store.GetAll());
        Assert.Equal(new float[] { 0f, 1f }, store.Get(id)!.Vector);
    }

    // ------------------------------------------------------------------ //
    //  Delete removes entry from memory                                    //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Delete_ExistingEntry_RemovesItFromMemory()
    {
        var id = Guid.NewGuid();
        var store = new BinaryFileVectorStore(_tempFile);
        store.Upsert(new VectorEntry(id, new float[] { 1f }, null));

        store.Delete(id);

        Assert.Null(store.Get(id));
        Assert.Empty(store.GetAll());
    }

    // ------------------------------------------------------------------ //
    //  Persist overwrites — deleted entries do not reappear on reload      //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Delete_ThenPersistAndLoad_DeletedEntryDoesNotReturn()
    {
        var id = Guid.NewGuid();
        var store = new BinaryFileVectorStore(_tempFile);
        store.Upsert(new VectorEntry(id, new float[] { 1f, 2f, 3f }, null));
        store.Persist();

        // Delete and flush.
        store.Delete(id);
        store.Persist();

        // Fresh store.
        var readStore = new BinaryFileVectorStore(_tempFile);
        readStore.Load();

        Assert.Null(readStore.Get(id));
        Assert.Empty(readStore.GetAll());
    }

    // ------------------------------------------------------------------ //
    //  Unicode keys and values in metadata                                 //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Persist_ThenLoad_UnicodeMetadataRoundTrips()
    {
        var id = Guid.NewGuid();
        var metadata = new Dictionary<string, string>
        {
            ["emoji"]    = "🚀🌍",
            ["japanese"] = "日本語",
            ["arabic"]   = "مرحبا",
        };
        var entry = new VectorEntry(id, new float[] { 1f }, metadata);

        var writeStore = new BinaryFileVectorStore(_tempFile);
        writeStore.Upsert(entry);
        writeStore.Persist();

        var readStore = new BinaryFileVectorStore(_tempFile);
        readStore.Load();

        var loaded = readStore.Get(id);
        Assert.NotNull(loaded);
        foreach (var kvp in metadata)
            Assert.Equal(kvp.Value, loaded!.Metadata[kvp.Key]);
    }
}
