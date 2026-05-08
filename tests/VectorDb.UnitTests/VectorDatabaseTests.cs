using System;
using System.Collections.Generic;
using System.IO;
using VectorDb;
using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;
using VectorDb.Storage;

namespace VectorDb.UnitTests;

/// <summary>
/// Tests for the <see cref="VectorDatabase"/> facade (Phase 6).
/// All tests use concrete implementations rather than mocks:
///   - <see cref="FlatIndex"/> as the in-memory index (deterministic, exhaustive)
///   - <see cref="BinaryFileVectorStore"/> with a per-test temp file for persistence tests
///   - An in-memory-only helper (<see cref="InMemoryVectorStore"/>) for non-persistence tests
/// </summary>
public sealed class VectorDatabaseTests : IDisposable
{
    // Shared metric for all tests
    private static readonly CosineSimilarity _metric = new();

    // Temp files allocated by this test class — cleaned up in Dispose()
    private readonly List<string> _tempFiles = new();

    // -----------------------------------------------------------------------
    // Minimal in-memory IVectorStore implementation for tests that do not
    // exercise disk persistence (avoids temp-file overhead for most tests).
    // -----------------------------------------------------------------------
    private sealed class InMemoryVectorStore : IVectorStore
    {
        private readonly Dictionary<Guid, VectorEntry> _data = new();

        public void Upsert(VectorEntry entry) => _data[entry.Id] = entry;
        public VectorEntry? Get(Guid id) => _data.TryGetValue(id, out var e) ? e : null;
        public void Delete(Guid id) => _data.Remove(id);
        public IEnumerable<VectorEntry> GetAll() => _data.Values;
        public void Persist() { /* no-op */ }
        public void Load()    { /* no-op */ }
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private VectorDatabase MakeDb() =>
        new(new InMemoryVectorStore(), new FlatIndex(_metric));

    private VectorDatabase MakeDbWithFile(string path) =>
        new(new BinaryFileVectorStore(path), new FlatIndex(_metric));

    private string AllocTempFile()
    {
        var path = Path.Combine(Path.GetTempPath(), $"vdb_test_{Guid.NewGuid():N}.bin");
        _tempFiles.Add(path);
        return path;
    }

    private static VectorEntry MakeEntry(params float[] vector) =>
        new(Guid.NewGuid(), vector, new Dictionary<string, string>());

    private static VectorEntry MakeEntry(Guid id, params float[] vector) =>
        new(id, vector, new Dictionary<string, string>());

    // -----------------------------------------------------------------------
    // Constructor / argument validation
    // -----------------------------------------------------------------------

    [Fact]
    public void Constructor_NullStore_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>(() =>
            new VectorDatabase(null!, new FlatIndex(_metric)));
    }

    [Fact]
    public void Constructor_NullIndex_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>(() =>
            new VectorDatabase(new InMemoryVectorStore(), null!));
    }

    // -----------------------------------------------------------------------
    // Count
    // -----------------------------------------------------------------------

    [Fact]
    public void Count_EmptyDatabase_ReturnsZero()
    {
        var db = MakeDb();
        Assert.Equal(0, db.Count);
    }

    [Fact]
    public void Count_AfterAddingEntries_ReflectsInserts()
    {
        var db = MakeDb();

        db.Add(MakeEntry(1f, 0f));
        db.Add(MakeEntry(0f, 1f));
        db.Add(MakeEntry(1f, 1f));

        Assert.Equal(3, db.Count);
    }

    // -----------------------------------------------------------------------
    // Add
    // -----------------------------------------------------------------------

    [Fact]
    public void Add_NullEntry_ThrowsArgumentNullException()
    {
        var db = MakeDb();
        Assert.Throws<ArgumentNullException>(() => db.Add(null!));
    }

    [Fact]
    public void Add_SingleEntry_SearchReturnsIt()
    {
        var db = MakeDb();
        var entry = MakeEntry(1f, 0f);

        db.Add(entry);
        var results = db.Search(new[] { 1f, 0f }, topK: 1);

        Assert.Single(results);
        Assert.Equal(entry.Id, results[0].Entry.Id);
    }

    [Fact]
    public void Add_DuplicateId_IdempotentCountUnchanged()
    {
        // FlatIndex treats Insert as an upsert so Count stays at 1.
        var db = MakeDb();
        var entry = MakeEntry(1f, 0f);

        db.Add(entry);
        db.Add(entry); // same id

        Assert.Equal(1, db.Count);
    }

    // -----------------------------------------------------------------------
    // Remove
    // -----------------------------------------------------------------------

    [Fact]
    public void Remove_ExistingEntry_DecrementsCount()
    {
        var db = MakeDb();
        var entry = MakeEntry(1f, 0f);
        db.Add(entry);

        db.Remove(entry.Id);

        Assert.Equal(0, db.Count);
    }

    [Fact]
    public void Remove_ExistingEntry_NoLongerAppearsInSearch()
    {
        var db = MakeDb();
        var target = MakeEntry(1f, 0f);
        db.Add(target);
        db.Add(MakeEntry(0f, 1f));

        db.Remove(target.Id);
        var results = db.Search(new[] { 1f, 0f }, topK: 10);

        Assert.DoesNotContain(results, r => r.Entry.Id == target.Id);
    }

    [Fact]
    public void Remove_UnknownId_NoExceptionThrown()
    {
        var db = MakeDb();
        // Should be a no-op, not an exception.
        var ex = Record.Exception(() => db.Remove(Guid.NewGuid()));
        Assert.Null(ex);
    }

    // -----------------------------------------------------------------------
    // Search
    // -----------------------------------------------------------------------

    [Fact]
    public void Search_EmptyDatabase_ReturnsEmptyList()
    {
        var db = MakeDb();
        var results = db.Search(new[] { 1f, 0f }, topK: 5);
        Assert.Empty(results);
    }

    [Fact]
    public void Search_TopKLargerThanCount_ReturnsAllEntries()
    {
        var db = MakeDb();
        db.Add(MakeEntry(1f, 0f));
        db.Add(MakeEntry(0f, 1f));

        var results = db.Search(new[] { 1f, 0f }, topK: 100);

        Assert.Equal(2, results.Count);
    }

    [Fact]
    public void Search_ReturnsTopKByScore()
    {
        var db = MakeDb();
        // Three vectors; query is aligned with the first.
        var close  = MakeEntry(1f, 0f);
        var medium = MakeEntry(1f, 1f);
        var far    = MakeEntry(0f, 1f);

        db.Add(close);
        db.Add(medium);
        db.Add(far);

        var results = db.Search(new[] { 1f, 0f }, topK: 1);

        Assert.Single(results);
        Assert.Equal(close.Id, results[0].Entry.Id);
    }

    [Fact]
    public void Search_DefaultTopK_IsTen()
    {
        var db = MakeDb();
        for (var i = 0; i < 20; i++)
            db.Add(MakeEntry(1f, (float)i));

        var results = db.Search(new[] { 1f, 0f });

        Assert.Equal(10, results.Count);
    }

    // -----------------------------------------------------------------------
    // Save / Load — round-trip with BinaryFileVectorStore
    // -----------------------------------------------------------------------

    [Fact]
    public void SaveLoad_RoundTrip_AllEntriesRestored()
    {
        var path = AllocTempFile();

        var id1 = Guid.NewGuid();
        var id2 = Guid.NewGuid();
        var id3 = Guid.NewGuid();

        // Populate and save.
        var db1 = MakeDbWithFile(path);
        db1.Add(MakeEntry(id1, 1f, 0f));
        db1.Add(MakeEntry(id2, 0f, 1f));
        db1.Add(MakeEntry(id3, 1f, 1f));
        db1.Save();

        // Fresh database — load from disk.
        var db2 = MakeDbWithFile(path);
        db2.Load();

        Assert.Equal(3, db2.Count);
    }

    [Fact]
    public void SaveLoad_RoundTrip_SearchStillWorks()
    {
        var path = AllocTempFile();

        var target = MakeEntry(Guid.NewGuid(), 1f, 0f);

        var db1 = MakeDbWithFile(path);
        db1.Add(target);
        db1.Add(MakeEntry(0f, 1f));
        db1.Save();

        var db2 = MakeDbWithFile(path);
        db2.Load();

        var results = db2.Search(new[] { 1f, 0f }, topK: 1);

        Assert.Single(results);
        Assert.Equal(target.Id, results[0].Entry.Id);
    }

    [Fact]
    public void Load_MissingFile_LeavesEmptyDatabase()
    {
        // File deliberately does not exist.
        var path = Path.Combine(Path.GetTempPath(), $"vdb_notexist_{Guid.NewGuid():N}.bin");
        _tempFiles.Add(path); // register for cleanup, even if it's never created

        var db = MakeDbWithFile(path);
        db.Load(); // must not throw

        Assert.Equal(0, db.Count);
    }

    [Fact]
    public void Save_ThenLoad_MetadataPreserved()
    {
        var path = AllocTempFile();
        var id = Guid.NewGuid();
        var meta = new Dictionary<string, string> { ["colour"] = "blue", ["size"] = "large" };
        var entry = new VectorEntry(id, new[] { 1f, 0f }, meta);

        var db1 = MakeDbWithFile(path);
        db1.Add(entry);
        db1.Save();

        var db2 = MakeDbWithFile(path);
        db2.Load();

        var results = db2.Search(new[] { 1f, 0f }, topK: 1);
        Assert.Single(results);
        Assert.Equal("blue",  results[0].Entry.Metadata["colour"]);
        Assert.Equal("large", results[0].Entry.Metadata["size"]);
    }

    // -----------------------------------------------------------------------
    // Load rebuilds the index from the store contents
    // -----------------------------------------------------------------------

    [Fact]
    public void Load_RebuildsIndex_InsertedEntriesAreSearchable()
    {
        // Simulate the case where a fresh index is created, then Load is called.
        // The store already has data (we load a previously-saved file).
        var path = AllocTempFile();

        var id = Guid.NewGuid();

        var db1 = MakeDbWithFile(path);
        db1.Add(new VectorEntry(id, new[] { 1f, 0f }, []));
        db1.Save();

        // New database — index starts empty, load rebuilds it.
        var freshStore = new BinaryFileVectorStore(path);
        var freshIndex = new FlatIndex(_metric);
        var db2 = new VectorDatabase(freshStore, freshIndex);
        db2.Load();

        Assert.Equal(1, db2.Count);
        var results = db2.Search(new[] { 1f, 0f }, topK: 1);
        Assert.Single(results);
        Assert.Equal(id, results[0].Entry.Id);
    }

    // -----------------------------------------------------------------------
    // Teardown
    // -----------------------------------------------------------------------

    public void Dispose()
    {
        foreach (var path in _tempFiles)
        {
            try { File.Delete(path); } catch { /* best-effort */ }
        }
    }
}
