using System;
using System.Collections.Generic;
using System.IO;
using VectorDb;
using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;
using VectorDb.Storage;

namespace VectorDb.IntegrationTests;

/// <summary>
/// Disables parallel execution within this collection.
/// Each test touches disk, so serialising them prevents file-access races even
/// when each test uses its own temp path.
/// </summary>
[CollectionDefinition("NoDiskParallelism", DisableParallelization = true)]
public sealed class NoDiskParallelismDefinition { }

/// <summary>
/// End-to-end integration tests for the full pipeline:
/// <see cref="VectorDatabase"/> composed with <see cref="BinaryFileVectorStore"/>
/// and <see cref="HnswIndex"/>.
/// </summary>
/// <remarks>
/// Each test allocates its own unique temp-file path (never shared). The paths
/// are registered at allocation time and deleted unconditionally in <see cref="Dispose"/>.
/// </remarks>
[Collection("NoDiskParallelism")]
public sealed class EndToEndTests : IDisposable
{
    // ------------------------------------------------------------------ //
    //  Infrastructure                                                      //
    // ------------------------------------------------------------------ //

    private readonly List<string> _tempFiles = new();

    /// <summary>
    /// Returns a path in the system temp directory that does NOT yet exist on
    /// disk. Registers it for cleanup in <see cref="Dispose"/>.
    /// </summary>
    private string AllocTempPath()
    {
        var path = Path.Combine(Path.GetTempPath(), $"vdb_it_{Guid.NewGuid():N}.bin");
        _tempFiles.Add(path);
        return path;
    }

    /// <summary>
    /// Creates a <see cref="VectorDatabase"/> backed by the real production combo:
    /// <see cref="BinaryFileVectorStore"/> + <see cref="HnswIndex"/> with
    /// <see cref="CosineSimilarity"/>.
    /// </summary>
    private static VectorDatabase MakeDb(string path) =>
        new(
            new BinaryFileVectorStore(path),
            new HnswIndex(
                new CosineSimilarity(),
                m: 8, mMax0: 16, efConstruction: 50, efSearch: 20, seed: 42));

    /// <summary>Returns a random unit vector of the given dimension.</summary>
    private static float[] RandomUnitVector(int dimensions, Random rng)
    {
        var v = new float[dimensions];
        float sumSq = 0f;
        for (int i = 0; i < dimensions; i++)
        {
            v[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            sumSq += v[i] * v[i];
        }
        float mag = MathF.Sqrt(sumSq);
        for (int i = 0; i < dimensions; i++)
            v[i] /= mag;
        return v;
    }

    public void Dispose()
    {
        foreach (var path in _tempFiles)
        {
            if (File.Exists(path))
                File.Delete(path);

            // Clean up any leftover temp file left by the atomic-rename logic.
            string tmp = path + ".tmp";
            if (File.Exists(tmp))
                File.Delete(tmp);
        }
    }

    // ------------------------------------------------------------------ //
    //  Test 1 — Top-1 consistent before and after save/load               //
    // ------------------------------------------------------------------ //

    [Fact]
    public void SaveLoad_FullRoundTrip_Top1SearchResultConsistent()
    {
        // Add 50 random 16-D vectors to a database, capture the top-1 result
        // for a query, save, create a new database instance, load, and assert
        // the top-1 result is the same entry (by ID).
        var path = AllocTempPath();
        var rng = new Random(11);
        const int count = 50;
        const int dims = 16;

        var db1 = MakeDb(path);
        for (int i = 0; i < count; i++)
            db1.Add(new VectorEntry(Guid.NewGuid(), RandomUnitVector(dims, rng)));

        float[] query = RandomUnitVector(dims, rng);
        var resultsBefore = db1.Search(query, topK: 1);
        db1.Save();

        // Fresh VectorDatabase instance — index is empty until Load() is called.
        var db2 = MakeDb(path);
        db2.Load();
        var resultsAfter = db2.Search(query, topK: 1);

        Assert.NotEmpty(resultsBefore);
        Assert.NotEmpty(resultsAfter);
        Assert.Equal(resultsBefore[0].Entry.Id, resultsAfter[0].Entry.Id);
    }

    // ------------------------------------------------------------------ //
    //  Test 2 — Count consistent after reload                             //
    // ------------------------------------------------------------------ //

    [Fact]
    public void SaveLoad_Count_MatchesAfterReload()
    {
        // Assert that Count reported by a reloaded database equals the number
        // of entries that were added and saved by the original instance.
        var path = AllocTempPath();
        var rng = new Random(22);
        const int count = 30;
        const int dims = 8;

        var db1 = MakeDb(path);
        for (int i = 0; i < count; i++)
            db1.Add(new VectorEntry(Guid.NewGuid(), RandomUnitVector(dims, rng)));
        db1.Save();

        var db2 = MakeDb(path);
        db2.Load();

        Assert.Equal(count, db2.Count);
    }

    // ------------------------------------------------------------------ //
    //  Test 3 — Remove then save/load: deleted entry absent after reload  //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Remove_ThenSaveLoad_RemovedEntryAbsentAfterReload()
    {
        // Remove an entry from the store AND the HNSW graph, persist, then
        // reload. The entry must not appear in any search result.
        var path = AllocTempPath();
        var rng = new Random(33);
        const int dims = 8;

        var target = new VectorEntry(
            Guid.NewGuid(),
            RandomUnitVector(dims, rng),
            new Dictionary<string, string> { ["label"] = "delete-me" });

        var other = new VectorEntry(Guid.NewGuid(), RandomUnitVector(dims, rng));

        var db1 = MakeDb(path);
        db1.Add(target);
        db1.Add(other);
        db1.Remove(target.Id);
        db1.Save();

        var db2 = MakeDb(path);
        db2.Load();

        Assert.Equal(1, db2.Count);

        // Query near the deleted entry's own vector — it must never surface.
        var results = db2.Search(target.Vector, topK: 10);
        Assert.DoesNotContain(results, r => r.Entry.Id == target.Id);
    }

    // ------------------------------------------------------------------ //
    //  Test 4 — Metadata preserved through the full pipeline              //
    // ------------------------------------------------------------------ //

    [Fact]
    public void SaveLoad_Metadata_PreservedThroughFullPipeline()
    {
        // Metadata key/value pairs must survive: Add → Save → Load → Search.
        var path = AllocTempPath();
        var id = Guid.NewGuid();
        var meta = new Dictionary<string, string>
        {
            ["source"] = "integration-test",
            ["label"]  = "cat",
            ["score"]  = "0.99",
        };
        var entry = new VectorEntry(id, new float[] { 1f, 0f, 0f }, meta);

        var db1 = MakeDb(path);
        db1.Add(entry);
        db1.Save();

        var db2 = MakeDb(path);
        db2.Load();

        var results = db2.Search(new float[] { 1f, 0f, 0f }, topK: 1);

        Assert.Single(results);
        Assert.Equal(id, results[0].Entry.Id);
        Assert.Equal("integration-test", results[0].Entry.Metadata["source"]);
        Assert.Equal("cat",              results[0].Entry.Metadata["label"]);
        Assert.Equal("0.99",             results[0].Entry.Metadata["score"]);
    }

    // ------------------------------------------------------------------ //
    //  Test 5 — Load on a missing file: silent, empty database            //
    // ------------------------------------------------------------------ //

    [Fact]
    public void Load_MissingFile_SilentAndEmptyDatabase()
    {
        // Path is registered for cleanup but the file is never created.
        var path = AllocTempPath();

        var db = MakeDb(path);
        var ex = Record.Exception(() => db.Load());

        Assert.Null(ex);
        Assert.Equal(0, db.Count);
        Assert.Empty(db.Search(new float[] { 1f, 0f }, topK: 5));
    }

    // ------------------------------------------------------------------ //
    //  Test 6 — Multiple save/load cycles maintain correct state          //
    // ------------------------------------------------------------------ //

    [Fact]
    public void SaveLoad_MultipleCycles_StateRemainsCorrect()
    {
        // Perform two add→save→reload→modify cycles.
        // After each reload the count must match the expected live-entry count.
        var path = AllocTempPath();
        var rng = new Random(66);
        const int dims = 8;

        var db = MakeDb(path);
        var ids = new List<Guid>();

        // Cycle 1: add 10 entries, save, reload.
        for (int i = 0; i < 10; i++)
        {
            var e = new VectorEntry(Guid.NewGuid(), RandomUnitVector(dims, rng));
            ids.Add(e.Id);
            db.Add(e);
        }
        db.Save();

        db = MakeDb(path);
        db.Load();
        Assert.Equal(10, db.Count);

        // Cycle 2: add 5 more, remove 2 from cycle 1, save, reload.
        for (int i = 0; i < 5; i++)
            db.Add(new VectorEntry(Guid.NewGuid(), RandomUnitVector(dims, rng)));

        db.Remove(ids[0]);
        db.Remove(ids[1]);
        db.Save();

        db = MakeDb(path);
        db.Load();

        // 10 original + 5 added − 2 removed = 13
        Assert.Equal(13, db.Count);
    }

    // ------------------------------------------------------------------ //
    //  Test 7 — HNSW after reload matches FlatIndex oracle                //
    // ------------------------------------------------------------------ //

    [Fact]
    public void SaveLoad_ReloadedHnsw_MatchesFlatIndexOracle_Top1()
    {
        // After a save/load cycle, VectorDatabase.Load() rebuilds the HNSW graph
        // by re-inserting all entries from the store.  The resulting search
        // results must match the brute-force FlatIndex for a set of queries.
        var path = AllocTempPath();
        var rng = new Random(77);
        const int count = 40;
        const int dims  = 16;

        var metric  = new CosineSimilarity();
        var entries = new List<VectorEntry>(count);
        for (int i = 0; i < count; i++)
            entries.Add(new VectorEntry(Guid.NewGuid(), RandomUnitVector(dims, rng)));

        // Add and save.
        var db1 = new VectorDatabase(
            new BinaryFileVectorStore(path),
            new HnswIndex(metric, m: 8, mMax0: 16, efConstruction: 50, efSearch: 20, seed: 42));
        foreach (var e in entries)
            db1.Add(e);
        db1.Save();

        // Reload into a fresh instance (index is rebuilt internally by Load()).
        var db2 = new VectorDatabase(
            new BinaryFileVectorStore(path),
            new HnswIndex(metric, m: 8, mMax0: 16, efConstruction: 50, efSearch: 20, seed: 42));
        db2.Load();

        // Build the FlatIndex brute-force oracle from the same set of entries.
        var flat = new FlatIndex(metric);
        foreach (var e in entries)
            flat.Insert(e);

        // Assert top-1 matches across 20 random queries.
        for (int q = 0; q < 20; q++)
        {
            float[] query    = RandomUnitVector(dims, rng);
            var flatTop1     = flat.Search(query, topK: 1);
            var hnswReloaded = db2.Search(query, topK: 1);

            Assert.NotEmpty(flatTop1);
            Assert.NotEmpty(hnswReloaded);
            Assert.Equal(flatTop1[0].Entry.Id, hnswReloaded[0].Entry.Id);
        }
    }
}
