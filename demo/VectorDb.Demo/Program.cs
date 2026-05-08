using System.Diagnostics;
using VectorDb;
using VectorDb.Index;
using VectorDb.Models;
using VectorDb.Similarity;
using VectorDb.Storage;

// ============================================================
//  VectorDb — Capability Demo
// ============================================================
//  Sections:
//    1. Semantic similarity with AI generated mock vector embeddings
//    2. Ranked search results with visible scores
//    3. Remove — deleted entries never appear in results
//    4. Disk persistence — save, reload, search again
//    5. Scale — HNSW vs brute-force (FlatIndex) timing
// ============================================================

const string Separator = "────────────────────────────────────────────────────────";

static void Header(string title)
{
    Console.WriteLine();
    Console.WriteLine(Separator);
    Console.WriteLine($"  {title}");
    Console.WriteLine(Separator);
}

// ──────────────────────────────────────────────────────────
//  Helpers — mock embeddings (no AI model required)
// ──────────────────────────────────────────────────────────

// Build a unit vector from an explicit float[].
static float[] Vec(params float[] values)
{
    float mag = MathF.Sqrt(values.Sum(x => x * x));
    return mag == 0f ? values : values.Select(x => x / mag).ToArray();
}

// Generate a random unit vector of a given dimension.
static float[] RandVec(int dims, Random rng)
{
    var v = Enumerable.Range(0, dims).Select(_ => (float)(rng.NextDouble() * 2 - 1)).ToArray();
    float mag = MathF.Sqrt(v.Sum(x => x * x));
    return v.Select(x => x / mag).ToArray();
}

// These 8-dimensional vectors encode rough "topic direction".
// Dims: [tech, science, art, music, food, sport, nature, finance]
var concepts = new (string Label, float[] Vector)[]
{
    ("Machine Learning",   Vec(0.9f,  0.8f,  0.1f,  0.0f,  0.0f,  0.0f,  0.1f,  0.2f)),
    ("Neural Networks",    Vec(0.85f, 0.75f, 0.05f, 0.0f,  0.0f,  0.0f,  0.05f, 0.15f)),
    ("Deep Learning",      Vec(0.88f, 0.82f, 0.08f, 0.0f,  0.0f,  0.0f,  0.05f, 0.1f)),
    ("Impressionist Art",  Vec(0.05f, 0.1f,  0.95f, 0.3f,  0.1f,  0.0f,  0.4f,  0.0f)),
    ("Jazz Music",         Vec(0.05f, 0.05f, 0.4f,  0.95f, 0.1f,  0.0f,  0.1f,  0.0f)),
    ("Classical Music",    Vec(0.05f, 0.1f,  0.5f,  0.92f, 0.05f, 0.0f,  0.1f,  0.0f)),
    ("Stock Markets",      Vec(0.3f,  0.2f,  0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  0.95f)),
    ("Italian Cuisine",    Vec(0.0f,  0.1f,  0.3f,  0.1f,  0.95f, 0.1f,  0.2f,  0.0f)),
};

// ============================================================
//  SECTION 1 + 2: Semantic similarity & ranked search
// ============================================================
Header("1 & 2 — Semantic Similarity + Ranked Search");

var metric = new CosineSimilarity();
var db     = new VectorDatabase(new BinaryFileVectorStore("demo_vectors.bin"), new HnswIndex(metric, m: 16, efConstruction: 200, efSearch: 50, seed: 42));

var idMap = new Dictionary<string, Guid>();
foreach (var (label, vector) in concepts)
{
    var id = Guid.NewGuid();
    idMap[label] = id;
    db.Add(new VectorEntry(id, vector, new() { ["label"] = label }));
}

Console.WriteLine($"Inserted {db.Count} concept vectors.\n");
Console.WriteLine("Each vector encodes a \"topic direction\" in 8-D space in the order of (tech, science, art, music, food, sport, nature, finance).");

// Query: something close to "Machine Learning"
float[] query = Vec(0.88f, 0.80f, 0.1f, 0.0f, 0.0f, 0.0f, 0.05f, 0.18f);
Console.WriteLine($"Query vector: close to \"Machine Learning\" direction");
Console.WriteLine($"  Using vector ({string.Join(", ", query)})");
Console.WriteLine();

var results = db.Search(query, topK: 5);
Console.WriteLine("Top-5 results (cosine similarity — Higher is better):");
Console.WriteLine();
Console.WriteLine($"  {"Rank",-6} {"Score",-10} {"Label"}");
Console.WriteLine($"  {"────",-6} {"─────",-10} {"─────"}");
for (int i = 0; i < results.Count; i++)
{
    var r = results[i];
    string label = r.Entry.Metadata["label"];
    Console.WriteLine($"  {i + 1,-6} {r.Score,-10:F4} {label}");
}

// ============================================================
//  SECTION 3: Remove
// ============================================================
Header("3 — Remove: deleted entries never appear in results");

string removed = "Machine Learning";
db.Remove(idMap[removed]);
Console.WriteLine($"Removed \"{removed}\" from the database.");
Console.WriteLine($"Count after remove: {db.Count}");
Console.WriteLine("Remaining entries:");
int n = 1;
foreach (var e in db.GetAll())
{
    string label = e.Metadata.TryGetValue("label", out var l) ? l : e.Id.ToString();
    Console.WriteLine($"  {n++,-4} {label}");
}
Console.WriteLine();

var resultsAfterRemove = db.Search(query, topK: 5);
bool stillPresent = resultsAfterRemove.Any(r => r.Entry.Metadata["label"] == removed);
Console.WriteLine("Top result after removal:");
Console.WriteLine($"  Score={resultsAfterRemove[0].Score:F4}  Label={resultsAfterRemove[0].Entry.Metadata["label"]}");

// Restore for persistence demo
Console.WriteLine("Reinserting removed entry for remaining demo sections");
db.Add(new VectorEntry(idMap[removed], concepts.First(c => c.Label == removed).Vector,
    new() { ["label"] = removed }));

// ============================================================
//  SECTION 4: Disk persistence round-trip
// ============================================================
Header("4 — Persistence: save to disk, reload in a fresh instance");

var entriesBefore = db.GetAll().OrderBy(e => e.Id).ToList();

db.Save();
Console.WriteLine($"Saved {db.Count} entries (db1) demo_vectors.bin");

var db2 = new VectorDatabase(
    new BinaryFileVectorStore("demo_vectors.bin"),
    new HnswIndex(metric, seed: 42));
db2.Load();
Console.WriteLine($"Loaded {db2.Count} entries into a brand-new VectorDatabase instance (db2).");
Console.WriteLine();

// Verify the persistence round-trip by comparing every ID, vector, and metadata entry.
var entriesAfter = db2.GetAll().OrderBy(e => e.Id).ToDictionary(e => e.Id);

bool countMatch = entriesBefore.Count == db2.Count;
bool allVectorsMatch = true;
bool allMetadataMatch = true;

Console.WriteLine("Compare entries from db1 and db2");
foreach (var before in entriesBefore)
{
    if (!entriesAfter.TryGetValue(before.Id, out var after))
    {
        allVectorsMatch = false;
        allMetadataMatch = false;
        Console.WriteLine($"Missing entry: {before.Id}");
        continue;
    }

    bool vectorOk = before.Vector.Length == after.Vector.Length
        && before.Vector.Zip(after.Vector).All(p => MathF.Abs(p.First - p.Second) < 1e-6f);
    bool metaOk = before.Metadata.Count == after.Metadata.Count
        && before.Metadata.All(kv => after.Metadata.TryGetValue(kv.Key, out var v) && v == kv.Value);

    allVectorsMatch &= vectorOk;
    allMetadataMatch &= metaOk;

    string label = before.Metadata.TryGetValue("label", out var l) ? l : before.Id.ToString();
    Console.WriteLine($"  {(vectorOk && metaOk ? "(Correct)  " : "(Incorrect)  ")} {label,-22}  vector={(vectorOk ? "match" : "MISMATCH")}  metadata={(metaOk ? "match" : "MISMATCH")}");
}

Console.WriteLine();
if (countMatch && allVectorsMatch && allMetadataMatch)
    Console.WriteLine("Persistence round-trip verified - all entries, vectors, and metadata are identical.");
else
    Console.WriteLine($"Round-trip FAILED  count={(countMatch ? "ok" : "mismatch")}  vectors={(allVectorsMatch ? "ok" : "mismatch")}  metadata={(allMetadataMatch ? "ok" : "mismatch")}");

// ============================================================
//  SECTION 5: HNSW vs FlatIndex — speed at scale
// ============================================================
Header("5 — Performance: HNSW vs Brute-Force FlatIndex");

const int VectorCount = 10_000;
const int Dimensions  = 32;
const int Queries     = 200;
const int TopK        = 10;

Console.WriteLine($"Building indexes with {VectorCount:N0} random {Dimensions}-D unit vectors...");

var rng     = new Random(1234);
// Create entries once — same Guid IDs go into both indexes for a valid recall check.
var entries = Enumerable.Range(0, VectorCount)
    .Select(_ => new VectorEntry(Guid.NewGuid(), RandVec(Dimensions, rng), []))
    .ToList();
var queryVecs = Enumerable.Range(0, Queries).Select(_ => RandVec(Dimensions, rng)).ToArray();

var flatIndex = new FlatIndex(metric);
var hnswIndex = new HnswIndex(metric, m: 16, efConstruction: 100, efSearch: 100, seed: 42);

// ── Insert into FlatIndex ──
var swFlat = Stopwatch.StartNew();
foreach (var e in entries) flatIndex.Insert(e);
swFlat.Stop();
Console.WriteLine($"  FlatIndex insert {VectorCount:N0} vectors: {swFlat.ElapsedMilliseconds} ms");

// ── Insert into HnswIndex ──
var swHnsw = Stopwatch.StartNew();
foreach (var e in entries) hnswIndex.Insert(e);
swHnsw.Stop();
Console.WriteLine($"  HnswIndex insert {VectorCount:N0} vectors: {swHnsw.ElapsedMilliseconds} ms");

Console.WriteLine();
Console.WriteLine($"Running {Queries} search queries (topK={TopK})...");

// ── Search FlatIndex ──
swFlat.Restart();
for (int i = 0; i < Queries; i++)
    flatIndex.Search(queryVecs[i], TopK);
swFlat.Stop();

// ── Search HnswIndex ──
swHnsw.Restart();
for (int i = 0; i < Queries; i++)
    hnswIndex.Search(queryVecs[i], TopK);
swHnsw.Stop();

double flatMs = swFlat.Elapsed.TotalMilliseconds;
double hnswMs = swHnsw.Elapsed.TotalMilliseconds;
double speedup = flatMs / hnswMs;

Console.WriteLine();
Console.WriteLine($"  {"Index",-14} {"Total (ms)",12}  {"Per query (ms)",16}");
Console.WriteLine($"  {"─────",-14} {"──────────",12}  {"──────────────",16}");
Console.WriteLine($"  {"FlatIndex",-14} {flatMs,12:F1}  {flatMs / Queries,16:F2}");
Console.WriteLine($"  {"HnswIndex",-14} {hnswMs,12:F1}  {hnswMs / Queries,16:F2}");
Console.WriteLine();
Console.WriteLine($"  HNSW is ~{speedup:F1}× faster than brute-force at {VectorCount:N0} vectors.");

// ── Recall@10 accuracy check ──
// Both indexes hold identical VectorEntry objects (same GUIDs), so we
// can compare result IDs directly to measure approximation quality.
Console.WriteLine();
Console.WriteLine($"Computing recall@{TopK} (fraction of HNSW results that match FlatIndex ground truth)...");

int totalHits = 0;
for (int i = 0; i < Queries; i++)
{
    var groundTruth = flatIndex.Search(queryVecs[i], TopK).Select(r => r.Entry.Id).ToHashSet();
    var hnswResult  = hnswIndex.Search(queryVecs[i], TopK).Select(r => r.Entry.Id);
    totalHits += hnswResult.Count(id => groundTruth.Contains(id));
}

double recall = (double)totalHits / (Queries * TopK);
Console.WriteLine($"  Recall@{TopK}: {recall:P1}  (target ≥ 90%)  {(recall >= 0.90 ? "✓ Pass" : "✗ Fail")}");

// ── Cleanup ──
Console.WriteLine();
Console.WriteLine(Separator);
Console.WriteLine("  Demo complete.");
Console.WriteLine(Separator);

if (File.Exists("demo_vectors.bin"))
    File.Delete("demo_vectors.bin");