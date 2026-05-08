using System.Text;
using VectorDb.Models;

namespace VectorDb.Storage;

/// <summary>
/// Persists <see cref="VectorEntry"/> records to a custom binary file.
/// </summary>
/// <remarks>
/// <para>
/// The file layout is:
/// <code>
/// [int32]  record_count
/// foreach record:
///     [int32]   id_byte_length
///     [bytes]   id  (UTF-8 encoded Guid string)
///     [int32]   dimension
///     [float32] vector[0] .. vector[dimension-1]
///     [int32]   metadata_entry_count
///     foreach metadata entry:
///         [int32]  key_byte_length
///         [bytes]  key (UTF-8)
///         [int32]  value_byte_length
///         [bytes]  value (UTF-8)
/// </code>
/// </para>
/// <para>
/// <see cref="Upsert"/>, <see cref="Delete"/> mutate the in-memory collection only.
/// Call <see cref="Persist"/> explicitly to flush changes to disk.
/// </para>
/// </remarks>
public sealed class BinaryFileVectorStore : IVectorStore
{
    private readonly string _filePath;
    private readonly Dictionary<Guid, VectorEntry> _entries = new();

    /// <summary>
    /// Initialises a new store backed by the file at <paramref name="filePath"/>.
    /// The file need not exist yet; it will be created on the first <see cref="Persist"/> call.
    /// </summary>
    /// <param name="filePath">Absolute or relative path to the backing binary file.</param>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is null or whitespace.</exception>
    public BinaryFileVectorStore(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path must not be null or whitespace.", nameof(filePath));

        _filePath = filePath;
    }

    /// <inheritdoc/>
    public void Upsert(VectorEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        _entries[entry.Id] = entry;
    }

    /// <inheritdoc/>
    public VectorEntry? Get(Guid id) =>
        _entries.TryGetValue(id, out var entry) ? entry : null;

    /// <inheritdoc/>
    public void Delete(Guid id) => _entries.Remove(id);

    /// <inheritdoc/>
    public IEnumerable<VectorEntry> GetAll() => _entries.Values;

    /// <inheritdoc/>
    /// <remarks>
    /// Writes the entire in-memory collection to disk, overwriting any existing file.
    /// Uses a temp file + atomic rename to avoid partial writes corrupting the store.
    /// </remarks>
    public void Persist()
    {
        // Write to a sibling temp file first, then rename for atomicity.
        string tempPath = _filePath + ".tmp";

        using (var fs = new FileStream(tempPath, FileMode.Create, FileAccess.Write, FileShare.None))
        using (var writer = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: false))
        {
            writer.Write(_entries.Count);

            foreach (var entry in _entries.Values)
            {
                // Id
                byte[] idBytes = Encoding.UTF8.GetBytes(entry.Id.ToString());
                writer.Write(idBytes.Length);
                writer.Write(idBytes);

                // Vector
                writer.Write(entry.Vector.Length);
                foreach (float f in entry.Vector)
                    writer.Write(f);

                // Metadata
                writer.Write(entry.Metadata.Count);
                foreach (var kvp in entry.Metadata)
                {
                    byte[] keyBytes = Encoding.UTF8.GetBytes(kvp.Key);
                    writer.Write(keyBytes.Length);
                    writer.Write(keyBytes);

                    byte[] valBytes = Encoding.UTF8.GetBytes(kvp.Value);
                    writer.Write(valBytes.Length);
                    writer.Write(valBytes);
                }
            }
        }

        // Atomic rename (overwrites destination on both Windows and Linux).
        File.Move(tempPath, _filePath, overwrite: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Loads records from disk into the in-memory collection, replacing any existing state.
    /// If the file does not exist, the store is left empty — no exception is thrown.
    /// </remarks>
    public void Load()
    {
        _entries.Clear();

        if (!File.Exists(_filePath))
            return;

        using var fs = new FileStream(_filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        using var reader = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);

        int count = reader.ReadInt32();

        for (int i = 0; i < count; i++)
        {
            // Id
            int idLen = reader.ReadInt32();
            string idStr = Encoding.UTF8.GetString(reader.ReadBytes(idLen));
            var id = Guid.Parse(idStr);

            // Vector
            int dimension = reader.ReadInt32();
            var vector = new float[dimension];
            for (int d = 0; d < dimension; d++)
                vector[d] = reader.ReadSingle();

            // Metadata
            int metaCount = reader.ReadInt32();
            var metadata = new Dictionary<string, string>(metaCount);
            for (int m = 0; m < metaCount; m++)
            {
                int keyLen = reader.ReadInt32();
                string key = Encoding.UTF8.GetString(reader.ReadBytes(keyLen));

                int valLen = reader.ReadInt32();
                string val = Encoding.UTF8.GetString(reader.ReadBytes(valLen));

                metadata[key] = val;
            }

            _entries[id] = new VectorEntry(id, vector, metadata);
        }
    }
}
