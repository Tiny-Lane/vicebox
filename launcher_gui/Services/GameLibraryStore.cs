using System.IO;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Xml.Linq;
using PcCompatLauncher.Models;

namespace PcCompatLauncher.Services;

// Loads, derives, deduplicates and atomically persists the game library JSON.
public sealed class GameLibraryStore
{
    private sealed class GameLibraryFile
    {
        public int SchemaVersion { get; set; } = 1;
        public List<GameLibraryEntry> Games { get; set; } = [];
    }

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
    };

    private readonly WorkspacePaths _paths;

    public GameLibraryStore(WorkspacePaths paths)
    {
        _paths = paths;
    }

    // First run (no library file) seeds the legacy entry; an existing file is loaded as-is.
    public List<GameLibraryEntry> LoadOrInitialize(GameLibraryEntry? legacyEntry = null)
    {
        if (!File.Exists(_paths.GameLibraryPath))
        {
            List<GameLibraryEntry> games = legacyEntry is null ? [] : [legacyEntry];
            Save(games);
            return games;
        }

        GameLibraryFile? file;
        try
        {
            file = JsonSerializer.Deserialize<GameLibraryFile>(File.ReadAllText(_paths.GameLibraryPath), JsonOptions);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Game library file is invalid JSON: {_paths.GameLibraryPath}. {ex.Message}", ex);
        }

        if (file is null || file.SchemaVersion != 1)
        {
            throw new InvalidDataException($"Unsupported game library file: {_paths.GameLibraryPath}.");
        }

        List<GameLibraryEntry> loaded = [];
        foreach (GameLibraryEntry entry in file.Games)
        {
            if (string.IsNullOrWhiteSpace(entry.Directory))
            {
                throw new InvalidDataException($"Game library entry without a directory in {_paths.GameLibraryPath}.");
            }

            entry.Directory = NormalizeDirectory(entry.Directory);
            if (FindByDirectory(loaded, entry.Directory) is null)
            {
                loaded.Add(entry);
            }
        }

        return loaded;
    }

    public void Save(IEnumerable<GameLibraryEntry> games)
    {
        foreach (GameLibraryEntry entry in games)
        {
            entry.Directory = NormalizeDirectory(entry.Directory);
        }

        GameLibraryFile file = new() { Games = [.. games] };
        string content = JsonSerializer.Serialize(file, JsonOptions);
        WriteAtomically(_paths.GameLibraryPath, content);
    }

    public GameLibraryEntry Add(IList<GameLibraryEntry> games, string directory)
    {
        string normalized = NormalizeDirectory(directory);
        if (!Directory.Exists(normalized))
        {
            throw new DirectoryNotFoundException($"Game directory does not exist: {normalized}");
        }

        // Surface an unreadable directory now instead of failing later at launch.
        _ = Directory.EnumerateFileSystemEntries(normalized).Any();

        if (FindByDirectory(games, normalized) is not null)
        {
            throw new InvalidOperationException($"Game directory is already in the library: {normalized}");
        }

        GameLibraryEntry entry = CreateEntry(normalized);
        games.Add(entry);
        try
        {
            Save(games);
        }
        catch
        {
            games.Remove(entry);
            throw;
        }

        return entry;
    }

    public static GameLibraryEntry? FindByDirectory(IEnumerable<GameLibraryEntry> games, string directory)
    {
        string normalized = NormalizeDirectory(directory);
        return games.FirstOrDefault(entry =>
            string.Equals(NormalizeDirectory(entry.Directory), normalized, StringComparison.OrdinalIgnoreCase));
    }

    public static string NormalizeDirectory(string directory)
    {
        string full = Path.GetFullPath(directory.Trim());
        string trimmed = full.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        return trimmed.Length == 0 ? full : trimmed;
    }

    // Display name and package id: runner-manifest.json, then appxmanifest.xml, then the folder name.
    public static GameLibraryEntry CreateEntry(string directory)
    {
        string normalized = NormalizeDirectory(directory);
        string? displayName = null;
        string? packageId = null;
        string? coverPath = null;

        string manifestPath = Path.Combine(normalized, "runner-manifest.json");
        if (File.Exists(manifestPath))
        {
            ReadManifestMetadata(manifestPath, ref displayName, ref packageId);
        }

        string appxPath = Path.Combine(normalized, "appxmanifest.xml");
        if (File.Exists(appxPath))
        {
            ReadAppxMetadata(appxPath, normalized, ref displayName, ref packageId, ref coverPath);
        }

        displayName ??= Path.GetFileName(normalized);
        if (string.IsNullOrWhiteSpace(displayName))
        {
            displayName = normalized;
        }

        return new GameLibraryEntry
        {
            Directory = normalized,
            DisplayName = displayName.Trim(),
            PackageId = string.IsNullOrWhiteSpace(packageId) ? null : packageId.Trim(),
            CoverPath = coverPath
        };
    }

    private static void ReadManifestMetadata(string manifestPath, ref string? displayName, ref string? packageId)
    {
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Invalid runner manifest '{manifestPath}': {ex.Message}", ex);
        }

        using (doc)
        {
            JsonElement root = doc.RootElement;
            displayName ??= GetString(root, "name");
            if (root.TryGetProperty("mapped", out JsonElement mapped))
            {
                packageId ??= GetString(mapped, "package_id");
            }
        }
    }

    private static void ReadAppxMetadata(string appxPath, string directory, ref string? displayName, ref string? packageId, ref string? coverPath)
    {
        XDocument doc = XDocument.Load(appxPath);
        XElement? identity = doc.Descendants().FirstOrDefault(e => e.Name.LocalName == "Identity");
        packageId ??= identity?.Attribute("Name")?.Value;

        XElement? properties = doc.Descendants().FirstOrDefault(e => e.Name.LocalName == "Properties");
        displayName ??= properties?.Elements().FirstOrDefault(e => e.Name.LocalName == "DisplayName")?.Value?.Trim();
        string? logo = properties?.Elements().FirstOrDefault(e => e.Name.LocalName == "Logo")?.Value?.Trim();

        XElement? visual = doc.Descendants().FirstOrDefault(e => e.Name.LocalName == "VisualElements");
        displayName ??= visual?.Attribute("DisplayName")?.Value?.Trim();
        logo ??= visual?.Attribute("Square150x150Logo")?.Value?.Trim();

        if (!string.IsNullOrWhiteSpace(logo))
        {
            string candidate = Path.GetFullPath(logo, directory);
            coverPath ??= File.Exists(candidate) ? candidate : null;
        }
    }

    private static string? GetString(JsonElement element, string property) =>
        element.TryGetProperty(property, out JsonElement value) && value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : null;

    // Same temp-file-then-replace pattern as IniDocument.Save.
    private static void WriteAtomically(string path, string content)
    {
        string? parentDir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(parentDir))
        {
            Directory.CreateDirectory(parentDir);
        }

        string tmpPath = $"{path}.tmp.{Environment.ProcessId}.{Environment.TickCount64}";
        try
        {
            File.WriteAllText(tmpPath, content, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            File.Move(tmpPath, path, overwrite: true);
        }
        finally
        {
            File.Delete(tmpPath);
        }
    }
}
