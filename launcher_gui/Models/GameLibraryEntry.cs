using System.Text.Json.Serialization;

namespace PcCompatLauncher.Models;

// One game in the launcher library. Null PackageId/CoverPath means unset.
public sealed class GameLibraryEntry
{
    public string Directory { get; set; } = string.Empty;
    public string DisplayName { get; set; } = string.Empty;
    public string? PackageId { get; set; }
    public DateTimeOffset? LastPlayedAt { get; set; }
    public string? CoverPath { get; set; }

    // Reserved per-game settings override (JSON text). Null = use global LauncherSettings. No UI in v1.
    public string? OverrideSettingsJson { get; set; }

    [JsonIgnore]
    public string LastPlayedDisplay => LastPlayedAt?.ToLocalTime().ToString("yyyy-MM-dd HH:mm") ?? "Never";
}
