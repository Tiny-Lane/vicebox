using System.IO;
using System.Text.Json;

namespace PcCompatLauncher.Services;

// Resolves the title workspace, companion repositories and native cache.
public sealed class WorkspacePaths
{
    // Vicebox repository root (contains runner-manifest.json, config/, cache/, title_hooks/).
    public string CompatRoot { get; }
    // Sibling generic boxpcxs compatibility runtime root (BOXPCXS_ROOT or ../boxpcxs).
    public string BoxPcXsRoot { get; }
    // Sibling generic boxpcxs-runner framework root (BOXPCXS_RUNNER_ROOT or ../boxpcxs-runner).
    public string BoxPcXsRunnerRoot { get; }
    public string IniPath { get; }
    // Game library JSON, stored beside IniPath under the existing config convention.
    public string GameLibraryPath { get; }
    // Base manifest identity used to seed the library on first run (legacy single-game config).
    public string ManifestDisplayName { get; }
    public string ManifestGameRoot { get; }
    public string? ManifestPackageId { get; }
    public string RunnerManifestPath { get; }
    public string LaunchScriptPath { get; }
    public string PlaySessionsDir { get; }
    public string RunnerBuildDir { get; }
    public string BinDir { get; }
    public string DefaultPsoCacheDir { get; }
    private string[] RequiredPlayableDlls { get; }

    private WorkspacePaths(string compatRoot)
    {
        CompatRoot = Path.GetFullPath(compatRoot);
        string projectRoot = Directory.GetParent(CompatRoot)?.FullName ?? CompatRoot;
        RunnerManifestPath = Path.Combine(CompatRoot, "runner-manifest.json");
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(RunnerManifestPath));
        JsonElement root = manifest.RootElement;
        if (root.GetProperty("schema_version").GetInt32() != 1)
        {
            throw new InvalidDataException($"Unsupported runner manifest schema in {RunnerManifestPath}.");
        }
        JsonElement mapped = root.GetProperty("mapped");
        string? envConfig = Environment.GetEnvironmentVariable("PC_COMPAT_CONFIG_PATH");
        string? envRuntimeRoot = Environment.GetEnvironmentVariable("PC_COMPAT_ROOT");
        IniPath = !string.IsNullOrWhiteSpace(envConfig) ? Path.GetFullPath(envConfig)
            : !string.IsNullOrWhiteSpace(envRuntimeRoot) ? Path.GetFullPath(Path.Combine(envRuntimeRoot, "config", "pc_compat_settings.ini"))
            : ResolvePath(ManifestString(mapped, "config_ini", "config/pc_compat_settings.ini"));
        string configDir = Path.GetDirectoryName(IniPath) ?? Path.Combine(CompatRoot, "config");
        GameLibraryPath = Path.Combine(configDir, "game_library.json");
        ManifestDisplayName = ManifestString(root, "name");
        string manifestGameRoot = ManifestString(mapped, "game_root");
        ManifestGameRoot = string.IsNullOrWhiteSpace(manifestGameRoot) ? string.Empty : ResolvePath(manifestGameRoot);
        string manifestPackageId = ManifestString(mapped, "package_id");
        ManifestPackageId = string.IsNullOrWhiteSpace(manifestPackageId) ? null : manifestPackageId.Trim();

        string? envBoxRoot = Environment.GetEnvironmentVariable("BOXPCXS_ROOT");
        string siblingRoot = Path.Combine(projectRoot, "boxpcxs");
        BoxPcXsRoot = !string.IsNullOrWhiteSpace(envBoxRoot) && Directory.Exists(envBoxRoot)
            ? Path.GetFullPath(envBoxRoot) : siblingRoot;
        string manifestBin = root.TryGetProperty("runtime", out JsonElement runtime)
            ? ResolvePath(ManifestString(runtime, "default_runtime_bin")) : string.Empty;
        BinDir = Directory.Exists(manifestBin) ? manifestBin : Path.Combine(BoxPcXsRoot, "bin");
        if (!Directory.Exists(BinDir)) BinDir = Path.Combine(siblingRoot, "bin");

        BoxPcXsRunnerRoot = ResolveBoxPcXsRunnerRoot(projectRoot);
        LaunchScriptPath = Path.Combine(BoxPcXsRunnerRoot, "mapped", "launch_mapped.ps1");
        RunnerBuildDir = ResolvePath(ManifestString(mapped, "report_dir", "build"));
        PlaySessionsDir = ResolvePath(ManifestString(mapped, "play_sessions_dir", "build/play_sessions"));
        DefaultPsoCacheDir = ResolvePath(ManifestString(mapped, "default_pso_cache_dir"));
        RequiredPlayableDlls = mapped.TryGetProperty("required_playable_dlls", out JsonElement required)
            ? required.EnumerateArray().Select(entry => entry.GetString() ?? throw new InvalidDataException("Empty required runtime DLL name.")).ToArray()
            : [];
    }

    private static string ManifestString(JsonElement element, string key, string fallback = "") =>
        element.TryGetProperty(key, out JsonElement value) ? value.GetString() ?? fallback : fallback;

    public string ResolvePath(string path) =>
        string.IsNullOrWhiteSpace(path) ? string.Empty : Path.GetFullPath(path.Trim(), CompatRoot);

    public void CheckRuntimeBeforeLaunch(bool hostedTitle) =>
        CheckRequiredRuntimeFiles(hostedTitle ? RequiredPlayableDlls.Append("boxpcxs-host.exe") : RequiredPlayableDlls);

    private void CheckRequiredRuntimeFiles(IEnumerable<string> required)
    {
        string[] missing = required.Select(name => Path.Combine(BinDir, name)).Where(path => !File.Exists(path)).ToArray();
        if (missing.Length > 0)
            throw new FileNotFoundException($"Missing required runtime files:{Environment.NewLine}{string.Join(Environment.NewLine, missing)}");
    }

    public static WorkspacePaths Discover()
    {
        string? found = SearchUpwards(AppContext.BaseDirectory)
                        ?? SearchUpwards(Environment.CurrentDirectory);

        if (found is not null)
        {
            return new WorkspacePaths(found);
        }

        throw new FileNotFoundException("Unable to locate the ViceBox runner-manifest.json from the launcher or working directory.");
    }

    public string GetLogsFolderToOpen()
    {
        if (Directory.Exists(PlaySessionsDir))
        {
            return PlaySessionsDir;
        }

        if (Directory.Exists(RunnerBuildDir))
        {
            return RunnerBuildDir;
        }

        Directory.CreateDirectory(PlaySessionsDir);
        return PlaySessionsDir;
    }

    private static string? SearchUpwards(string startDir)
    {
        if (string.IsNullOrWhiteSpace(startDir))
        {
            return null;
        }

        DirectoryInfo? dir = new(Path.GetFullPath(startDir));
        for (int depth = 0; depth < 12 && dir is not null; depth++)
        {
            if (IsCompatRoot(dir.FullName))
            {
                return dir.FullName;
            }

            string[] childCandidates =
            [
                Path.Combine(dir.FullName, "project", "vicebox"),
                Path.Combine(dir.FullName, "vicebox"),
            ];
            foreach (string cand in childCandidates)
            {
                if (IsCompatRoot(cand))
                {
                    return cand;
                }
            }

            dir = dir.Parent;
        }

        return null;
    }

    private static string ResolveBoxPcXsRunnerRoot(string projectRoot)
    {
        string? envRoot = Environment.GetEnvironmentVariable("BOXPCXS_RUNNER_ROOT");
        if (!string.IsNullOrWhiteSpace(envRoot) && Directory.Exists(envRoot))
        {
            return Path.GetFullPath(envRoot);
        }

        string siblingRunner = Path.Combine(projectRoot, "boxpcxs-runner");
        if (Directory.Exists(siblingRunner))
        {
            return siblingRunner;
        }

        throw new DirectoryNotFoundException("BoxPCXS Runner not found. Set BOXPCXS_RUNNER_ROOT or place boxpcxs-runner beside ViceBox.");
    }

    private static bool IsCompatRoot(string path)
    {
        return Directory.Exists(path)
               && File.Exists(Path.Combine(path, "runner-manifest.json"));
    }
}
