using System.Buffers.Binary;
using System.IO;
using System.Text.Json;

namespace PcCompatLauncher.Services;

// Resolves active vicebox paths, sibling boxpcxs/boxpcxs-runner paths, and shader/PSO cache locations.
public sealed class WorkspacePaths
{
    // PCPL v5 binary contract shared with boxpcxs/d3d12_xs/translated/pipeline_cache_file.h.
    private const int PipelineCacheHeaderBytes = 64;
    private const uint PipelineCacheMagic = 0x4C504350u; // "PCPL"
    private const uint PipelineCacheVersion = 5u;

    // Vicebox repository root (contains runner-manifest.json, config/, cache/, title_hooks/).
    public string CompatRoot { get; }
    // Sibling generic boxpcxs compatibility runtime root (BOXPCXS_ROOT or ../boxpcxs).
    public string BoxPcXsRoot { get; }
    // Sibling generic boxpcxs-runner framework root (BOXPCXS_RUNNER_ROOT or ../boxpcxs-runner).
    public string BoxPcXsRunnerRoot { get; }
    public string IniPath { get; }
    public string RunnerManifestPath { get; }
    public string LaunchScriptPath { get; }
    public string PrecompileScriptPath { get; }
    public string PlaySessionsDir { get; }
    public string RunnerBuildDir { get; }
    public string BinDir { get; }
    public string DefaultPsoCacheDir { get; }
    private string DefaultShaderPack { get; }
    private string FallbackShaderPackName { get; }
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
        PrecompileScriptPath = Path.Combine(BoxPcXsRunnerRoot, "pipeline", "precompile_shaders", "Precompile-Shaders.ps1");
        RunnerBuildDir = ResolvePath(ManifestString(mapped, "report_dir", "build"));
        PlaySessionsDir = ResolvePath(ManifestString(mapped, "play_sessions_dir", "build/play_sessions"));
        DefaultPsoCacheDir = ResolvePath(ManifestString(mapped, "default_pso_cache_dir"));
        DefaultShaderPack = ResolvePath(ManifestString(mapped, "default_shader_pack"));
        FallbackShaderPackName = ManifestString(mapped, "fallback_shader_pack_name", Path.GetFileName(DefaultShaderPack));
        RequiredPlayableDlls = mapped.TryGetProperty("required_playable_dlls", out JsonElement required)
            ? required.EnumerateArray().Select(entry => entry.GetString() ?? throw new InvalidDataException("Empty required runtime DLL name.")).ToArray()
            : [];
    }

    private static string ManifestString(JsonElement element, string key, string fallback = "") =>
        element.TryGetProperty(key, out JsonElement value) ? value.GetString() ?? fallback : fallback;

    public string ResolvePath(string path) =>
        string.IsNullOrWhiteSpace(path) ? string.Empty : Path.GetFullPath(path.Trim(), CompatRoot);

    public string ResolvePsoCacheDir(string? setting) =>
        Environment.GetEnvironmentVariable("PC_COMPAT_D3D12_PSO_CACHE_DIR") is { Length: > 0 } envDir
            ? Path.GetFullPath(envDir) : string.IsNullOrWhiteSpace(setting) ? DefaultPsoCacheDir : ResolvePath(setting);

    public void CheckRuntimeBeforeLaunch(bool hostedTitle) =>
        CheckRequiredRuntimeFiles(hostedTitle ? RequiredPlayableDlls.Append("boxpcxs-host.exe") : RequiredPlayableDlls);

    // Prewarm always uses the deployed host, even when the game itself runs unhosted.
    public void CheckRuntimeBeforePrecompile() =>
        CheckRequiredRuntimeFiles(["boxpcxs-host.exe", "d3d12_xs.dll"]);

    private void CheckRequiredRuntimeFiles(IEnumerable<string> required)
    {
        string[] missing = required.Select(name => Path.Combine(BinDir, name)).Where(path => !File.Exists(path)).ToArray();
        if (missing.Length > 0)
            throw new FileNotFoundException($"Missing required runtime files:{Environment.NewLine}{string.Join(Environment.NewLine, missing)}");
    }

    // Returns true when at least one valid PCPL v5 compiled pipeline library exists in the target cache dir.
    public bool HasCompiledPsoLibrary(string? psoCacheDir)
    {
        string dir = ResolvePsoCacheDir(psoCacheDir);
        if (!Directory.Exists(dir))
        {
            return false;
        }

        try
        {
            return Directory.EnumerateFiles(dir, "pipeline_library_*.psolib", SearchOption.TopDirectoryOnly)
                .Any(IsValidPipelineLibraryV5);
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
    }

    // Rejects legacy v4 LUID-keyed or truncated .psolib blobs so prewarm is not skipped incorrectly.
    private static bool IsValidPipelineLibraryV5(string path)
    {
        try
        {
            using FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            if (stream.Length <= PipelineCacheHeaderBytes)
            {
                return false;
            }

            Span<byte> header = stackalloc byte[PipelineCacheHeaderBytes];
            int totalRead = 0;
            while (totalRead < header.Length)
            {
                int read = stream.Read(header[totalRead..]);
                if (read <= 0)
                {
                    return false;
                }

                totalRead += read;
            }

            uint magic = BinaryPrimitives.ReadUInt32LittleEndian(header[0..4]);
            uint version = BinaryPrimitives.ReadUInt32LittleEndian(header[4..8]);
            ulong payloadBytes = BinaryPrimitives.ReadUInt64LittleEndian(header[24..32]);
            if (magic != PipelineCacheMagic || version != PipelineCacheVersion || payloadBytes == 0)
            {
                return false;
            }

            return payloadBytes <= (ulong)(long.MaxValue - PipelineCacheHeaderBytes) &&
                   stream.Length == PipelineCacheHeaderBytes + (long)payloadBytes;
        }
        catch (IOException)
        {
            return false;
        }
        catch (UnauthorizedAccessException)
        {
            return false;
        }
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

    // Follow the mapped runner's candidate order for the standalone precompile action.
    public string ResolveShaderPack(string? setting = null)
    {
        string? envPack = Environment.GetEnvironmentVariable("PC_COMPAT_D3D12_TRANSLATED_SHADER_PACK");
        if (!string.IsNullOrWhiteSpace(envPack))
        {
            if (File.Exists(envPack)) return Path.GetFullPath(envPack);
            if (FallbackShaderPackName.Length > 0 && File.Exists(Path.Combine(envPack, FallbackShaderPackName)))
                return Path.GetFullPath(Path.Combine(envPack, FallbackShaderPackName));
        }
        else if (Environment.GetEnvironmentVariable("PC_COMPAT_D3D12_SHADER_CACHE_DIR") is { Length: > 0 } cacheDir &&
            FallbackShaderPackName.Length > 0 && File.Exists(Path.Combine(cacheDir, FallbackShaderPackName)))
        {
            return Path.GetFullPath(Path.Combine(cacheDir, FallbackShaderPackName));
        }
        string selected = ResolvePath(setting ?? string.Empty);
        if (File.Exists(selected)) return selected;
        if (File.Exists(DefaultShaderPack)) return DefaultShaderPack;
        string binFallbackPack = Path.Combine(BinDir, FallbackShaderPackName);
        return File.Exists(binFallbackPack) ? binFallbackPack : string.Empty;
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
