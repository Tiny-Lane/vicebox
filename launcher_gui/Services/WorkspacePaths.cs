using System.Buffers.Binary;
using System.IO;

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
    public string ProjectRoot { get; }
    public string WorkspaceRoot { get; }
    public string IniPath { get; }
    public string RunnerManifestPath { get; }
    public string LaunchScriptPath { get; }
    public string PrecompileScriptPath { get; }
    public string PlaySessionsDir { get; }
    public string RunnerBuildDir { get; }
    public string BinDir { get; }
    public string DefaultPsoCacheDir { get; }

    private WorkspacePaths(string compatRoot)
    {
        CompatRoot = Path.GetFullPath(compatRoot);
        ProjectRoot = Directory.GetParent(CompatRoot)?.FullName ?? CompatRoot;
        WorkspaceRoot = Directory.GetParent(ProjectRoot)?.FullName ?? ProjectRoot;
        BoxPcXsRoot = ResolveBoxPcXsRoot(CompatRoot, ProjectRoot);
        BoxPcXsRunnerRoot = ResolveBoxPcXsRunnerRoot(CompatRoot, ProjectRoot);
        IniPath = Path.Combine(CompatRoot, "config", "pc_compat_settings.ini");
        RunnerManifestPath = Path.Combine(CompatRoot, "runner-manifest.json");
        LaunchScriptPath = Path.Combine(BoxPcXsRunnerRoot, "mapped", "launch_mapped.ps1");
        PrecompileScriptPath = Path.Combine(BoxPcXsRunnerRoot, "pipeline", "precompile_shaders", "Precompile-Shaders.ps1");
        RunnerBuildDir = Path.Combine(CompatRoot, "runner", "build");
        PlaySessionsDir = Path.Combine(RunnerBuildDir, "play_sessions");
        BinDir = Path.Combine(BoxPcXsRoot, "bin");
        DefaultPsoCacheDir = Path.Combine(CompatRoot, "cache", "translated_shaders_rtx4070");
    }

    // Returns true when at least one valid PCPL v5 compiled pipeline library exists in the target cache dir.
    public bool HasCompiledPsoLibrary(string? psoCacheDir)
    {
        string dir = string.IsNullOrWhiteSpace(psoCacheDir) ? DefaultPsoCacheDir : psoCacheDir.Trim();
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

        return new WorkspacePaths(AppContext.BaseDirectory);
    }

    // Matches boxpcxs ResolveDefaultPackPath() env overrides first, then vicebox cache/, then boxpcxs/bin.
    public string AutoDetectShaderPack()
    {
        string? envPack = Environment.GetEnvironmentVariable("PC_COMPAT_D3D12_TRANSLATED_SHADER_PACK");
        if (!string.IsNullOrWhiteSpace(envPack))
        {
            string trimmedPack = envPack.Trim();
            if (File.Exists(trimmedPack))
            {
                return Path.GetFullPath(trimmedPack);
            }
        }

        string? envCacheDir = Environment.GetEnvironmentVariable("PC_COMPAT_D3D12_SHADER_CACHE_DIR");
        if (!string.IsNullOrWhiteSpace(envCacheDir))
        {
            string envDirPack = Path.Combine(envCacheDir.Trim(), "shaders_rtx4070.pcshp");
            if (File.Exists(envDirPack))
            {
                return Path.GetFullPath(envDirPack);
            }
        }

        string cacheDir = Path.Combine(CompatRoot, "cache");
        string preferredCachePack = Path.Combine(DefaultPsoCacheDir, "shaders_rtx4070.pcshp");
        if (File.Exists(preferredCachePack))
        {
            return preferredCachePack;
        }

        if (Directory.Exists(cacheDir))
        {
            try
            {
                string? discoveredCachePack = Directory
                    .EnumerateFiles(cacheDir, "*.pcshp", SearchOption.AllDirectories)
                    .OrderBy(static path => path, StringComparer.OrdinalIgnoreCase)
                    .FirstOrDefault(File.Exists);
                if (!string.IsNullOrEmpty(discoveredCachePack))
                {
                    return discoveredCachePack;
                }
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }

        string binFallbackPack = Path.Combine(BinDir, "shaders_rtx4070.pcshp");
        if (File.Exists(binFallbackPack))
        {
            return binFallbackPack;
        }

        return string.Empty;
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

    private static string ResolveBoxPcXsRoot(string viceBoxRoot, string projectRoot)
    {
        string? envRoot = Environment.GetEnvironmentVariable("BOXPCXS_ROOT");
        if (!string.IsNullOrWhiteSpace(envRoot) && Directory.Exists(envRoot))
        {
            return Path.GetFullPath(envRoot);
        }

        string siblingBoxPcXs = Path.Combine(projectRoot, "boxpcxs");
        if (Directory.Exists(siblingBoxPcXs))
        {
            return siblingBoxPcXs;
        }

        return viceBoxRoot;
    }

    private static string ResolveBoxPcXsRunnerRoot(string viceBoxRoot, string projectRoot)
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

        return viceBoxRoot;
    }

    private static bool IsCompatRoot(string path)
    {
        return Directory.Exists(path)
               && File.Exists(Path.Combine(path, "runner-manifest.json"));
    }
}
