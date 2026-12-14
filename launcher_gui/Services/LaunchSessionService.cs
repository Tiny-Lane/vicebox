using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using PcCompatLauncher.Models;

namespace PcCompatLauncher.Services;

// The mapped runner owns title shutdown and staging cleanup.
public sealed class LaunchSessionService : IDisposable
{
    private readonly WorkspacePaths _paths;
    private readonly object _sync = new();
    private sealed class Session(Process process, EventWaitHandle stop)
    {
        public Process Process { get; } = process;
        public EventWaitHandle Stop { get; } = stop;
        public bool StopRequested { get; set; }
        public Task Completion { get; set; } = Task.CompletedTask;
    }

    private Session? _active;
    private bool _disposed;

    public event Action<string>? OutputReceived;
    public event Action<int, bool>? SessionExited;

    public LaunchSessionService(WorkspacePaths paths)
    {
        _paths = paths;
    }

    public void Start(GameLibraryEntry entry)
    {
        if (!File.Exists(_paths.LaunchScriptPath))
        {
            throw new FileNotFoundException("BoxPCXS runner launch script not found.", _paths.LaunchScriptPath);
        }

        string normalizedDirectory = GameLibraryStore.NormalizeDirectory(entry.Directory);
        if (!Directory.Exists(normalizedDirectory))
        {
            throw new DirectoryNotFoundException($"Game directory does not exist: {normalizedDirectory}");
        }

        string manifestPath = ResolveManifestPath(entry, normalizedDirectory);

        ProcessStartInfo psi = new()
        {
            FileName = ResolvePwshExecutable(),
            WorkingDirectory = _paths.CompatRoot,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8
        };

        string stopEventName = $@"Local\BoxPCXS.LaunchStop.{Guid.NewGuid():N}";
        psi.ArgumentList.Add("-NoProfile");
        psi.ArgumentList.Add("-ExecutionPolicy");
        psi.ArgumentList.Add("Bypass");
        psi.ArgumentList.Add("-File");
        psi.ArgumentList.Add(_paths.LaunchScriptPath);
        psi.ArgumentList.Add("-Manifest");
        psi.ArgumentList.Add(manifestPath);
        psi.ArgumentList.Add("-Playable");
        psi.ArgumentList.Add("-StopEvent");
        psi.ArgumentList.Add(stopEventName);
        psi.Environment["PC_COMPAT_CONFIG_PATH"] = _paths.IniPath;
        if (!string.IsNullOrWhiteSpace(entry.PackageId))
        {
            psi.Environment["PC_COMPAT_PACKAGE_ID"] = entry.PackageId.Trim();
        }
        else
        {
            // Let the manifest package_id default apply instead of an inherited value.
            psi.Environment.Remove("PC_COMPAT_PACKAGE_ID");
        }

        // Runner owns stage cleanup and waits for diagnostics to reap the title.
        var stop = new EventWaitHandle(false, EventResetMode.ManualReset, stopEventName);
        StartProcessInternal(psi, stop);
    }

    // The runner has no game-root/package parameter, so the selected entry is
    // written into a derived manifest and passed through the existing -Manifest argument.
    private string ResolveManifestPath(GameLibraryEntry entry, string normalizedDirectory)
    {
        string ownManifestPath = Path.Combine(normalizedDirectory, "runner-manifest.json");
        bool useOwnManifest = File.Exists(ownManifestPath);
        string templatePath = useOwnManifest ? ownManifestPath : _paths.RunnerManifestPath;
        string templateDir = Path.GetDirectoryName(Path.GetFullPath(templatePath)) ?? normalizedDirectory;

        JsonObject root = JsonNode.Parse(File.ReadAllText(templatePath)) as JsonObject
            ?? throw new InvalidDataException($"Runner manifest is not a JSON object: {templatePath}");
        JsonObject mapped = root["mapped"] as JsonObject
            ?? throw new InvalidDataException($"Runner manifest requires a 'mapped' object: {templatePath}");

        if (root["runtime"] is JsonObject runtime)
        {
            Absolutize(runtime, "default_runtime_bin", templateDir);
        }

        foreach (string key in new[]
        {
            "title_hooks_dll", "default_pso_cache_dir", "default_bcpack_cache_dir",
            "work_dir", "work_override_root", "report_dir", "play_sessions_dir"
        })
        {
            Absolutize(mapped, key, templateDir);
        }

        if (root["defaults"] is JsonObject defaults)
        {
            Absolutize(defaults, "out_root", templateDir);
        }

        if (root["passive"] is JsonObject passive)
        {
            Absolutize(passive, "scenario", templateDir);
        }

        mapped["game_root"] = normalizedDirectory;
        // Global settings apply to every game; the runner env var enforces the same ini.
        mapped["config_ini"] = _paths.IniPath;
        if (!string.IsNullOrWhiteSpace(entry.PackageId))
        {
            mapped["package_id"] = entry.PackageId.Trim();
        }

        if (!string.IsNullOrWhiteSpace(entry.DisplayName))
        {
            root["name"] = entry.DisplayName.Trim();
        }

        string hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(normalizedDirectory.ToLowerInvariant())));
        string outputDir = Path.Combine(_paths.RunnerBuildDir, "launcher_manifests");
        string outputPath = Path.Combine(outputDir, hash + ".json");
        string content = root.ToJsonString(new JsonSerializerOptions { WriteIndented = true });
        Directory.CreateDirectory(outputDir);
        string tmpPath = $"{outputPath}.tmp.{Environment.ProcessId}.{Environment.TickCount64}";
        try
        {
            File.WriteAllText(tmpPath, content, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
            File.Move(tmpPath, outputPath, overwrite: true);
        }
        finally
        {
            File.Delete(tmpPath);
        }

        return outputPath;
    }

    private static void Absolutize(JsonObject obj, string key, string templateDir)
    {
        if (obj[key] is JsonValue value && value.TryGetValue<string>(out string? path) &&
            !string.IsNullOrWhiteSpace(path) && !Path.IsPathRooted(path))
        {
            obj[key] = Path.GetFullPath(Path.Combine(templateDir, path));
        }
    }

    private void StartProcessInternal(ProcessStartInfo psi, EventWaitHandle stop)
    {
        Process process = new() { StartInfo = psi };
        process.OutputDataReceived += (_, e) =>
        {
            if (e.Data is not null) OutputReceived?.Invoke(e.Data);
        };
        process.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is not null) OutputReceived?.Invoke("[stderr] " + e.Data);
        };

        try
        {
            lock (_sync)
            {
                ObjectDisposedException.ThrowIf(_disposed, this);
                if (_active is not null)
                {
                    throw new InvalidOperationException("A launch session is already running.");
                }
                if (!process.Start())
                {
                    throw new InvalidOperationException("Failed to start PowerShell launch process.");
                }
                process.BeginOutputReadLine();
                process.BeginErrorReadLine();
                var session = new Session(process, stop);
                _active = session;
                session.Completion = ObserveSessionAsync(session);
            }
        }
        catch
        {
            process.Dispose();
            stop.Dispose();
            throw;
        }
    }

    private async Task ObserveSessionAsync(Session session)
    {
        int exitCode = -1;
        bool wasStopped;
        try
        {
            await session.Process.WaitForExitAsync().ConfigureAwait(false);
            exitCode = session.Process.ExitCode;
        }
        finally
        {
            lock (_sync)
            {
                wasStopped = session.StopRequested;
                _active = null;
                session.Stop.Dispose();
                session.Process.Dispose();
            }
        }
        SessionExited?.Invoke(exitCode, wasStopped);
    }

    public Task StopAsync()
    {
        lock (_sync)
        {
            if (_active is not { } session)
            {
                return Task.CompletedTask;
            }
            if (!session.StopRequested && !session.Process.HasExited)
            {
                session.Stop.Set();
                session.StopRequested = true;
            }
            return session.Completion;
        }
    }

    public void Dispose()
    {
        lock (_sync) { _disposed = true; }
        StopAsync().GetAwaiter().GetResult();
    }

    private static string ResolvePwshExecutable()
    {
        string? pathEnv = Environment.GetEnvironmentVariable("PATH");
        if (!string.IsNullOrEmpty(pathEnv))
        {
            foreach (string segment in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                string candidate = Path.Combine(segment.Trim(), "pwsh.exe");
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
        }

        string programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string defaultPwsh = Path.Combine(programFiles, "PowerShell", "7", "pwsh.exe");
        return File.Exists(defaultPwsh) ? defaultPwsh : "pwsh";
    }
}
