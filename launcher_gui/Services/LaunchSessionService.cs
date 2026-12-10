using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using PcCompatLauncher.Models;

namespace PcCompatLauncher.Services;

public enum SessionKind
{
    None,
    Launch,
    Precompile
}

// Manages child pwsh sessions for launching the mapped title and offline PSO precompilation.
public sealed class LaunchSessionService : IDisposable
{
    private readonly WorkspacePaths _paths;
    private readonly object _sync = new();
    private sealed class Session(Process process, SessionKind kind, EventWaitHandle? stop)
    {
        public Process Process { get; } = process;
        public SessionKind Kind { get; } = kind;
        public EventWaitHandle? Stop { get; } = stop;
        public bool StopRequested { get; set; }
        public Task Completion { get; set; } = Task.CompletedTask;
    }

    private Session? _active;
    private bool _disposed;

    public event Action<string>? OutputReceived;
    public event Action<SessionKind, int, bool>? SessionExited;

    public LaunchSessionService(WorkspacePaths paths)
    {
        _paths = paths;
    }

    public void Start()
    {
        if (!File.Exists(_paths.LaunchScriptPath))
        {
            throw new FileNotFoundException("BoxPCXS runner launch script not found.", _paths.LaunchScriptPath);
        }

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
        psi.ArgumentList.Add(_paths.RunnerManifestPath);
        psi.ArgumentList.Add("-Playable");
        psi.ArgumentList.Add("-StopEvent");
        psi.ArgumentList.Add(stopEventName);
        psi.Environment["PC_COMPAT_CONFIG_PATH"] = _paths.IniPath;

        // Runner owns stage cleanup and waits for diagnostics to reap the title.
        var stop = new EventWaitHandle(false, EventResetMode.ManualReset, stopEventName);
        StartProcessInternal(psi, SessionKind.Launch, stop);
    }

    public void StartPrecompile(LauncherSettings settings, int jobs = 0, bool forceRebuild = false)
    {
        if (!File.Exists(_paths.PrecompileScriptPath))
        {
            throw new FileNotFoundException("Precompile script not found.", _paths.PrecompileScriptPath);
        }
        string shaderPack = _paths.ResolveShaderPack(settings.TranslatedShaderPack);
        if (!forceRebuild)
        {
            if (shaderPack.Length == 0)
            {
                throw new FileNotFoundException("No translated shader pack is available for native prewarm.");
            }
            _paths.CheckRuntimeBeforePrecompile();
        }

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

        psi.ArgumentList.Add("-NoProfile");
        psi.ArgumentList.Add("-ExecutionPolicy");
        psi.ArgumentList.Add("Bypass");
        psi.ArgumentList.Add("-File");
        psi.ArgumentList.Add(_paths.PrecompileScriptPath);
        psi.ArgumentList.Add("-RuntimeBin");
        psi.ArgumentList.Add(_paths.BinDir);
        psi.Environment["BOXPCXS_ROOT"] = _paths.BoxPcXsRoot;
        // Omit -Jobs when jobs <= 0 so Precompile-Shaders.ps1 auto-scales worker count.
        if (jobs > 0)
        {
            int clampedJobs = Math.Clamp(jobs, 1, 8);
            psi.ArgumentList.Add("-Jobs");
            psi.ArgumentList.Add(clampedJobs.ToString(CultureInfo.InvariantCulture));
        }

        if (shaderPack.Length > 0)
        {
            psi.ArgumentList.Add("-PackPath");
            psi.ArgumentList.Add(shaderPack);
        }

        string psoCacheDir = _paths.ResolvePsoCacheDir(settings.PsoCacheDir);
        if (psoCacheDir.Length > 0)
        {
            psi.ArgumentList.Add("-OutDir");
            psi.ArgumentList.Add(psoCacheDir);
        }

        if (forceRebuild)
        {
            psi.ArgumentList.Add("-Force");
        }

        StartProcessInternal(psi, SessionKind.Precompile);
    }

    private void StartProcessInternal(ProcessStartInfo psi, SessionKind kind, EventWaitHandle? stop = null)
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
                var session = new Session(process, kind, stop);
                _active = session;
                session.Completion = ObserveSessionAsync(session);
            }
        }
        catch
        {
            process.Dispose();
            stop?.Dispose();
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
                session.Stop?.Dispose();
                session.Process.Dispose();
            }
        }
        SessionExited?.Invoke(session.Kind, exitCode, wasStopped);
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
                if (session.Stop is { } stop)
                {
                    stop.Set();
                }
                else
                {
                    try { session.Process.Kill(entireProcessTree: true); }
                    catch (InvalidOperationException) when (session.Process.HasExited) { }
                }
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
