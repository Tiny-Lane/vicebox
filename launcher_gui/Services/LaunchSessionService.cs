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
    private Process? _activeProcess;
    private SessionKind _activeKind = SessionKind.None;
    private bool _stopRequested;

    public event Action<string>? OutputReceived;
    public event Action<SessionKind, int, bool>? SessionExited;

    public LaunchSessionService(WorkspacePaths paths)
    {
        _paths = paths;
    }

    public bool IsRunning
    {
        get
        {
            lock (_sync)
            {
                return _activeProcess is not null && !_activeProcess.HasExited;
            }
        }
    }

    public void Start(LauncherSettings settings)
    {
        if (!File.Exists(_paths.LaunchScriptPath))
        {
            throw new FileNotFoundException("BoxPCXS runner launch script not found.", _paths.LaunchScriptPath);
        }
        if (!File.Exists(_paths.RunnerManifestPath))
        {
            throw new FileNotFoundException("Title runner-manifest.json not found.", _paths.RunnerManifestPath);
        }

        Directory.CreateDirectory(_paths.PlaySessionsDir);
        string stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        string reportPath = Path.Combine(_paths.PlaySessionsDir, $"launcher_{stamp}.txt");
        string telemetryPath = Path.Combine(_paths.PlaySessionsDir, $"launcher_{stamp}_telemetry.txt");

        // boxpcxs-runner/mapped/launch_mapped.ps1 accepts -TimeoutMs in [1, 600000].
        int timeoutMs = SettingsStore.NormalizeRunTimeout(settings.RunTimeout) switch
        {
            "120s" => 120_000,
            "180s" => 180_000,
            "300s" => 300_000,
            _ => 600_000
        };

        string consoleProfile = SettingsStore.NormalizeConsoleProfile(settings.ConsoleProfile);
        string upscalerMode = SettingsStore.NormalizeUpscalerMode(settings.UpscalerMode);
        string upscalerQuality = SettingsStore.NormalizeUpscalerQuality(settings.UpscalerQuality);
        string inPlaceHeap = SettingsStore.NormalizeInPlaceHeap(settings.InPlaceHeap);
        string fsrSharpness = Math.Clamp(settings.FsrSharpness, 0.0, 1.0).ToString("0.00", CultureInfo.InvariantCulture);

        ProcessStartInfo psi = new()
        {
            FileName = ResolvePwshExecutable(),
            WorkingDirectory = _paths.WorkspaceRoot,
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
        psi.ArgumentList.Add(_paths.LaunchScriptPath);
        psi.ArgumentList.Add("-Manifest");
        psi.ArgumentList.Add(_paths.RunnerManifestPath);
        psi.ArgumentList.Add("-TimeoutMs");
        psi.ArgumentList.Add(timeoutMs.ToString(CultureInfo.InvariantCulture));
        psi.ArgumentList.Add("-ReportPath");
        psi.ArgumentList.Add(reportPath);
        psi.ArgumentList.Add("-ConsoleProfile");
        psi.ArgumentList.Add(consoleProfile);
        psi.ArgumentList.Add("-UpscalerMode");
        psi.ArgumentList.Add(upscalerMode);
        psi.ArgumentList.Add("-UpscalerQuality");
        psi.ArgumentList.Add(upscalerQuality);
        psi.ArgumentList.Add("-FsrSharpness");
        psi.ArgumentList.Add(fsrSharpness);

        if (!settings.VSyncEnabled)
        {
            psi.ArgumentList.Add("-DisableVSync");
        }

        if (settings.NoDebugger)
        {
            psi.ArgumentList.Add("-NoDebugger");
        }

        if (!settings.DebugLayer)
        {
            psi.ArgumentList.Add("-NoDebugLayer");
        }

        if (!settings.TraceLog)
        {
            psi.ArgumentList.Add("-NoTrace");
        }

        if (settings.NoDebugger || !settings.TraceLog)
        {
            psi.ArgumentList.Add("-TelemetryPath");
            psi.ArgumentList.Add(telemetryPath);
        }

        if (!string.IsNullOrWhiteSpace(settings.GameInputScript))
        {
            psi.ArgumentList.Add("-GameInputScript");
            psi.ArgumentList.Add(settings.GameInputScript.Trim());
        }

        // Align runtime env vars with boxpcxs/common/pc_compat_config.h and boxpcxs-runner/mapped/launch_mapped.ps1.
        psi.Environment["BOXPCXS_ROOT"] = _paths.BoxPcXsRoot;
        psi.Environment["PC_COMPAT_CONFIG_PATH"] = _paths.IniPath;
        psi.Environment["PC_COMPAT_UPSCALER_MODE"] = upscalerMode;
        psi.Environment["PC_COMPAT_UPSCALER_QUALITY"] = upscalerQuality;

        psi.Environment["PC_COMPAT_GAMEINPUT_KB"] = "1";
        psi.Environment["PC_COMPAT_TRACE"] = settings.TraceLog ? "1" : "0";
        psi.Environment["PC_COMPAT_OVERLAY_ENABLED"] = settings.OverlayEnabled ? "1" : "0";
        psi.Environment["PC_COMPAT_GPU_UPLOAD_HEAP"] = settings.GpuUploadHeap ? "1" : "0";
        psi.Environment["PC_COMPAT_INPLACE_HEAP"] = inPlaceHeap;

        // Lazy translated PSO materialization is unconditional in boxpcxs;
        // unchecking LazyTranslatedPso switches cold misses to synchronous compile on first bind.
        psi.Environment["PC_COMPAT_D3D12_LAZY_PSO_SYNC_ON_BIND"] = settings.LazyTranslatedPso ? "0" : "1";

        // boxpcxs defaults VSync OFF (tearing enabled) unless PC_COMPAT_D3D12_VSYNC=1.
        psi.Environment["PC_COMPAT_D3D12_VSYNC"] = settings.VSyncEnabled ? "1" : "0";

        string shaderPack = settings.TranslatedShaderPack.Trim();
        if (shaderPack.Length > 0)
        {
            psi.Environment["PC_COMPAT_D3D12_TRANSLATED_SHADER_PACK"] = shaderPack;
        }
        else
        {
            psi.Environment.Remove("PC_COMPAT_D3D12_TRANSLATED_SHADER_PACK");
        }

        string psoCacheDir = settings.PsoCacheDir.Trim();
        if (psoCacheDir.Length > 0)
        {
            psi.Environment["PC_COMPAT_D3D12_PSO_CACHE_DIR"] = psoCacheDir;
        }
        else
        {
            psi.Environment.Remove("PC_COMPAT_D3D12_PSO_CACHE_DIR");
        }

        StartProcessInternal(psi, SessionKind.Launch, cleanupSubstOnStop: true);
    }

    public void StartPrecompile(LauncherSettings settings, int jobs = 0, bool forceRebuild = false)
    {
        if (!File.Exists(_paths.PrecompileScriptPath))
        {
            throw new FileNotFoundException("Precompile script not found.", _paths.PrecompileScriptPath);
        }

        ProcessStartInfo psi = new()
        {
            FileName = ResolvePwshExecutable(),
            WorkingDirectory = _paths.WorkspaceRoot,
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
        psi.Environment["BOXPCXS_ROOT"] = _paths.BoxPcXsRoot;
        // Omit -Jobs when jobs <= 0 so Precompile-Shaders.ps1 auto-scales worker count.
        if (jobs > 0)
        {
            int clampedJobs = Math.Clamp(jobs, 1, 64);
            psi.ArgumentList.Add("-Jobs");
            psi.ArgumentList.Add(clampedJobs.ToString(CultureInfo.InvariantCulture));
        }

        string shaderPack = settings.TranslatedShaderPack.Trim();
        if (shaderPack.Length > 0)
        {
            psi.ArgumentList.Add("-PackPath");
            psi.ArgumentList.Add(shaderPack);
        }

        string psoCacheDir = settings.PsoCacheDir.Trim();
        if (psoCacheDir.Length > 0)
        {
            psi.ArgumentList.Add("-OutDir");
            psi.ArgumentList.Add(psoCacheDir);
        }

        if (forceRebuild)
        {
            psi.ArgumentList.Add("-Force");
        }

        StartProcessInternal(psi, SessionKind.Precompile, cleanupSubstOnStop: false);
    }

    private void StartProcessInternal(ProcessStartInfo psi, SessionKind kind, bool cleanupSubstOnStop)
    {
        Process process = new()
        {
            StartInfo = psi,
            EnableRaisingEvents = true
        };

        process.OutputDataReceived += (_, e) =>
        {
            if (e.Data is not null)
            {
                OutputReceived?.Invoke(e.Data);
            }
        };

        process.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is not null)
            {
                OutputReceived?.Invoke("[stderr] " + e.Data);
            }
        };

        process.Exited += (_, _) =>
        {
            int exitCode = -1;
            bool wasStopped;
            SessionKind finishedKind = kind;
            lock (_sync)
            {
                wasStopped = _stopRequested;
                try
                {
                    exitCode = process.ExitCode;
                }
                catch
                {
                    exitCode = -1;
                }

                if (ReferenceEquals(_activeProcess, process))
                {
                    _activeProcess = null;
                    _activeKind = SessionKind.None;
                }

                _stopRequested = false;
            }

            process.Dispose();
            if (wasStopped && cleanupSubstOnStop)
            {
                CleanupStaleSubstDriveG();
            }

            SessionExited?.Invoke(finishedKind, exitCode, wasStopped);
        };

        lock (_sync)
        {
            if (_activeProcess is not null && !_activeProcess.HasExited)
            {
                process.Dispose();
                throw new InvalidOperationException("A launch session is already running.");
            }

            _stopRequested = false;
            if (!process.Start())
            {
                process.Dispose();
                throw new InvalidOperationException("Failed to start PowerShell launch process.");
            }

            _activeProcess = process;
            _activeKind = kind;
        }

        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
    }

    public async Task StopAsync()
    {
        Process? proc;
        bool cleanupSubst;
        lock (_sync)
        {
            proc = _activeProcess;
            if (proc is null)
            {
                return;
            }

            cleanupSubst = _activeKind == SessionKind.Launch;
            _stopRequested = true;
        }

        await Task.Run(() =>
        {
            try
            {
                if (!proc.HasExited)
                {
                    proc.Kill(entireProcessTree: true);
                    proc.WaitForExit(3000);
                }
            }
            catch
            {
                // Process may have already exited.
            }

            if (cleanupSubst)
            {
                CleanupStaleSubstDriveG();
            }
        });
    }

    public void Dispose()
    {
        Process? proc;
        bool cleanupSubst;
        lock (_sync)
        {
            proc = _activeProcess;
            cleanupSubst = _activeKind == SessionKind.Launch;
            _activeProcess = null;
            _activeKind = SessionKind.None;
            _stopRequested = true;
        }

        if (proc is not null)
        {
            try
            {
                if (!proc.HasExited)
                {
                    proc.Kill(entireProcessTree: true);
                }
            }
            catch
            {
                // Ignore shutdown race.
            }

            proc.Dispose();
            if (cleanupSubst)
            {
                CleanupStaleSubstDriveG();
            }
        }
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

    private static void CleanupStaleSubstDriveG()
    {
        try
        {
            ProcessStartInfo queryPsi = new()
            {
                FileName = "subst.exe",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true
            };

            using Process? query = Process.Start(queryPsi);
            if (query is null)
            {
                return;
            }

            string output = query.StandardOutput.ReadToEnd();
            query.WaitForExit(2000);
            if (!output.Contains("G:\\:", StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            ProcessStartInfo delPsi = new()
            {
                FileName = "subst.exe",
                UseShellExecute = false,
                CreateNoWindow = true
            };
            delPsi.ArgumentList.Add("G:");
            delPsi.ArgumentList.Add("/D");
            using Process? del = Process.Start(delPsi);
            del?.WaitForExit(2000);
        }
        catch
        {
            // Best-effort cleanup only.
        }
    }
}
