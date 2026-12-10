using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Threading;
using Microsoft.Win32;
using PcCompatLauncher.Models;
using PcCompatLauncher.Services;

namespace PcCompatLauncher.ViewModels;

// ViewModel coordinating launcher settings, INI persistence, shader precompilation, and game sessions.
public sealed class MainViewModel : INotifyPropertyChanged, IDisposable
{
    private const int MaxLogLines = 2000;
    // The native worker controller and standalone diagnostics share this stdout contract.
    private static readonly Regex ProgressRegex = new(
        @"^\[(?<done>\d+)/(?<total>\d+)\]\s+compiled=(?<compiled>\d+)\s+driver_warmed=(?<warmed>\d+)\s+cached=(?<cached>\d+)\s+failed=(?<failed>\d+)\s+elapsed=(?<elapsed>[0-9.]+)s",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);
    private static readonly Regex SummaryRegex = new(
        @"^Summary:\s+total=(?<total>\d+)\s+compiled=(?<compiled>\d+)\s+driver_warmed=(?<warmed>\d+)\s+cached=(?<cached>\d+)\s+failed=(?<failed>\d+)\s+skipped=(?<skipped>\d+)\s+elapsed=(?<elapsed>[0-9.]+)s",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);

    private readonly WorkspacePaths _paths;
    private readonly SettingsStore _settingsStore;
    private readonly LaunchSessionService _launchService;
    private readonly Dispatcher _dispatcher;
    private readonly Queue<string> _logLines = new();

    private LauncherSettings _settings;
    private bool _isRunning;
    private bool _isPrecompiling;
    private string _precompileStage = "Compute";
    private bool _launchAfterPrecompile;
    private bool _hasPrecompileStatus;
    private bool _isPrecompileIndeterminate;
    private double _precompileProgressPercent;
    private string _precompileStatusText = string.Empty;
    private bool _isConsoleExpanded;
    private string _statusText = "Ready";
    private string _consoleOutput = string.Empty;

    public event PropertyChangedEventHandler? PropertyChanged;

    public IReadOnlyList<OptionItem> ConsoleProfileOptions { get; } =
    [
        new("Auto", "Auto"),
        new("XSX", "XSX (16 GiB)"),
        new("XSS", "XSS (10 GiB)")
    ];

    public IReadOnlyList<OptionItem> UpscalerModeOptions { get; } =
    [
        new("Auto", "Auto"),
        new("Off", "Off"),
        new("FSR", "FSR 3.1")
    ];

    public IReadOnlyList<OptionItem> UpscalerQualityOptions { get; } =
    [
        new("Native", "Native"),
        new("Quality", "Quality"),
        new("Balanced", "Balanced"),
        new("Performance", "Performance"),
        new("UltraPerformance", "Ultra Performance")
    ];

    public IReadOnlyList<OptionItem> InPlaceHeapOptions { get; } =
    [
        new("auto", "Auto"),
        new("1", "Enabled"),
        new("0", "Disabled")
    ];

    public IReadOnlyList<OptionItem> RunTimeoutOptions { get; } =
    [
        new("600s", "600s (Max)"),
        new("120s", "120s"),
        new("180s", "180s"),
        new("300s", "300s")
    ];

    public RelayCommand LaunchCommand { get; }
    public RelayCommand PrecompileCommand { get; }
    public RelayCommand StopCommand { get; }
    public RelayCommand SaveSettingsCommand { get; }
    public RelayCommand OpenLogsFolderCommand { get; }
    public RelayCommand OpenIniCommand { get; }
    public RelayCommand BrowseShaderPackCommand { get; }
    public RelayCommand BrowsePsoCacheCommand { get; }
    public RelayCommand ClearConsoleCommand { get; }

    public MainViewModel(Dispatcher dispatcher)
    {
        _dispatcher = dispatcher;
        _paths = WorkspacePaths.Discover();
        _settingsStore = new SettingsStore(_paths);
        _launchService = new LaunchSessionService(_paths);
        _settings = _settingsStore.LoadOrInitialize();

        _launchService.OutputReceived += OnProcessOutputReceived;
        _launchService.SessionExited += OnSessionExited;

        LaunchCommand = new RelayCommand(Launch, () => !IsRunning);
        PrecompileCommand = new RelayCommand(PrecompileShaders, () => !IsRunning);
        StopCommand = new RelayCommand(Stop, () => IsRunning);
        SaveSettingsCommand = new RelayCommand(SaveSettings, () => !IsRunning);
        OpenLogsFolderCommand = new RelayCommand(OpenLogsFolder);
        OpenIniCommand = new RelayCommand(OpenIni);
        BrowseShaderPackCommand = new RelayCommand(BrowseShaderPack, () => !IsRunning);
        BrowsePsoCacheCommand = new RelayCommand(BrowsePsoCache, () => !IsRunning);
        ClearConsoleCommand = new RelayCommand(ClearConsole);
    }

    public string ConsoleProfile
    {
        get => _settings.ConsoleProfile;
        set
        {
            if (_settings.ConsoleProfile != value)
            {
                _settings.ConsoleProfile = value;
                OnPropertyChanged();
            }
        }
    }

    public string UpscalerMode
    {
        get => _settings.UpscalerMode;
        set
        {
            if (_settings.UpscalerMode != value)
            {
                _settings.UpscalerMode = value;
                OnPropertyChanged();
            }
        }
    }

    public string UpscalerQuality
    {
        get => _settings.UpscalerQuality;
        set
        {
            if (_settings.UpscalerQuality != value)
            {
                _settings.UpscalerQuality = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(ResolutionScaleDisplay));
            }
        }
    }

    public string ResolutionScaleDisplay
    {
        get
        {
            double scale = SettingsStore.ScaleForQualityPreset(_settings.UpscalerQuality);
            return scale.ToString("0%", CultureInfo.CurrentCulture);
        }
    }

    public bool OverrideFsrSharpness
    {
        get => _settings.FsrSharpness.HasValue;
        set
        {
            if (value == OverrideFsrSharpness) return;
            _settings.FsrSharpness = value ? 0.50 : null;
            OnPropertyChanged();
            OnPropertyChanged(nameof(FsrSharpness));
            OnPropertyChanged(nameof(FsrSharpnessDisplay));
        }
    }

    public double FsrSharpness
    {
        get => _settings.FsrSharpness ?? 0.50;
        set
        {
            if (!OverrideFsrSharpness) return;
            double rounded = Math.Clamp(Math.Round(value, 2), 0.0, 1.0);
            if (_settings.FsrSharpness == rounded) return;
            _settings.FsrSharpness = rounded;
            OnPropertyChanged();
            OnPropertyChanged(nameof(FsrSharpnessDisplay));
        }
    }

    public string FsrSharpnessDisplay =>
        _settings.FsrSharpness?.ToString("0.00", CultureInfo.InvariantCulture) ?? string.Empty;

    public IReadOnlyList<OptionItem> MenuPrewarmOptions { get; } =
    [
        new("Auto", "Auto"),
        new("On", "Enabled"),
        new("Off", "Disabled"),
        new("ColdOnly", "Cold cache only")
    ];

    public string MenuPrewarmMode
    {
        get => _settings.MenuPrewarmMode;
        set
        {
            if (_settings.MenuPrewarmMode == value) return;
            _settings.MenuPrewarmMode = value;
            OnPropertyChanged();
        }
    }

    public bool NativeHost
    {
        get => _settings.NativeHost;
        set
        {
            if (_settings.NativeHost == value) return;
            _settings.NativeHost = value;
            OnPropertyChanged();
        }
    }

    public bool EnableMouseLook
    {
        get => _settings.EnableMouseLook;
        set
        {
            if (_settings.EnableMouseLook == value) return;
            _settings.EnableMouseLook = value;
            OnPropertyChanged();
        }
    }

    public bool OverlayEnabled
    {
        get => _settings.OverlayEnabled;
        set
        {
            if (_settings.OverlayEnabled != value)
            {
                _settings.OverlayEnabled = value;
                OnPropertyChanged();
            }
        }
    }

    public bool VSyncEnabled
    {
        get => _settings.VSyncEnabled;
        set
        {
            if (_settings.VSyncEnabled != value)
            {
                _settings.VSyncEnabled = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(VSyncLabel));
            }
        }
    }

    public string VSyncLabel => _settings.VSyncEnabled ? "On" : "Off";

    public string TranslatedShaderPack
    {
        get => _settings.TranslatedShaderPack;
        set
        {
            if (_settings.TranslatedShaderPack != value)
            {
                _settings.TranslatedShaderPack = value;
                OnPropertyChanged();
            }
        }
    }

    public string PsoCacheDir
    {
        get => _settings.PsoCacheDir;
        set
        {
            if (_settings.PsoCacheDir != value)
            {
                _settings.PsoCacheDir = value;
                OnPropertyChanged();
            }
        }
    }

    public bool ShaderPrewarm
    {
        get => _settings.ShaderPrewarm;
        set
        {
            if (_settings.ShaderPrewarm != value)
            {
                _settings.ShaderPrewarm = value;
                OnPropertyChanged();
            }
        }
    }

    public bool GpuUploadHeap
    {
        get => _settings.GpuUploadHeap;
        set
        {
            if (_settings.GpuUploadHeap != value)
            {
                _settings.GpuUploadHeap = value;
                OnPropertyChanged();
            }
        }
    }

    public string InPlaceHeap
    {
        get => _settings.InPlaceHeap;
        set
        {
            if (_settings.InPlaceHeap != value)
            {
                _settings.InPlaceHeap = value;
                OnPropertyChanged();
            }
        }
    }

    public bool LazyTranslatedPso
    {
        get => _settings.LazyTranslatedPso;
        set
        {
            if (_settings.LazyTranslatedPso != value)
            {
                _settings.LazyTranslatedPso = value;
                OnPropertyChanged();
            }
        }
    }

    public bool NoDebugger
    {
        get => _settings.NoDebugger;
        set
        {
            if (_settings.NoDebugger != value)
            {
                _settings.NoDebugger = value;
                OnPropertyChanged();
            }
        }
    }

    public bool DebugLayer
    {
        get => _settings.DebugLayer;
        set
        {
            if (_settings.DebugLayer != value)
            {
                _settings.DebugLayer = value;
                OnPropertyChanged();
            }
        }
    }

    public bool TraceLog
    {
        get => _settings.TraceLog;
        set
        {
            if (_settings.TraceLog != value)
            {
                _settings.TraceLog = value;
                OnPropertyChanged();
            }
        }
    }

    public string RunTimeout
    {
        get => _settings.RunTimeout;
        set
        {
            if (_settings.RunTimeout != value)
            {
                _settings.RunTimeout = value;
                OnPropertyChanged();
            }
        }
    }

    public string GameInputScript
    {
        get => _settings.GameInputScript;
        set
        {
            if (_settings.GameInputScript != value)
            {
                _settings.GameInputScript = value;
                OnPropertyChanged();
            }
        }
    }

    public bool IsRunning
    {
        get => _isRunning;
        private set
        {
            if (_isRunning != value)
            {
                _isRunning = value;
                OnPropertyChanged();
                OnPropertyChanged(nameof(CanEditSettings));
                LaunchCommand.RaiseCanExecuteChanged();
                PrecompileCommand.RaiseCanExecuteChanged();
                StopCommand.RaiseCanExecuteChanged();
                SaveSettingsCommand.RaiseCanExecuteChanged();
                BrowseShaderPackCommand.RaiseCanExecuteChanged();
                BrowsePsoCacheCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public bool CanEditSettings => !IsRunning;

    public bool IsPrecompileBarVisible => _isPrecompiling || _hasPrecompileStatus;

    public bool IsPrecompileIndeterminate
    {
        get => _isPrecompileIndeterminate;
        private set
        {
            if (_isPrecompileIndeterminate != value)
            {
                _isPrecompileIndeterminate = value;
                OnPropertyChanged();
            }
        }
    }

    public double PrecompileProgressPercent
    {
        get => _precompileProgressPercent;
        private set
        {
            if (Math.Abs(_precompileProgressPercent - value) > 0.01)
            {
                _precompileProgressPercent = value;
                OnPropertyChanged();
            }
        }
    }

    public string PrecompileStatusText
    {
        get => _precompileStatusText;
        private set
        {
            if (_precompileStatusText != value)
            {
                _precompileStatusText = value;
                OnPropertyChanged();
            }
        }
    }

    public bool IsConsoleExpanded
    {
        get => _isConsoleExpanded;
        set
        {
            if (_isConsoleExpanded != value)
            {
                _isConsoleExpanded = value;
                OnPropertyChanged();
            }
        }
    }

    public string StatusText
    {
        get => _statusText;
        private set
        {
            if (_statusText != value)
            {
                _statusText = value;
                OnPropertyChanged();
            }
        }
    }

    public string ConsoleOutput
    {
        get => _consoleOutput;
        private set
        {
            if (_consoleOutput != value)
            {
                _consoleOutput = value;
                OnPropertyChanged();
            }
        }
    }

    private void Launch()
    {
        try
        {
            _paths.CheckRuntimeBeforeLaunch(_settings.NativeHost);
            _settingsStore.Save(_settings);
            ClearConsole();
            IsConsoleExpanded = true;

            if (_settings.ShaderPrewarm &&
                !_paths.HasCompiledPsoLibrary(_settings.PsoCacheDir) &&
                File.Exists(_paths.PrecompileScriptPath))
            {
                _launchAfterPrecompile = true;
                StartPrecompileInternal();
            }
            else
            {
                _launchAfterPrecompile = false;
                StatusText = "Running";
                IsRunning = true;
                AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Starting game session...");
                _launchService.Start();
            }
        }
        catch (Exception ex)
        {
            IsRunning = false;
            _isPrecompiling = false;
            _launchAfterPrecompile = false;
            IsPrecompileIndeterminate = false;
            StatusText = "Launch Failed";
            AppendLogLine($"[error] {ex.Message}");
            MessageBox.Show(ex.Message, "Launch Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void PrecompileShaders()
    {
        try
        {
            _settingsStore.Save(_settings);
            ClearConsole();
            IsConsoleExpanded = true;
            _launchAfterPrecompile = false;
            StartPrecompileInternal();
        }
        catch (Exception ex)
        {
            IsRunning = false;
            _isPrecompiling = false;
            _launchAfterPrecompile = false;
            IsPrecompileIndeterminate = false;
            StatusText = "Precompile Failed";
            PrecompileStatusText = ex.Message;
            _hasPrecompileStatus = true;
            OnPropertyChanged(nameof(IsPrecompileBarVisible));
            AppendLogLine($"[error] {ex.Message}");
            MessageBox.Show(ex.Message, "Precompile Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void StartPrecompileInternal()
    {
        _precompileStage = "Compute";
        _isPrecompiling = true;
        _hasPrecompileStatus = true;
        IsPrecompileIndeterminate = true;
        PrecompileProgressPercent = 0.0;
        PrecompileStatusText = "Preparing shader precompiler...";
        OnPropertyChanged(nameof(IsPrecompileBarVisible));
        StatusText = "Precompiling Shaders";
        IsRunning = true;
        AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Precompiling compute shaders...");
        _launchService.StartPrecompile(_settings);
    }

    private async void Stop()
    {
        StatusText = "Stopping...";
        AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Stopping session...");
        try
        {
            await _launchService.StopAsync();
        }
        catch (Exception ex)
        {
            AppendLogLine($"[error] {ex.Message}");
        }
    }

    private void SaveSettings()
    {
        try
        {
            _settingsStore.Save(_settings);
            StatusText = "Settings Saved";
        }
        catch (Exception ex)
        {
            StatusText = "Save Failed";
            MessageBox.Show(ex.Message, "Save Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void OpenLogsFolder()
    {
        try
        {
            string folder = _paths.GetLogsFolderToOpen();
            Process.Start(new ProcessStartInfo
            {
                FileName = folder,
                UseShellExecute = true
            });
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Open Folder Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void OpenIni()
    {
        try
        {
            if (!File.Exists(_paths.IniPath))
            {
                _settingsStore.Save(_settings);
            }

            Process.Start(new ProcessStartInfo
            {
                FileName = _paths.IniPath,
                UseShellExecute = true
            });
        }
        catch (Exception ex)
        {
            MessageBox.Show(ex.Message, "Open INI Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
    }

    private void BrowseShaderPack()
    {
        OpenFileDialog dialog = new()
        {
            Title = "Select Translated Shader Pack",
            Filter = "Shader Pack (*.pcshp)|*.pcshp|All Files (*.*)|*.*",
            CheckFileExists = true
        };

        if (!string.IsNullOrWhiteSpace(TranslatedShaderPack))
        {
            string? initialDir = Path.GetDirectoryName(TranslatedShaderPack);
            if (!string.IsNullOrEmpty(initialDir) && Directory.Exists(initialDir))
            {
                dialog.InitialDirectory = initialDir;
            }
        }
        else if (Directory.Exists(_paths.DefaultPsoCacheDir))
        {
            dialog.InitialDirectory = _paths.DefaultPsoCacheDir;
        }
        else if (Directory.Exists(_paths.CompatRoot))
        {
            dialog.InitialDirectory = _paths.CompatRoot;
        }

        if (dialog.ShowDialog() == true)
        {
            TranslatedShaderPack = dialog.FileName;
        }
    }

    private void BrowsePsoCache()
    {
        OpenFolderDialog dialog = new()
        {
            Title = "Select PSO Cache Directory"
        };

        if (!string.IsNullOrWhiteSpace(PsoCacheDir) && Directory.Exists(PsoCacheDir))
        {
            dialog.InitialDirectory = PsoCacheDir;
        }
        else if (Directory.Exists(_paths.DefaultPsoCacheDir))
        {
            dialog.InitialDirectory = _paths.DefaultPsoCacheDir;
        }
        else if (Directory.Exists(_paths.CompatRoot))
        {
            dialog.InitialDirectory = _paths.CompatRoot;
        }

        if (dialog.ShowDialog() == true)
        {
            PsoCacheDir = dialog.FolderName;
        }
    }

    private void ClearConsole()
    {
        _logLines.Clear();
        ConsoleOutput = string.Empty;
    }

    private void OnProcessOutputReceived(string line)
    {
        _dispatcher.BeginInvoke(() =>
        {
            AppendLogLine(line);
            if (_isPrecompiling)
            {
                UpdatePrecompileProgress(line);
            }
        });
    }

    private void UpdatePrecompileProgress(string line)
    {
        if (line == "Starting captured Graphics PSO prewarm...")
        {
            _precompileStage = "Graphics";
            IsPrecompileIndeterminate = true;
            PrecompileStatusText = "Preparing captured Graphics PSOs...";
            return;
        }
        if (line == "Graphics prewarm skipped: no captured replay records")
        {
            IsPrecompileIndeterminate = false;
            PrecompileProgressPercent = 100.0;
            PrecompileStatusText = "Compute prewarm complete. No captured Graphics PSOs available.";
            return;
        }
        Match m = ProgressRegex.Match(line);
        if (m.Success &&
            int.TryParse(m.Groups["done"].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int done) &&
            int.TryParse(m.Groups["total"].Value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int total) &&
            total > 0)
        {
            double pct = Math.Clamp(done * 100.0 / total, 0.0, 100.0);
            IsPrecompileIndeterminate = false;
            PrecompileProgressPercent = pct;
            PrecompileStatusText =
                $"Precompiling {_precompileStage} {done}/{total} ({pct:0}%): compiled={m.Groups["compiled"].Value}, warmed={m.Groups["warmed"].Value}, cached={m.Groups["cached"].Value}, failed={m.Groups["failed"].Value}, {m.Groups["elapsed"].Value}s";
            StatusText = $"Precompiling ({pct:0}%)";
            return;
        }

        Match s = SummaryRegex.Match(line);
        if (s.Success)
        {
            IsPrecompileIndeterminate = false;
            PrecompileProgressPercent = 100.0;
            PrecompileStatusText =
                $"{_precompileStage} precompile complete ({s.Groups["total"].Value} total): compiled={s.Groups["compiled"].Value}, warmed={s.Groups["warmed"].Value}, cached={s.Groups["cached"].Value}, failed={s.Groups["failed"].Value}, {s.Groups["elapsed"].Value}s";
        }
    }

    private void OnSessionExited(SessionKind kind, int exitCode, bool wasStopped)
    {
        _dispatcher.BeginInvoke(() =>
        {
            if (kind == SessionKind.Precompile)
            {
                _isPrecompiling = false;
                IsPrecompileIndeterminate = false;
                bool continueLaunch = _launchAfterPrecompile && !wasStopped && exitCode == 0;
                _launchAfterPrecompile = false;

                if (continueLaunch)
                {
                    AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Shader prewarm complete; launching game...");
                    try
                    {
                        StatusText = "Running";
                        _launchService.Start();
                        return;
                    }
                    catch (Exception ex)
                    {
                        IsRunning = false;
                        StatusText = "Launch Failed";
                        AppendLogLine($"[error] {ex.Message}");
                        MessageBox.Show(ex.Message, "Launch Error", MessageBoxButton.OK, MessageBoxImage.Error);
                        return;
                    }
                }

                IsRunning = false;
                if (wasStopped)
                {
                    StatusText = "Precompile Stopped";
                    PrecompileStatusText = "Precompile cancelled.";
                }
                else if (exitCode == 0)
                {
                    StatusText = "Precompile Ready";
                    PrecompileProgressPercent = 100.0;
                }
                else
                {
                    StatusText = $"Precompile Failed ({exitCode})";
                    PrecompileStatusText = $"Precompile failed (exit code {exitCode}).";
                }
                AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Precompile finished (exit code {exitCode}).");
                return;
            }

            // F1 can save settings while the launcher is open. Reload before
            // another launch so the model cannot overwrite those changes.
            try
            {
                _settings = _settingsStore.LoadOrInitialize();
                OnPropertyChanged(string.Empty);
            }
            catch (Exception ex)
            {
                AppendLogLine($"[error] Reloading settings: {ex.Message}");
            }
            IsRunning = false;
            StatusText = wasStopped ? "Stopped" : $"Exited ({exitCode})";
            AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Session ended (exit code {exitCode}).");
        });
    }

    private void AppendLogLine(string line)
    {
        _logLines.Enqueue(line);
        while (_logLines.Count > MaxLogLines)
        {
            _logLines.Dequeue();
        }

        ConsoleOutput = string.Join(Environment.NewLine, _logLines);
    }

    public void Dispose()
    {
        _launchService.OutputReceived -= OnProcessOutputReceived;
        _launchService.SessionExited -= OnSessionExited;
        _launchService.Dispose();
    }

    private void OnPropertyChanged([CallerMemberName] string? propertyName = null)
    {
        PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(propertyName));
    }
}
