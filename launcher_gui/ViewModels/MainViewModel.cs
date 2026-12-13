using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.CompilerServices;
using System.Windows;
using System.Windows.Threading;
using Microsoft.Win32;
using PcCompatLauncher.Models;
using PcCompatLauncher.Services;

namespace PcCompatLauncher.ViewModels;

// Coordinates launcher settings, INI persistence and mapped sessions.
public sealed class MainViewModel : INotifyPropertyChanged, IDisposable
{
    private const int MaxLogLines = 2000;
    // The native worker controller and standalone diagnostics share this stdout contract.
    private readonly WorkspacePaths _paths;
    private readonly SettingsStore _settingsStore;
    private readonly LaunchSessionService _launchService;
    private readonly Dispatcher _dispatcher;
    private readonly Queue<string> _logLines = new();

    private LauncherSettings _settings;
    private bool _isRunning;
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
    public RelayCommand StopCommand { get; }
    public RelayCommand SaveSettingsCommand { get; }
    public RelayCommand OpenLogsFolderCommand { get; }
    public RelayCommand OpenIniCommand { get; }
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
        StopCommand = new RelayCommand(Stop, () => IsRunning);
        SaveSettingsCommand = new RelayCommand(SaveSettings, () => !IsRunning);
        OpenLogsFolderCommand = new RelayCommand(OpenLogsFolder);
        OpenIniCommand = new RelayCommand(OpenIni);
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
                StopCommand.RaiseCanExecuteChanged();
                SaveSettingsCommand.RaiseCanExecuteChanged();
                BrowsePsoCacheCommand.RaiseCanExecuteChanged();
            }
        }
    }

    public bool CanEditSettings => !IsRunning;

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

            StatusText = "Running";
            IsRunning = true;
            AppendLogLine($"[{DateTime.Now:HH:mm:ss}] Starting game session...");
            _launchService.Start();
        }
        catch (Exception ex)
        {
            IsRunning = false;
            StatusText = "Launch Failed";
            AppendLogLine($"[error] {ex.Message}");
            MessageBox.Show(ex.Message, "Launch Error", MessageBoxButton.OK, MessageBoxImage.Error);
        }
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
        });
    }

    private void OnSessionExited(int exitCode, bool wasStopped)
    {
        _dispatcher.BeginInvoke(() =>
        {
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
