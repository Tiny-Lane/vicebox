namespace PcCompatLauncher.Models;

// Persisted launcher and pc_compat runtime settings backed by config/pc_compat_settings.ini.
public sealed class LauncherSettings
{
    // Display, console profile, and upscaler settings.
    public string ConsoleProfile { get; set; } = "Auto";
    public string UpscalerMode { get; set; } = "Auto";
    public string UpscalerQuality { get; set; } = "Quality";
    public double? FsrSharpness { get; set; }
    public bool OverlayEnabled { get; set; } = true;
    public bool VSyncEnabled { get; set; } = false;

    // Shader cache, PSO compilation, and D3D12 heap settings.
    public string TranslatedShaderPack { get; set; } = string.Empty;
    public string PsoCacheDir { get; set; } = string.Empty;
    public bool ShaderPrewarm { get; set; } = true;
    public string MenuPrewarmMode { get; set; } = "Auto";
    public bool GpuUploadHeap { get; set; } = true;
    public string InPlaceHeap { get; set; } = "auto";
    public bool LazyTranslatedPso { get; set; } = true;

    // Runner diagnostics, timeout (capped at 600s by boxpcxs-runner/mapped/launch_mapped.ps1), and scripted input.
    public bool NoDebugger { get; set; } = true;
    public bool DebugLayer { get; set; } = false;
    public bool TraceLog { get; set; } = false;
    public bool NativeHost { get; set; }
    public bool EnableMouseLook { get; set; }
    public string RunTimeout { get; set; } = "600s";
    public string GameInputScript { get; set; } = string.Empty;
}
