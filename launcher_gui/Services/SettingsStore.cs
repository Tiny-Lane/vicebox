using System.Globalization;
using System.IO;
using PcCompatLauncher.Models;

namespace PcCompatLauncher.Services;

// Loads, validates, and persists LauncherSettings in config/pc_compat_settings.ini.
public sealed class SettingsStore
{
    private static readonly string[] ValidProfiles = ["Auto", "XSX", "XSS"];
    private static readonly string[] ValidUpscalerModes = ["Auto", "Off", "FSR"];
    private static readonly string[] ValidUpscalerQualities = ["Native", "Quality", "Balanced", "Performance", "UltraPerformance"];
    private static readonly string[] ValidInPlaceModes = ["auto", "1", "0"];
    private static readonly string[] ValidTimeouts = ["600s", "120s", "180s", "300s"];

    private readonly WorkspacePaths _paths;

    public SettingsStore(WorkspacePaths paths)
    {
        _paths = paths;
    }

    public LauncherSettings CreateDefaults()
    {
        return new LauncherSettings
        {
            ConsoleProfile = "Auto",
            UpscalerMode = "Auto",
            UpscalerQuality = "Quality",
            OverlayEnabled = true,
            VSyncEnabled = false,
            TranslatedShaderPack = _paths.ResolveShaderPack(),
            PsoCacheDir = _paths.DefaultPsoCacheDir,
            ShaderPrewarm = true,
            GpuUploadHeap = true,
            InPlaceHeap = "auto",
            LazyTranslatedPso = true,
            NoDebugger = true,
            DebugLayer = false,
            TraceLog = false,
            RunTimeout = "600s",
            GameInputScript = string.Empty
        };
    }

    public LauncherSettings LoadOrInitialize()
    {
        LauncherSettings settings = CreateDefaults();

        if (!File.Exists(_paths.IniPath))
        {
            Save(settings);
            return settings;
        }

        IniDocument doc = IniDocument.Load(_paths.IniPath);

        if (doc.TryGetValue("Console", "consoleProfile", out string profile, stripInlineComment: true))
        {
            settings.ConsoleProfile = NormalizeConsoleProfile(profile, settings.ConsoleProfile);
        }

        if (doc.TryGetValue("Upscaler", "upscalerMode", out string mode, stripInlineComment: true))
        {
            settings.UpscalerMode = NormalizeUpscalerMode(mode);
        }

        if (doc.TryGetValue("Upscaler", "upscalerQuality", out string quality, stripInlineComment: true))
        {
            settings.UpscalerQuality = NormalizeUpscalerQuality(quality, settings.UpscalerQuality);
        }

        // Existing launcher INIs stored this key in Launcher. A canonical value of
        // "default" has precedence over that legacy override too.
        if ((doc.TryGetValue("Upscaler", "fsrSharpness", out string sharpnessText, stripInlineComment: true, allowUnsectioned: false) ||
             doc.TryGetValue("Launcher", "fsrSharpness", out sharpnessText, stripInlineComment: true)) &&
            double.TryParse(sharpnessText, NumberStyles.Float, CultureInfo.InvariantCulture, out double sharpness) &&
            double.IsFinite(sharpness) && sharpness >= 0)
        {
            settings.FsrSharpness = Math.Clamp(sharpness, 0.0, 1.0);
        }

        if (doc.TryGetValue("ShaderPrewarm", "menuPrewarmMode", out string menuPrewarm, stripInlineComment: true))
        {
            settings.MenuPrewarmMode = NormalizeMenuPrewarmMode(menuPrewarm);
        }

        if (doc.TryGetValue("Overlay", "overlayEnabled", out string overlayText, stripInlineComment: true) &&
            TryParseBool(overlayText, out bool overlayEnabled))
        {
            settings.OverlayEnabled = overlayEnabled;
        }

        if (doc.TryGetValue("Launcher", "vsync", out string vsyncText, stripInlineComment: true) &&
            TryParseBool(vsyncText, out bool vsync))
        {
            settings.VSyncEnabled = vsync;
        }

        if (doc.TryGetValue("Launcher", "translatedShaderPack", out string shaderPack))
        {
            settings.TranslatedShaderPack = shaderPack;
        }

        if (doc.TryGetValue("Launcher", "psoCacheDir", out string psoCacheDir) &&
            !string.IsNullOrWhiteSpace(psoCacheDir))
        {
            settings.PsoCacheDir = psoCacheDir;
        }

        if (doc.TryGetValue("Launcher", "shaderPrewarm", out string prewarmText, stripInlineComment: true) &&
            TryParseBool(prewarmText, out bool prewarm))
        {
            settings.ShaderPrewarm = prewarm;
        }

        if (doc.TryGetValue("Launcher", "gpuUploadHeap", out string gpuUploadText, stripInlineComment: true) &&
            TryParseBool(gpuUploadText, out bool gpuUpload))
        {
            settings.GpuUploadHeap = gpuUpload;
        }

        if (doc.TryGetValue("Launcher", "inPlaceHeap", out string inPlaceText, stripInlineComment: true))
        {
            settings.InPlaceHeap = NormalizeInPlaceHeap(inPlaceText, settings.InPlaceHeap);
        }

        if (doc.TryGetValue("Launcher", "lazyTranslatedPso", out string lazyPsoText, stripInlineComment: true) &&
            TryParseBool(lazyPsoText, out bool lazyPso))
        {
            settings.LazyTranslatedPso = lazyPso;
        }

        if (doc.TryGetValue("Launcher", "noDebugger", out string noDbgText, stripInlineComment: true) &&
            TryParseBool(noDbgText, out bool noDbg))
        {
            settings.NoDebugger = noDbg;
        }

        if (doc.TryGetValue("Launcher", "debugLayer", out string dbgLayerText, stripInlineComment: true) &&
            TryParseBool(dbgLayerText, out bool dbgLayer))
        {
            settings.DebugLayer = dbgLayer;
        }

        if (doc.TryGetValue("Launcher", "traceLog", out string traceText, stripInlineComment: true) &&
            TryParseBool(traceText, out bool trace))
        {
            settings.TraceLog = trace;
        }

        if (doc.TryGetValue("Launcher", "nativeHost", out string nativeHostText, stripInlineComment: true) &&
            TryParseBool(nativeHostText, out bool nativeHost))
        {
            settings.NativeHost = nativeHost;
        }

        if (doc.TryGetValue("Launcher", "enableMouseLook", out string mouseLookText, stripInlineComment: true) &&
            TryParseBool(mouseLookText, out bool mouseLook))
        {
            settings.EnableMouseLook = mouseLook;
        }

        if (doc.TryGetValue("Launcher", "runTimeout", out string timeoutText, stripInlineComment: true))
        {
            settings.RunTimeout = NormalizeRunTimeout(timeoutText, settings.RunTimeout);
        }

        if (doc.TryGetValue("Launcher", "gameInputScript", out string inputScript))
        {
            settings.GameInputScript = inputScript;
        }

        return settings;
    }

    public void Save(LauncherSettings settings)
    {
        bool isNewFile = !File.Exists(_paths.IniPath);
        IniDocument doc = isNewFile ? new IniDocument(["# pc_compat runtime settings"]) : IniDocument.Load(_paths.IniPath);

        // Runtime sections shared with boxpcxs (common/pc_compat_config.h).
        doc.SetValue("Console", "consoleProfile", NormalizeConsoleProfile(settings.ConsoleProfile));
        doc.SetValue("Upscaler", "upscalerMode", NormalizeUpscalerMode(settings.UpscalerMode));
        doc.SetValue("Upscaler", "upscalerQuality", NormalizeUpscalerQuality(settings.UpscalerQuality));
        doc.SetValue("Overlay", "overlayEnabled", settings.OverlayEnabled ? "1" : "0");

        if (isNewFile)
        {
            doc.EnsureKeyDefault("Overlay", "overlayShowPerfGraph", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowCpuGpu", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowDraws", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowVram", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowProcessMem", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowUmaStats", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowUpscaler", "1");
            doc.EnsureKeyDefault("Overlay", "overlayShowConsoleProfile", "1");
        }

        doc.SetValue("Upscaler", "fsrSharpness", settings.FsrSharpness is double sharpness
            ? Math.Clamp(sharpness, 0, 1).ToString("0.###", CultureInfo.InvariantCulture) : "default");
        doc.SetValue("ShaderPrewarm", "menuPrewarmMode", NormalizeMenuPrewarmMode(settings.MenuPrewarmMode));
        doc.RemoveValue("Launcher", "fsrSharpness");
        doc.RemoveValue("Launcher", "resolutionScale");

        // Launcher-owned settings persisted alongside runtime config.
        doc.SetValue("Launcher", "vsync", settings.VSyncEnabled ? "1" : "0");
        doc.SetValue("Launcher", "translatedShaderPack", settings.TranslatedShaderPack.Trim());
        doc.SetValue("Launcher", "psoCacheDir", settings.PsoCacheDir.Trim());
        doc.SetValue("Launcher", "shaderPrewarm", settings.ShaderPrewarm ? "1" : "0");
        doc.SetValue("Launcher", "gpuUploadHeap", settings.GpuUploadHeap ? "1" : "0");
        doc.SetValue("Launcher", "inPlaceHeap", NormalizeInPlaceHeap(settings.InPlaceHeap));
        doc.SetValue("Launcher", "lazyTranslatedPso", settings.LazyTranslatedPso ? "1" : "0");
        doc.SetValue("Launcher", "noDebugger", settings.NoDebugger ? "1" : "0");
        doc.SetValue("Launcher", "debugLayer", settings.DebugLayer ? "1" : "0");
        doc.SetValue("Launcher", "traceLog", settings.TraceLog ? "1" : "0");
        doc.SetValue("Launcher", "nativeHost", settings.NativeHost ? "1" : "0");
        doc.SetValue("Launcher", "enableMouseLook", settings.EnableMouseLook ? "1" : "0");
        doc.SetValue("Launcher", "runTimeout", NormalizeRunTimeout(settings.RunTimeout));
        doc.SetValue("Launcher", "gameInputScript", settings.GameInputScript.Trim());

        doc.Save(_paths.IniPath);
    }

    public static string NormalizeConsoleProfile(string? input, string fallback = "Auto") =>
        input?.Trim().ToLowerInvariant() switch
        {
            "anaconda" or "xboxseriesx" or "xboxscarlettanaconda" or "7" => "XSX",
            "lockhart" or "xboxseriess" or "xboxscarlettlockhart" or "6" => "XSS",
            _ => NormalizeOption(input, ValidProfiles, fallback)
        };

    public static string NormalizeUpscalerMode(string? input, string fallback = "Off") =>
        NormalizeOption(input, ValidUpscalerModes, fallback);

    public static string NormalizeUpscalerQuality(string? input, string fallback = "Quality") =>
        NormalizeOption(input, ValidUpscalerQualities, fallback);

    public static string NormalizeInPlaceHeap(string? input, string fallback = "auto") =>
        NormalizeOption(input, ValidInPlaceModes, fallback);

    public static string NormalizeRunTimeout(string? input, string fallback = "600s") =>
        NormalizeOption(input, ValidTimeouts, fallback);

    private static string NormalizeOption(string? input, string[] allowed, string fallback)
    {
        if (string.IsNullOrWhiteSpace(input))
        {
            return fallback;
        }

        string trimmed = input.Trim();
        foreach (string option in allowed)
        {
            if (string.Equals(trimmed, option, StringComparison.OrdinalIgnoreCase))
            {
                return option;
            }
        }

        return fallback;
    }

    public static double ScaleForQualityPreset(string quality)
    {
        return quality switch
        {
            "Native" => 1.00,
            "Quality" => 1.0 / 1.5,
            "Balanced" => 1.0 / 1.7,
            "Performance" => 0.50,
            "UltraPerformance" => 1.0 / 3.0,
            _ => 1.0 / 1.5
        };
    }

    private static string NormalizeMenuPrewarmMode(string input) =>
        input.Trim().ToLowerInvariant() switch
        {
            "1" or "on" or "true" or "yes" => "On",
            "0" or "off" or "false" or "no" => "Off",
            "coldonly" or "cold_only" or "cold" => "ColdOnly",
            _ => "Auto"
        };

    private static bool TryParseBool(string text, out bool result)
    {
        string t = text.Trim();
        if (t == "1" ||
            string.Equals(t, "true", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(t, "yes", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(t, "on", StringComparison.OrdinalIgnoreCase))
        {
            result = true;
            return true;
        }

        if (t == "0" ||
            string.Equals(t, "false", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(t, "no", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(t, "off", StringComparison.OrdinalIgnoreCase))
        {
            result = false;
            return true;
        }

        result = false;
        return false;
    }
}
