using System.IO;
using System.Text;

namespace PcCompatLauncher.Services;

// Line-preserving INI document helper with atomic UTF-8 (no BOM) saves for pc_compat_settings.ini.
public sealed class IniDocument
{
    private readonly List<string> _lines;

    public IniDocument(IEnumerable<string>? lines = null)
    {
        _lines = lines is null ? [] : [.. lines];
    }

    public static IniDocument Load(string path)
    {
        if (!File.Exists(path))
        {
            return new IniDocument();
        }

        string[] rawLines = File.ReadAllLines(path, Encoding.UTF8);
        return new IniDocument(rawLines);
    }

    // Match the runtime's last assignment and support files written before sections were used.
    public bool TryGetValue(string section, string key, out string value, bool stripInlineComment = false, bool allowUnsectioned = true)
    {
        string currentSection = string.Empty;
        string? matching = null;
        string? unsectioned = null;
        foreach (string rawLine in _lines)
        {
            if (IsSectionHeader(rawLine.Trim(), out string header))
            {
                currentSection = header;
                continue;
            }
            if (!TryParseKeyValue(rawLine, out string parsedKey, out string parsedValue) ||
                !string.Equals(parsedKey, key, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            if (stripInlineComment)
            {
                int commentIdx = parsedValue.IndexOfAny(['#', ';']);
                if (commentIdx >= 0)
                {
                    parsedValue = parsedValue[..commentIdx].Trim();
                }
            }

            if (string.Equals(currentSection, section, StringComparison.OrdinalIgnoreCase)) matching = parsedValue;
            else if (allowUnsectioned && currentSection.Length == 0) unsectioned = parsedValue;
        }
        value = matching ?? unsectioned ?? string.Empty;
        return matching is not null || unsectioned is not null;
    }

    // Updates an existing key in place (preserving comments/layout) or inserts it into the target section.
    public void SetValue(string section, string key, string value)
    {
        string currentSection = string.Empty;
        int sectionHeaderIndex = -1;
        int sectionInsertIndex = -1;
        int existingIndexInSection = -1;

        for (int i = 0; i < _lines.Count; i++)
        {
            string trimmed = _lines[i].Trim();
            if (IsSectionHeader(trimmed, out string headerName))
            {
                currentSection = headerName;
                if (string.Equals(headerName, section, StringComparison.OrdinalIgnoreCase))
                {
                    sectionHeaderIndex = i;
                    sectionInsertIndex = i + 1;
                }
                continue;
            }

            if (sectionHeaderIndex >= 0 &&
                string.Equals(currentSection, section, StringComparison.OrdinalIgnoreCase) &&
                trimmed.Length > 0)
            {
                sectionInsertIndex = i + 1;
            }

            if (TryParseKeyValue(_lines[i], out string parsedKey, out _) &&
                string.Equals(parsedKey, key, StringComparison.OrdinalIgnoreCase))
            {
                if (string.Equals(currentSection, section, StringComparison.OrdinalIgnoreCase))
                {
                    existingIndexInSection = i;
                }
            }
        }

        string formattedLine = $"{key}={value}";
        if (existingIndexInSection >= 0)
        {
            _lines[existingIndexInSection] = formattedLine;
            return;
        }

        if (sectionHeaderIndex >= 0)
        {
            _lines.Insert(sectionInsertIndex, formattedLine);
            return;
        }

        if (_lines.Count > 0 && !string.IsNullOrWhiteSpace(_lines[^1]))
        {
            _lines.Add(string.Empty);
        }

        _lines.Add($"[{section}]");
        _lines.Add(formattedLine);
    }

    public void RemoveValue(string section, string key)
    {
        string currentSection = string.Empty;
        _lines.RemoveAll(line =>
        {
            if (IsSectionHeader(line.Trim(), out string header)) currentSection = header;
            return string.Equals(currentSection, section, StringComparison.OrdinalIgnoreCase) &&
                TryParseKeyValue(line, out string parsedKey, out _) &&
                string.Equals(parsedKey, key, StringComparison.OrdinalIgnoreCase);
        });
    }

    public void EnsureKeyDefault(string section, string key, string defaultValue)
    {
        if (!TryGetValue(section, key, out _))
        {
            SetValue(section, key, defaultValue);
        }
    }

    // Writes to a temporary sibling file first and atomically replaces the destination file.
    public void Save(string path)
    {
        string? parentDir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(parentDir))
        {
            Directory.CreateDirectory(parentDir);
        }

        string tmpPath = $"{path}.tmp.{Environment.ProcessId}.{Environment.TickCount64}";
        string content = string.Join("\r\n", _lines) + "\r\n";
        UTF8Encoding utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);
        try
        {
            File.WriteAllText(tmpPath, content, utf8NoBom);
            File.Move(tmpPath, path, overwrite: true);
        }
        finally
        {
            File.Delete(tmpPath);
        }
    }

    private static bool IsSectionHeader(string trimmedLine, out string sectionName)
    {
        if (trimmedLine.Length >= 3 && trimmedLine[0] == '[' && trimmedLine[^1] == ']')
        {
            sectionName = trimmedLine[1..^1].Trim();
            return sectionName.Length > 0;
        }

        sectionName = string.Empty;
        return false;
    }

    private static bool TryParseKeyValue(string rawLine, out string key, out string value)
    {
        string trimmed = rawLine.Trim();
        if (trimmed.Length == 0 || trimmed[0] == '#' || trimmed[0] == ';' || trimmed[0] == '[')
        {
            key = string.Empty;
            value = string.Empty;
            return false;
        }

        int eq = trimmed.IndexOf('=');
        if (eq <= 0)
        {
            key = string.Empty;
            value = string.Empty;
            return false;
        }

        key = trimmed[..eq].Trim();
        value = trimmed[(eq + 1)..].Trim();
        return key.Length > 0;
    }
}
