using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

/// <summary>
/// Prepares a copy of a 3DGS .ply for aras-p/UnityGaussianSplatting v2.0.0, without Unity types (checked by Tests/Validate-Projection.ps1
/// and MIRAGE > Validate > Splat person checks). Only binary little-endian files whose first element is 'vertex' with scalar properties
/// and float x, y, z and opacity are handled.
///  - Infinite opacity: some exporters write the opacity logit of fully opaque splats as +infinity (fully transparent: -infinity). The
///    opacity sigmoid(logit) is 1 (0) there, but the loader rejects every non-finite value ("Invalid or unrepresentable values"). These
///    logits are set to +/-<see cref="LogitLimit"/> (opacity 1 - 2e-9 or 2e-9).
///  - Floor crop: scans of a standing person usually contain a disc of the floor they stood on. Splats lower than
///    <c>floorCropMeters</c> above the lowest splat (along the up axis, +y or -y of the file) are removed.
/// <see cref="SamplePositions"/> reads splat centres for the person's surface distance (SplatPerson.SurfaceDistances).
/// </summary>
public static class SplatPlyPrepare
{
    public const float LogitLimit = 20f;

    public struct Result
    {
        public int Count;            // vertices in the source
        public int InfiniteOpacity;  // logits set to +/-LogitLimit
        public int Cropped;          // vertices removed by the floor crop
        public bool Written;         // the target was written (something changed)
        public string Problem;       // layout not handled; nothing was written
    }

    /// <summary>
    /// Writes <paramref name="target"/> when the source has infinite opacity logits or splats below the floor crop; writes nothing otherwise.
    /// <paramref name="upSign"/> is +1 when +y of the file points up, -1 when -y does. <paramref name="floorCropMeters"/> 0 keeps all splats.
    /// </summary>
    public static Result Prepare(string source, string target, int upSign, float floorCropMeters)
    {
        var result = new Result();
        byte[] bytes = File.ReadAllBytes(source);
        if (!ParseHeader(bytes, out var layout, out result.Problem)) return result;
        long end = layout.DataStart + (long)layout.Count * layout.Stride;
        if (end > bytes.Length) { result.Problem = "file shorter than its header says"; return result; }
        result.Count = layout.Count;

        for (int i = 0; i < layout.Count; i++)
        {
            int at = layout.DataStart + i * layout.Stride + layout.Opacity;
            float logit = BitConverter.ToSingle(bytes, at);
            if (!float.IsInfinity(logit)) continue;
            Buffer.BlockCopy(BitConverter.GetBytes(logit > 0f ? LogitLimit : -LogitLimit), 0, bytes, at, 4);
            result.InfiniteOpacity++;
        }

        var keep = new bool[layout.Count];
        int kept = layout.Count;
        float sign = upSign < 0 ? -1f : 1f, lowest = float.PositiveInfinity;
        for (int i = 0; i < layout.Count; i++) lowest = Math.Min(lowest, sign * Y(bytes, layout, i));
        for (int i = 0; i < layout.Count; i++)
        {
            keep[i] = floorCropMeters <= 0f || sign * Y(bytes, layout, i) - lowest >= floorCropMeters;
            if (!keep[i]) kept--;
        }
        result.Cropped = layout.Count - kept;
        if (result.InfiniteOpacity == 0 && result.Cropped == 0) return result;
        if (kept == 0) { result.Problem = "the floor crop removes every splat"; return result; }

        string header = Encoding.ASCII.GetString(bytes, 0, layout.DataStart);
        header = header.Substring(0, layout.CountLineStart) + "element vertex " + kept + header.Substring(layout.CountLineEnd);
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(target)));
        using (var stream = new FileStream(target, FileMode.Create, FileAccess.Write))
        {
            byte[] head = Encoding.ASCII.GetBytes(header);
            stream.Write(head, 0, head.Length);
            for (int i = 0; i < layout.Count; i++)
                if (keep[i]) stream.Write(bytes, layout.DataStart + i * layout.Stride, layout.Stride);
            stream.Write(bytes, (int)end, bytes.Length - (int)end); // later elements, if any
        }
        result.Written = true;
        return result;
    }

    /// <summary>
    /// Centres (x, y, z triplets in file coordinates) of at most <paramref name="maxPoints"/> splats with opacity sigmoid(logit) of at
    /// least <paramref name="minOpacity"/>, taken at an even stride over the qualifying splats; null and a <paramref name="problem"/> for
    /// a layout this class does not handle (it also needs float x and z).
    /// </summary>
    public static float[] SamplePositions(string path, int maxPoints, float minOpacity, out string problem)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (!ParseHeader(bytes, out var layout, out problem)) return null;
        if (layout.X < 0 || layout.Z < 0) { problem = "no float x and z properties"; return null; }
        if (layout.DataStart + (long)layout.Count * layout.Stride > bytes.Length) { problem = "file shorter than its header says"; return null; }
        double p = Math.Min(Math.Max(minOpacity, 1e-6), 1.0 - 1e-6);
        float minLogit = (float)Math.Log(p / (1.0 - p));
        int qualifying = 0;
        for (int i = 0; i < layout.Count; i++)
            if (Qualifies(bytes, layout, i, minLogit)) qualifying++;
        int stride = Math.Max(1, (qualifying + Math.Max(1, maxPoints) - 1) / Math.Max(1, maxPoints));
        var points = new List<float>(3 * (qualifying / stride + 1));
        for (int i = 0, seen = 0; i < layout.Count; i++)
        {
            if (!Qualifies(bytes, layout, i, minLogit) || seen++ % stride != 0) continue;
            int row = layout.DataStart + i * layout.Stride;
            points.Add(BitConverter.ToSingle(bytes, row + layout.X));
            points.Add(BitConverter.ToSingle(bytes, row + layout.Y));
            points.Add(BitConverter.ToSingle(bytes, row + layout.Z));
        }
        return points.ToArray();
    }

    private static bool Qualifies(byte[] bytes, Layout layout, int i, float minLogit)
    {
        int row = layout.DataStart + i * layout.Stride;
        float logit = BitConverter.ToSingle(bytes, row + layout.Opacity);
        return logit >= minLogit && // false for NaN
               IsFinite(BitConverter.ToSingle(bytes, row + layout.X)) &&
               IsFinite(BitConverter.ToSingle(bytes, row + layout.Y)) &&
               IsFinite(BitConverter.ToSingle(bytes, row + layout.Z));
    }

    private static bool IsFinite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

    private struct Layout
    {
        public int DataStart, Count, Stride, X, Y, Z, Opacity, CountLineStart, CountLineEnd;
    }

    private static float Y(byte[] bytes, Layout layout, int i) => BitConverter.ToSingle(bytes, layout.DataStart + i * layout.Stride + layout.Y);

    private static readonly Dictionary<string, int> TypeSizes = new Dictionary<string, int>
    {
        { "char", 1 }, { "uchar", 1 }, { "int8", 1 }, { "uint8", 1 },
        { "short", 2 }, { "ushort", 2 }, { "int16", 2 }, { "uint16", 2 },
        { "int", 4 }, { "uint", 4 }, { "int32", 4 }, { "uint32", 4 }, { "float", 4 }, { "float32", 4 },
        { "double", 8 }, { "float64", 8 },
    };

    private static bool ParseHeader(byte[] bytes, out Layout layout, out string problem)
    {
        layout = new Layout { X = -1, Y = -1, Z = -1, Opacity = -1 };
        problem = null;
        const string end = "end_header\n";
        string head = Encoding.ASCII.GetString(bytes, 0, Math.Min(bytes.Length, 1 << 16));
        int endAt = head.IndexOf(end, StringComparison.Ordinal);
        if (!head.StartsWith("ply\n", StringComparison.Ordinal) || endAt < 0) { problem = "no PLY header (or not '\\n' line ends)"; return false; }
        layout.DataStart = endAt + end.Length;
        bool binaryLittleEndian = false, inVertex = false, vertexSeen = false, yFloat = false, opacityFloat = false;
        int lineStart = 0;
        while (lineStart < endAt)
        {
            int lineEnd = head.IndexOf('\n', lineStart);
            string line = head.Substring(lineStart, lineEnd - lineStart).Trim();
            string[] parts = line.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length > 1 && parts[0] == "format") binaryLittleEndian = parts[1] == "binary_little_endian";
            else if (parts.Length > 0 && parts[0] == "element")
            {
                if (vertexSeen) inVertex = false; // properties of later elements do not matter
                else if (parts.Length < 3 || parts[1] != "vertex" || !int.TryParse(parts[2], out layout.Count)) { problem = "the first element is not 'vertex'"; return false; }
                else
                {
                    inVertex = vertexSeen = true;
                    layout.CountLineStart = lineStart;
                    layout.CountLineEnd = lineEnd;
                }
            }
            else if (parts.Length > 0 && parts[0] == "property" && inVertex)
            {
                if (parts.Length != 3 || !TypeSizes.TryGetValue(parts[1], out int size)) { problem = "unsupported vertex property: " + line; return false; }
                bool isFloat = parts[1] == "float" || parts[1] == "float32";
                if (parts[2] == "x" && isFloat) layout.X = layout.Stride;
                if (parts[2] == "z" && isFloat) layout.Z = layout.Stride;
                if (parts[2] == "y") { layout.Y = layout.Stride; yFloat = isFloat; }
                if (parts[2] == "opacity") { layout.Opacity = layout.Stride; opacityFloat = isFloat; }
                layout.Stride += size;
            }
            lineStart = lineEnd + 1;
        }
        if (!binaryLittleEndian) problem = "not binary little-endian";
        else if (!vertexSeen) problem = "no vertex element";
        else if (layout.Y < 0 || !yFloat) problem = "no float y property";
        else if (layout.Opacity < 0 || !opacityFloat) problem = "no float opacity property";
        return problem == null;
    }
}
