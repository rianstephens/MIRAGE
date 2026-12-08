using System;
using System.IO;
using System.Text;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of <see cref="SplatPlyPrepare"/> without Unity (Tests/Validate-Projection.ps1; also part of MIRAGE > Validate > Splat person checks):
    ///  1. +/-infinite opacity logits become +/-LogitLimit; finite logits, other properties and the rest of the header stay byte-identical.
    ///  2. The floor crop removes the vertices lower than the crop height above the lowest vertex, along +y or -y, updates the vertex count
    ///     and keeps the data of later elements.
    ///  3. A file that needs no change is not copied; ASCII files and files without opacity are reported as not handled.
    /// </summary>
    public static class SplatPlyPrepareChecks
    {
        private const string Header = "ply\nformat binary_little_endian 1.0\ncomment test\nelement vertex {0}\nproperty float x\nproperty uchar tag\n" +
                                      "property float y\nproperty float opacity\nproperty double w\nelement face 1\nproperty uchar n\nend_header\n";

        public static string Run()
        {
            string folder = Path.Combine(Path.GetTempPath(), "mirage-splat-ply-checks-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(folder);
            try
            {
                // y down (file -y is up): heights above the lowest vertex (y = 0.9) are 0.9 - y
                float[] ys = { 0.9f, 0.88f, 0.5f, -0.9f };
                float[] logits = { float.PositiveInfinity, 1.5f, float.NegativeInfinity, 0.25f };
                string source = Write(folder, "a.ply", ys, logits);

                string target = Path.Combine(folder, "cache", "a.ply");
                var result = SplatPlyPrepare.Prepare(source, target, -1, 0f);
                Check(result.Problem == null && result.Written && result.Count == 4 && result.InfiniteOpacity == 2 && result.Cropped == 0, "infinity: " + Describe(result));
                Check(Equal(File.ReadAllBytes(target), Ply(ys, new[] { SplatPlyPrepare.LogitLimit, 1.5f, -SplatPlyPrepare.LogitLimit, 0.25f }, new[] { 0, 1, 2, 3 })),
                      "infinity: copy differs from the expected bytes");

                string cropped = Path.Combine(folder, "cache", "a-crop.ply");
                result = SplatPlyPrepare.Prepare(source, cropped, -1, 0.05f);
                Check(result.Written && result.Cropped == 2 && result.InfiniteOpacity == 2, "crop down: " + Describe(result));
                Check(Equal(File.ReadAllBytes(cropped), Ply(ys, new[] { SplatPlyPrepare.LogitLimit, 1.5f, -SplatPlyPrepare.LogitLimit, 0.25f }, new[] { 2, 3 })),
                      "crop down: copy differs from the expected bytes (vertex count, kept rows, face data)");

                string up = Write(folder, "b.ply", ys, new[] { 0f, 2f, -3f, 1f });
                string upTarget = Path.Combine(folder, "cache", "b.ply");
                result = SplatPlyPrepare.Prepare(up, upTarget, +1, 0.05f);
                Check(result.Written && result.Cropped == 1 && result.InfiniteOpacity == 0, "crop up: " + Describe(result));
                Check(Equal(File.ReadAllBytes(upTarget), Ply(ys, new[] { 0f, 2f, -3f, 1f }, new[] { 0, 1, 2 })), "crop up: copy differs from the expected bytes");

                string cleanTarget = Path.Combine(folder, "cache", "b-clean.ply");
                result = SplatPlyPrepare.Prepare(up, cleanTarget, +1, 0f);
                Check(!result.Written && result.Problem == null && !File.Exists(cleanTarget), "a file that needs no change was copied");

                string ascii = Path.Combine(folder, "c.ply");
                File.WriteAllText(ascii, "ply\nformat ascii 1.0\nelement vertex 1\nproperty float y\nproperty float opacity\nend_header\n0 inf\n");
                result = SplatPlyPrepare.Prepare(ascii, Path.Combine(folder, "cache", "c.ply"), -1, 0f);
                Check(!result.Written && result.Problem != null, "ASCII file accepted");

                string noOpacity = Path.Combine(folder, "d.ply");
                File.WriteAllText(noOpacity, "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float y\nend_header\n0000");
                result = SplatPlyPrepare.Prepare(noOpacity, Path.Combine(folder, "cache", "d.ply"), -1, 0f);
                Check(!result.Written && result.Problem != null, "file without opacity accepted");
                CheckSamplePositions(folder);
            }
            finally { Directory.Delete(folder, true); }
            return "PASS splat PLY prepare: infinite opacity logits clamped, floor crop along +y and -y, everything else byte-identical, unsupported layouts reported, " +
                   "splat centres sampled by opacity at an even stride";
        }

        private static void CheckSamplePositions(string folder)
        {
            // The layout of Write has no z: not handled
            string noZ = Write(folder, "e.ply", new[] { 0f, 0f, 0f, 0f }, new[] { 1f, 1f, 1f, 1f });
            Check(SplatPlyPrepare.SamplePositions(noZ, 10, 0.5f, out string problem) == null && problem != null, "file without z accepted");

            // x, y, z, opacity; opacity >= 0.5 means logit >= 0: rows 0 (+inf), 1 (1.5), 3 (0.25) qualify, 2 (-inf), 4 (-1), 5 (NaN) do not
            float[] logits = { float.PositiveInfinity, 1.5f, float.NegativeInfinity, 0.25f, -1f, float.NaN };
            string path = Path.Combine(folder, "f.ply");
            using (var stream = new MemoryStream())
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(Encoding.ASCII.GetBytes("ply\nformat binary_little_endian 1.0\nelement vertex 6\nproperty float x\nproperty float y\n" +
                                                     "property float z\nproperty uchar tag\nproperty float opacity\nend_header\n"));
                for (int i = 0; i < logits.Length; i++)
                {
                    writer.Write((float)i);
                    writer.Write(10f + i);
                    writer.Write(-1f * i);
                    writer.Write((byte)i);
                    writer.Write(logits[i]);
                }
                writer.Flush();
                File.WriteAllBytes(path, stream.ToArray());
            }
            var all = SplatPlyPrepare.SamplePositions(path, 10, 0.5f, out problem);
            Check(problem == null && all != null && all.Length == 9 && all[0] == 0f && all[3] == 1f && all[6] == 3f && all[7] == 13f && all[8] == -3f,
                  "sample: the three opaque splats in order with x, y, z");
            var strided = SplatPlyPrepare.SamplePositions(path, 2, 0.5f, out problem);
            Check(strided != null && strided.Length == 6 && strided[0] == 0f && strided[3] == 3f, "sample: stride 2 over the opaque splats keeps rows 0 and 3");
        }

        private static string Write(string folder, string name, float[] ys, float[] logits)
        {
            string path = Path.Combine(folder, name);
            File.WriteAllBytes(path, Ply(ys, logits, new[] { 0, 1, 2, 3 }));
            return path;
        }

        /// <summary>PLY with the vertices <paramref name="rows"/> of (ys, logits) and one face element after them</summary>
        private static byte[] Ply(float[] ys, float[] logits, int[] rows)
        {
            using (var stream = new MemoryStream())
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(Encoding.ASCII.GetBytes(string.Format(Header, rows.Length)));
                foreach (int i in rows)
                {
                    writer.Write(0.25f * i);
                    writer.Write((byte)(7 + i));
                    writer.Write(ys[i]);
                    writer.Write(logits[i]);
                    writer.Write(-1.0 * i);
                }
                writer.Write((byte)42);
                writer.Flush();
                return stream.ToArray();
            }
        }

        private static string Describe(SplatPlyPrepare.Result r) =>
            $"count {r.Count}, infinite {r.InfiniteOpacity}, cropped {r.Cropped}, written {r.Written}, problem {r.Problem ?? "none"}";

        private static bool Equal(byte[] a, byte[] b)
        {
            if (a.Length != b.Length) return false;
            for (int i = 0; i < a.Length; i++) if (a[i] != b[i]) return false;
            return true;
        }

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("FAIL splat PLY prepare: " + message);
        }
    }
}
