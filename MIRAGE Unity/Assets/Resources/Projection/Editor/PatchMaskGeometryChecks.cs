using System;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of <see cref="PatchMaskGeometry"/> without Unity (Tests/Validate-Projection.ps1; also part of MIRAGE > Validate >
    /// DR patch view checks):
    ///  1. The separable distance passes equal a brute-force Euclidean distance on random masks for several margins and fades.
    ///  2. Margin 0 and fade 0 give exactly the changed texels.
    ///  3. A single changed texel with margin 3 and no fade covers a disk (29 texels), not a 7 x 7 square.
    ///  4. The fade is linear in the distance beyond the margin.
    ///  5. The block size keeps the search radius within MaxRadiusTexels.
    ///  6. Stereo layout: the left camera's rows come first and every frame row is sampled inside its eye's UV rectangle.
    ///  7. Stereo bands: the distance equals brute force within each eye's image, and a patch never covers the other eye's image.
    /// </summary>
    public static class PatchMaskGeometryChecks
    {
        public static string Run()
        {
            CheckAgainstBruteForce();
            CheckExact();
            CheckDisk();
            CheckFade();
            CheckBlocks();
            CheckStereoLayout();
            CheckStereoBands();
            return "PASS DR patch mask geometry: separable distance equals brute force, margin 0 is exact, round margin, linear fade, " +
                   "block size bound, stereo layout, stereo bands equal brute force within each eye's image";
        }

        private static void CheckStereoLayout()
        {
            StereoLayout.EyeRect(StereoLayout.BothEyes, true, out float x, out float y, out float w, out float h);
            Check(x == 0f && y == 0f && w == 1f && h == 1f, "both eyes see the whole frame");
            StereoLayout.EyeRect(StereoLayout.RightEye, false, out x, out y, out w, out h);
            Check(y == 0f && h == 1f, "mono shows the whole frame to every eye");
            Check(StereoLayout.Bands(1f) == 1 && StereoLayout.Bands(0.5f) == 2, "bands from the eye rectangle height");
            foreach (int eyeHeight in new[] { 1, 7, 360, 480, 720 })
            {
                int frameHeight = StereoLayout.FrameHeight(eyeHeight, true);
                Check(StereoLayout.EyeHeight(frameHeight, true) == eyeHeight && StereoLayout.FrameHeight(eyeHeight, false) == eyeHeight,
                    $"frame and eye height round trip ({eyeHeight})");
                // Row y of the frame is sampled at v = (y + 0.5) / rows (StereoCompose.compute); it must lie in the rectangle of its band's eye
                for (int row = 0; row < frameHeight; row++)
                {
                    int eye = StereoLayout.Band(row, frameHeight, 2);
                    StereoLayout.EyeRect(eye, true, out _, out y, out _, out h);
                    float v = (row + 0.5f) / frameHeight;
                    Check(v > y && v < y + h, $"row {row} of {frameHeight} (band {eye}) lies outside its eye's UV rectangle");
                    Check(eye == (row < eyeHeight ? StereoLayout.LeftEye : StereoLayout.RightEye), $"row {row}: left camera rows come first");
                }
            }
        }

        private static void CheckStereoBands()
        {
            const int width = 21, height = 18, bands = 2;
            var random = new Random(5);
            var changed = new float[width * height];
            for (int i = 0; i < changed.Length; i++) changed[i] = random.NextDouble() < 0.06 ? 1f : 0f;
            changed[8 * width + 10] = 1f; // last row of the left image, next to the right image
            foreach (var (margin, feather) in new[] { (0f, 0f), (2f, 1f), (3.5f, 2.5f) })
            {
                var fast = new float[changed.Length];
                PatchMaskGeometry.Coverage(changed, width, height, margin, feather, fast, bands);
                for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    int band = StereoLayout.Band(y, height, bands);
                    double best = double.MaxValue;
                    for (int j = 0; j < height; j++)
                    for (int i = 0; i < width; i++)
                        if (StereoLayout.Band(j, height, bands) == band && changed[j * width + i] > 0.5f)
                            best = Math.Min(best, Math.Sqrt((i - x) * (i - x) + (j - y) * (j - y)));
                    float expected = best == double.MaxValue ? 0f : PatchMaskGeometry.Ramp((float)best, margin, feather);
                    Check(Math.Abs(fast[y * width + x] - expected) < 1e-5f,
                        $"stereo margin {margin}, fade {feather}, texel ({x}, {y}): separable {fast[y * width + x]}, brute force {expected}");
                }
            }
            var single = new float[width * height];
            single[8 * width + 10] = 1f;
            var result = new float[single.Length];
            PatchMaskGeometry.Coverage(single, width, height, 3f, 0f, result, bands);
            Check(result[7 * width + 10] == 1f && result[9 * width + 10] == 0f, "a change in the left image does not cover the right image");
        }

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("FAIL DR patch mask geometry: " + message);
        }

        private static void CheckAgainstBruteForce()
        {
            const int width = 37, height = 23;
            var random = new Random(11);
            var settings = new[] { (0f, 0f), (0.4f, 0f), (2f, 0f), (1.5f, 2.5f), (0f, 3f), (4.25f, 1.75f) };
            for (int trial = 0; trial < 8; trial++)
            {
                var changed = new float[width * height];
                double density = trial == 0 ? 0.0 : 0.01 + 0.02 * trial;
                for (int i = 0; i < changed.Length; i++) changed[i] = random.NextDouble() < density ? 1f : 0f;
                foreach (var (margin, feather) in settings)
                {
                    var fast = new float[changed.Length];
                    PatchMaskGeometry.Coverage(changed, width, height, margin, feather, fast);
                    for (int y = 0; y < height; y++)
                    for (int x = 0; x < width; x++)
                    {
                        double best = double.MaxValue;
                        for (int j = 0; j < height; j++)
                        for (int i = 0; i < width; i++)
                            if (changed[j * width + i] > 0.5f) best = Math.Min(best, Math.Sqrt((i - x) * (i - x) + (j - y) * (j - y)));
                        float expected = best == double.MaxValue ? 0f : PatchMaskGeometry.Ramp((float)best, margin, feather);
                        float got = fast[y * width + x];
                        Check(Math.Abs(got - expected) < 1e-5f,
                            $"trial {trial}, margin {margin}, fade {feather}, texel ({x}, {y}): separable {got}, brute force {expected}");
                    }
                }
            }
        }

        private static void CheckExact()
        {
            const int width = 9, height = 7;
            var changed = new float[width * height];
            changed[2 * width + 3] = changed[2 * width + 4] = changed[5 * width + 7] = 1f;
            var result = new float[changed.Length];
            PatchMaskGeometry.Coverage(changed, width, height, 0f, 0f, result);
            for (int i = 0; i < changed.Length; i++) Check(result[i] == changed[i], $"margin 0 and fade 0 differ from the changed texels at {i}");
        }

        private static void CheckDisk()
        {
            const int size = 15, centre = 7;
            var changed = new float[size * size];
            changed[centre * size + centre] = 1f;
            var result = new float[changed.Length];
            PatchMaskGeometry.Coverage(changed, size, size, 3f, 0f, result);
            int covered = 0;
            foreach (float value in result) if (value > 0.5f) covered++;
            Check(covered == 29, $"margin 3 around one texel covers {covered} texels (disk of radius 3: 29; square: 49)");
            Check(result[(centre + 2) * size + centre + 2] == 1f && result[(centre + 3) * size + centre + 3] == 0f,
                "diagonal (2, 2) is inside and (3, 3) outside a margin of 3");
        }

        private static void CheckFade()
        {
            const int width = 12, height = 1;
            var changed = new float[width * height];
            changed[0] = 1f;
            var result = new float[changed.Length];
            PatchMaskGeometry.Coverage(changed, width, height, 2f, 4f, result);
            var expected = new[] { 1f, 1f, 1f, 0.75f, 0.5f, 0.25f, 0f, 0f };
            for (int x = 0; x < expected.Length; x++)
                Check(Math.Abs(result[x] - expected[x]) < 1e-6f, $"fade at distance {x} is {result[x]}, expected {expected[x]}");
        }

        private static void CheckBlocks()
        {
            Check(PatchMaskGeometry.BlockPixels(1, 0f) == 1 && PatchMaskGeometry.BlockPixels(4, 10f) == 4, "minimum block is kept");
            Check(PatchMaskGeometry.BlockPixels(1, 64f) == 1 && PatchMaskGeometry.BlockPixels(1, 65f) == 2, "block grows past 64 texels");
            Check(PatchMaskGeometry.BlockPixels(1, 1e6f) == PatchMaskGeometry.MaxBlockPixels, "block is capped");
            for (float radius = 0f; radius < 1000f; radius += 7.3f)
            {
                int block = PatchMaskGeometry.BlockPixels(1, radius);
                Check(PatchMaskGeometry.RadiusTexels(radius / block, 0f) <= PatchMaskGeometry.MaxRadiusTexels,
                    $"radius {radius} px with block {block} exceeds {PatchMaskGeometry.MaxRadiusTexels} texels");
            }
            Check(PatchMaskGeometry.RadiusTexels(0f, 0f) == 0 && PatchMaskGeometry.RadiusTexels(1.2f, 0.5f) == 2, "radius rounds up");
        }
    }
}
