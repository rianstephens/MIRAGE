using System;

/// <summary>
/// Coverage of the DR patch mask without Unity types (CPU reference of PassthroughPatchMask.compute, checked by
/// Tests/Validate-Projection.ps1 and MIRAGE > Validate > DR patch view checks).
///
/// A mask texel is covered by its Euclidean distance d (in texels, between texel centres) to the nearest changed texel:
/// 1 up to the margin, then a linear fade to 0 over the feather width (<see cref="Ramp"/>). The distance is computed in two
/// separable passes, exact up to <see cref="RadiusTexels"/>: per column the distance to the nearest changed texel within the
/// radius (radius + 1 if none), then per row the minimum of dx^2 + column distance^2. The patch follows the outline of the
/// changed pixels at a constant distance; margin 0 and feather 0 cover exactly the changed texels. In a stereo frame the rows form
/// one band per eye image (<see cref="StereoLayout"/>); the distance is measured within a band, so a patch never spreads into the
/// other eye's image.
/// </summary>
public static class PatchMaskGeometry
{
    /// <summary>Largest search radius of the mask passes; larger margins use larger mask blocks (<see cref="BlockPixels"/>)</summary>
    public const int MaxRadiusTexels = 64;
    public const int MaxBlockPixels = 16;

    /// <summary>Search radius (texels) that finds every texel the margin and feather cover</summary>
    public static int RadiusTexels(float marginTexels, float featherTexels) =>
        (int)Math.Ceiling(Math.Max(0f, marginTexels) + Math.Max(0f, featherTexels));

    /// <summary>
    /// Mask block size (frame pixels per mask texel and axis): at least <paramref name="minimumBlock"/>, and large enough that
    /// margin + feather (<paramref name="radiusPixels"/>, in frame pixels) stay within <see cref="MaxRadiusTexels"/>.
    /// </summary>
    public static int BlockPixels(int minimumBlock, float radiusPixels)
    {
        int needed = (int)Math.Ceiling(Math.Max(0f, radiusPixels) / MaxRadiusTexels);
        return Math.Min(MaxBlockPixels, Math.Max(1, Math.Max(minimumBlock, needed)));
    }

    /// <summary>Coverage at distance <paramref name="distance"/> from the nearest changed texel</summary>
    public static float Ramp(float distance, float marginTexels, float featherTexels)
    {
        if (distance <= marginTexels) return 1f;
        if (featherTexels <= 0f) return 0f;
        return Math.Max(0f, Math.Min(1f, 1f - (distance - marginTexels) / featherTexels));
    }

    /// <summary>
    /// Mask coverage of <paramref name="changed"/> (row-major, &gt; 0.5 = changed) into <paramref name="result"/>, with the same
    /// passes as the GPU (column distance within the row's band, then row distance and ramp).
    /// </summary>
    public static void Coverage(float[] changed, int width, int height, float marginTexels, float featherTexels, float[] result, int bands = 1)
    {
        int count = width * height;
        if (changed.Length < count || result.Length < count) throw new ArgumentException("Arrays smaller than the mask.");
        if (ReferenceEquals(changed, result)) throw new ArgumentException("Input and result must differ.");
        int radius = RadiusTexels(marginTexels, featherTexels);
        var column = new float[count];
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            float best = radius + 1;
            int band = StereoLayout.Band(y, height, bands);
            for (int k = -radius; k <= radius; k++)
            {
                int sy = y + k;
                if (sy >= 0 && sy < height && StereoLayout.Band(sy, height, bands) == band && changed[sy * width + x] > 0.5f)
                    best = Math.Min(best, Math.Abs(k));
            }
            column[y * width + x] = best;
        }
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            float best = float.MaxValue;
            for (int k = -radius; k <= radius; k++)
            {
                int sx = x + k;
                if (sx < 0 || sx >= width) continue;
                float g = column[y * width + sx];
                best = Math.Min(best, k * k + g * g);
            }
            result[y * width + x] = Ramp((float)Math.Sqrt(best), marginTexels, featherTexels);
        }
    }
}
