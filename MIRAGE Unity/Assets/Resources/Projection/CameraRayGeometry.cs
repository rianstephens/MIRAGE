using System;
using System.Collections.Generic;

/// <summary>
/// Geometry of the camera-ray projection (<see cref="VideoProjectionSurface.ConfigureCameraRays"/>) without Unity types, so it can
/// be checked outside Unity (Tests/Validate-Projection.ps1, MIRAGE > Validate > DR patch alignment checks).
///
/// The projection mesh is a grid of (Columns + 1) x (Rows + 1) vertices, row-major from the bottom left of the image. Vertex i lies
/// on the camera ray through its image point, at the distance where that ray met the real surroundings when the frame was
/// captured. Every eye then sees each image pixel where the camera saw it, as Meta's passthrough does.
/// </summary>
public static class CameraRayGeometry
{
    /// <summary>Grid rows for a number of columns and an image aspect ratio (width / height), at least 1</summary>
    public static int Rows(int columns, float aspect) => Math.Max(1, (int)Math.Round(columns / Math.Max(0.01f, aspect)));

    /// <summary>Image point (0..1, bottom left origin) of grid vertex (x, y)</summary>
    public static void VertexUv(int x, int y, int columns, int rows, out float u, out float v)
    {
        u = x / (float)columns;
        v = y / (float)rows;
    }

    /// <summary>
    /// Viewport point of the full camera image (MRUK PassthroughCameraAccess viewport, bottom left origin) for a point of the frame
    /// MIRAGE processes, which is the centre crop <paramref name="cropX"/> x <paramref name="cropY"/> of the camera image.
    /// </summary>
    public static void CropToViewport(float u, float v, float cropX, float cropY, out float viewportX, out float viewportY)
    {
        viewportX = (1f - cropX) * 0.5f + u * cropX;
        viewportY = (1f - cropY) * 0.5f + v * cropY;
    }

    /// <summary>Triangle indices of the grid (two triangles per cell)</summary>
    public static int[] Triangles(int columns, int rows)
    {
        var triangles = new int[columns * rows * 6];
        int t = 0;
        for (int y = 0; y < rows; y++)
        for (int x = 0; x < columns; x++)
        {
            int current = y * (columns + 1) + x, above = current + columns + 1;
            triangles[t++] = current; triangles[t++] = above; triangles[t++] = current + 1;
            triangles[t++] = above; triangles[t++] = above + 1; triangles[t++] = current + 1;
        }
        return triangles;
    }

    /// <summary>
    /// Gives every vertex without a measured distance (<paramref name="valid"/> false) the distance of the nearest measured vertex
    /// (4-neighbour steps), or <paramref name="fallback"/> if no vertex was measured. Returns the number of measured vertices.
    /// </summary>
    public static int FillHoles(float[] distances, bool[] valid, int columns, int rows, float fallback)
    {
        int width = columns + 1, count = width * (rows + 1);
        if (distances.Length < count || valid.Length < count) throw new ArgumentException("Arrays smaller than the grid.");
        var done = new bool[count];
        var queue = new Queue<int>();
        for (int i = 0; i < count; i++)
        {
            if (!valid[i] || !(distances[i] > 0f) || float.IsInfinity(distances[i])) continue;
            done[i] = true;
            queue.Enqueue(i);
        }
        int measured = queue.Count;
        if (measured == 0)
        {
            for (int i = 0; i < count; i++) distances[i] = fallback;
            return 0;
        }
        while (queue.Count > 0)
        {
            int i = queue.Dequeue(), x = i % width;
            if (x > 0) Spread(i, i - 1);
            if (x < columns) Spread(i, i + 1);
            if (i >= width) Spread(i, i - width);
            if (i + width < count) Spread(i, i + width);
        }
        return measured;

        void Spread(int from, int to)
        {
            if (done[to]) return;
            done[to] = true;
            distances[to] = distances[from];
            queue.Enqueue(to);
        }
    }

    /// <summary>Relative step between neighbouring distances that counts as a depth edge in <see cref="DilateNear"/></summary>
    public const float DefaultEdgeRatio = 0.1f;

    /// <summary>
    /// At depth edges, moves the far vertices next to a near surface to the near distance: a vertex takes the nearest distance of
    /// its 3 x 3 neighbourhood if that is more than <paramref name="edgeRatio"/> nearer than its own. A near surface (an arm in front
    /// of a wall) then keeps its distance up to the outer vertices of its edge cells, so all of its pixels lie at its own distance;
    /// the stretch between near and far lies on the far side of the edge, in the margin of a DR patch. Smooth surfaces (neighbours
    /// within the ratio) keep their measured distances.
    /// </summary>
    public static void DilateNear(float[] source, float[] target, int columns, int rows, float edgeRatio = DefaultEdgeRatio)
    {
        int width = columns + 1, height = rows + 1;
        if (ReferenceEquals(source, target)) throw new ArgumentException("Source and target must differ.");
        for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++)
        {
            float own = source[y * width + x], nearest = own;
            for (int dy = Math.Max(0, y - 1); dy <= Math.Min(height - 1, y + 1); dy++)
            for (int dx = Math.Max(0, x - 1); dx <= Math.Min(width - 1, x + 1); dx++)
                nearest = Math.Min(nearest, source[dy * width + dx]);
            target[y * width + x] = nearest < own * (1f - edgeRatio) ? nearest : own;
        }
    }

    /// <summary>Angle in degrees between two directions (not necessarily normalised)</summary>
    public static double AngleDegrees(double ax, double ay, double az, double bx, double by, double bz)
    {
        double dot = ax * bx + ay * by + az * bz;
        double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
        return Math.Atan2(Math.Sqrt(cx * cx + cy * cy + cz * cz), dot) * 180.0 / Math.PI;
    }
}
