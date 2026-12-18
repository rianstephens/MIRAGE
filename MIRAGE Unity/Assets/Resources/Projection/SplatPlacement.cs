using System;

/// <summary>
/// Geometry of the Gaussian splat person (<see cref="SplatPerson"/>) without Unity types, so it can be checked outside Unity
/// (Tests/Validate-Projection.ps1). Unity axes: y up, z forward, yaw in degrees clockwise seen from above (Quaternion.Euler(0, yaw, 0)).
/// </summary>
public static class SplatPlacement
{
    /// <summary>
    /// Floor point <paramref name="distance"/> in front of the head along its horizontal viewing direction, and the yaw that turns the
    /// person's front (+z) back toward the head. False (and the point straight ahead along +z) when the head looks straight up or down.
    /// </summary>
    public static bool InFront(float headX, float headZ, float forwardX, float forwardZ, float distance,
                               out float x, out float z, out float yawDegrees)
    {
        double length = Math.Sqrt(forwardX * (double)forwardX + forwardZ * (double)forwardZ);
        bool valid = length >= 1e-4;
        double fx = valid ? forwardX / length : 0.0, fz = valid ? forwardZ / length : 1.0;
        x = (float)(headX + fx * distance);
        z = (float)(headZ + fz * distance);
        // Front direction (-fx, -fz) = (sin yaw, cos yaw)
        yawDegrees = (float)(Math.Atan2(-fx, -fz) * 180.0 / Math.PI);
        return valid;
    }

    /// <summary>
    /// Point where a ray from (<paramref name="ox"/>, <paramref name="oy"/>, <paramref name="oz"/>) along (<paramref name="dx"/>,
    /// <paramref name="dy"/>, <paramref name="dz"/>) meets the floor plane y = <paramref name="floorY"/>. False when the ray does not point
    /// down, starts below the floor, or meets the floor further than <paramref name="maxDistance"/> (horizontal) from its origin.
    /// </summary>
    public static bool FloorHit(float ox, float oy, float oz, float dx, float dy, float dz, float floorY, float maxDistance,
                                out float x, out float z)
    {
        x = ox;
        z = oz;
        double height = oy - (double)floorY;
        if (dy >= -1e-4f || height <= 0.0) return false;
        double t = height / -dy;
        double hx = dx * t, hz = dz * t;
        if (hx * hx + hz * hz > maxDistance * (double)maxDistance) return false;
        x = (float)(ox + hx);
        z = (float)(oz + hz);
        return true;
    }

    /// <summary>Yaw (degrees, as <see cref="InFront"/>) that turns the person's front (+z) at (x, z) toward the viewer at (headX, headZ)</summary>
    public static float FacingYaw(float x, float z, float headX, float headZ)
    {
        double fx = headX - (double)x, fz = headZ - (double)z;
        return fx * fx + fz * fz < 1e-8 ? 0f : (float)(Math.Atan2(fx, fz) * 180.0 / Math.PI);
    }

    /// <summary>
    /// Height above the floor (m) of the centre of a label above a standing person, and the label's scale. The scale is the viewer distance
    /// (at least 0.5 m), so the label keeps the angular size it has at 1 m, where it is <paramref name="labelHeightAtOneMeter"/> tall. Its
    /// bottom edge stays <paramref name="margin"/> above the person's top, so it never covers the head.
    /// </summary>
    public static float LabelAbove(float personHeight, float viewerDistance, float labelHeightAtOneMeter, float margin, out float scale)
    {
        scale = Math.Max(viewerDistance, 0.5f);
        return personHeight + margin + 0.5f * labelHeightAtOneMeter * scale;
    }

    /// <summary>
    /// Distance along a unit ray from (<paramref name="ox"/>, <paramref name="oy"/>, <paramref name="oz"/>) to a vertical cylinder standing
    /// on the floor at (<paramref name="cx"/>, <paramref name="floorY"/>, <paramref name="cz"/>), the stand-in for the person's surface.
    /// Side and top are hit; +infinity for a miss or a ray that starts inside the cylinder.
    /// </summary>
    public static float CylinderDistance(float ox, float oy, float oz, float dx, float dy, float dz,
                                         float cx, float floorY, float cz, float radius, float height)
    {
        double px = ox - cx, pz = oz - cz, top = floorY + height;
        double r2 = radius * (double)radius;
        bool insideCircle = px * px + pz * pz <= r2;
        if (insideCircle && oy >= floorY && oy <= top) return float.PositiveInfinity;
        double best = double.PositiveInfinity;

        double a = dx * (double)dx + dz * (double)dz;
        if (a > 1e-12 && !insideCircle)
        {
            double b = 2.0 * (px * dx + pz * dz), c = px * px + pz * pz - r2;
            double discriminant = b * b - 4.0 * a * c;
            if (discriminant >= 0.0)
            {
                double t = (-b - Math.Sqrt(discriminant)) / (2.0 * a);
                double y = oy + t * dy;
                if (t > 0.0 && y >= floorY && y <= top) best = t;
            }
        }
        if (Math.Abs(dy) > 1e-12)
        {
            double t = (top - oy) / dy;
            double hx = px + t * dx, hz = pz + t * dz;
            if (t > 0.0 && hx * hx + hz * hz <= r2) best = Math.Min(best, t);
        }
        return (float)best;
    }

    /// <summary>
    /// Off-axis frustum of a pinhole camera image from the camera-frame rays (z forward) through its bottom-left and top-right corners:
    /// the tangents left, right, bottom and top. False for rays that do not point forward or span no area.
    /// </summary>
    public static bool Frustum(float leftX, float bottomY, float bottomLeftZ, float rightX, float topY, float topRightZ,
                               out float left, out float right, out float bottom, out float top)
    {
        left = right = bottom = top = 0f;
        if (bottomLeftZ <= 1e-6f || topRightZ <= 1e-6f) return false;
        left = leftX / bottomLeftZ;
        bottom = bottomY / bottomLeftZ;
        right = rightX / topRightZ;
        top = topY / topRightZ;
        return right > left && top > bottom;
    }

    /// <summary>
    /// Distance from the camera to the nearest of <paramref name="points"/> at every vertex of a (<paramref name="columns"/> + 1) x
    /// (<paramref name="rows"/> + 1) grid over the frustum (left, right, bottom, top tangents; vertex (x, y) at index y * (columns + 1) + x
    /// is the image point (x / columns, y / rows), bottom left origin). A point counts at the vertex nearest to its image point, so every
    /// grid cell that contains a point has at least one corner set. Vertices without a point get +infinity. <paramref name="points"/> are
    /// x, y, z triplets that the row-major 3x4 matrix <paramref name="toCamera"/> takes to the camera frame (z forward); points nearer than
    /// <paramref name="near"/> are ignored. Returns the number of vertices set.
    /// </summary>
    public static int GridDistances(float[] points, float[] toCamera, float left, float right, float bottom, float top,
                                    int columns, int rows, float near, float[] distances)
    {
        int width = columns + 1, height = rows + 1, set = 0;
        for (int i = 0; i < width * height; i++) distances[i] = float.PositiveInfinity;
        if (right <= left || top <= bottom) return 0;
        float scaleX = columns / (right - left), scaleY = rows / (top - bottom);
        float[] m = toCamera;
        for (int i = 0; i + 2 < points.Length; i += 3)
        {
            float px = points[i], py = points[i + 1], pz = points[i + 2];
            float z = m[8] * px + m[9] * py + m[10] * pz + m[11];
            if (z <= near) continue;
            float x = m[0] * px + m[1] * py + m[2] * pz + m[3];
            float y = m[4] * px + m[5] * py + m[6] * pz + m[7];
            int gx = (int)Math.Floor((x / z - left) * scaleX + 0.5f);
            int gy = (int)Math.Floor((y / z - bottom) * scaleY + 0.5f);
            if (gx < 0 || gx > columns || gy < 0 || gy > rows) continue;
            float distance = (float)Math.Sqrt(x * x + y * y + z * z);
            int index = gy * width + gx;
            if (float.IsPositiveInfinity(distances[index])) set++;
            if (distance < distances[index]) distances[index] = distance;
        }
        return set;
    }

    /// <summary>Image point (0..1, bottom left origin) of a camera-frame direction (z forward) in the frustum, or false behind the camera</summary>
    public static bool Project(float x, float y, float z, float left, float right, float bottom, float top, out float u, out float v)
    {
        u = v = 0f;
        if (z <= 1e-6f) return false;
        u = (x / z - left) / (right - left);
        v = (y / z - bottom) / (top - bottom);
        return true;
    }
}
