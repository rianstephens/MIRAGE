using System;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of <see cref="SplatPlacement"/> without Unity (Tests/Validate-Projection.ps1; also part of MIRAGE > Validate > Splat person checks):
    ///  1. The person stands at the given distance along the horizontal viewing direction and faces the head, for all directions.
    ///  2. Rays from the head hit the cylinder's front at distance - radius, miss it beside and above, and start-inside rays are ignored.
    ///  3. A ray looking down onto the cylinder hits its top.
    ///  4. The frustum from the corner rays projects those rays to the image corners and the optical axis to the principal point.
    ///  5. A controller ray meets the floor where expected, upward, too far and below-floor rays are rejected, and the yaw faces the head.
    /// </summary>
    public static class SplatPlacementChecks
    {
        public static string Run()
        {
            CheckInFront();
            CheckFloorHit();
            CheckLabelAbove();
            CheckCylinder();
            CheckFrustum();
            CheckGridDistances();
            return "PASS splat placement: floor point in front of the head facing it, controller ray to floor point, label above the head, cylinder stand-in distances, frustum from corner rays, " +
                   "nearest splat centre per grid vertex";
        }

        private static void CheckInFront()
        {
            for (int degrees = 0; degrees < 360; degrees += 15)
            {
                double a = degrees * Math.PI / 180.0;
                float fx = (float)Math.Sin(a) * 0.6f, fz = (float)Math.Cos(a) * 0.6f; // not unit length: the head looks down a little
                Check(SplatPlacement.InFront(1f, -2f, fx, fz, 1.5f, out float x, out float z, out float yaw), $"valid direction {degrees}");
                Check(Near(Math.Sqrt((x - 1f) * (x - 1f) + (z + 2f) * (z + 2f)), 1.5), $"distance at {degrees} deg");
                Check(Near((x - 1f) / 1.5, Math.Sin(a)) && Near((z + 2f) / 1.5, Math.Cos(a)), $"direction at {degrees} deg");
                double y = yaw * Math.PI / 180.0;
                Check(Near(Math.Sin(y), -Math.Sin(a)) && Near(Math.Cos(y), -Math.Cos(a)), $"front faces the head at {degrees} deg (yaw {yaw})");
            }
            Check(!SplatPlacement.InFront(0f, 0f, 0f, 0f, 2f, out float sx, out float sz, out _) && sx == 0f && sz == 2f, "straight down falls back to +z");
        }

        private static void CheckFloorHit()
        {
            // From 1.5 m above the floor (y = 0.2) at 45 deg down along +x: hits 1.3 m ahead
            float d = (float)Math.Sqrt(0.5);
            Check(SplatPlacement.FloorHit(1f, 1.5f, -2f, d, -d, 0f, 0.2f, 8f, out float x, out float z) && Near(x, 2.3) && Near(z, -2.0),
                  $"floor hit {x}, {z}");
            Check(!SplatPlacement.FloorHit(0f, 1.5f, 0f, d, d, 0f, 0f, 8f, out _, out _), "upward ray rejected");
            Check(!SplatPlacement.FloorHit(0f, 1.5f, 0f, 1f, -0.01f, 0f, 0f, 8f, out _, out _), "floor point beyond the limit rejected");
            Check(!SplatPlacement.FloorHit(0f, -0.1f, 0f, 0f, -1f, 0f, 0f, 8f, out _, out _), "ray from below the floor rejected");
            for (int degrees = 0; degrees < 360; degrees += 30)
            {
                double a = degrees * Math.PI / 180.0;
                float yaw = SplatPlacement.FacingYaw(1f, 1f, 1f + (float)Math.Sin(a), 1f + (float)Math.Cos(a));
                double y = yaw * Math.PI / 180.0;
                Check(Near(Math.Sin(y), Math.Sin(a)) && Near(Math.Cos(y), Math.Cos(a)), $"faces the head at {degrees} deg (yaw {yaw})");
            }
        }

        private static void CheckLabelAbove()
        {
            foreach (float distance in new[] { 0.2f, 1f, 2.5f, 6f })
            foreach (float height in new[] { 1.5f, 1.9f })
            {
                float centre = SplatPlacement.LabelAbove(height, distance, 0.176f, 0.15f, out float scale);
                float half = 0.5f * 0.176f * scale;
                Check(Near(centre - half, height + 0.15), $"bottom edge 0.15 m above the head at {distance} m (person {height} m)");
                Check(Near(scale, Math.Max(distance, 0.5)), $"angular size kept at {distance} m");
            }
        }

        private static void CheckGridDistances()
        {
            // Frustum tangents x -1..1, y -0.5..0.5 on a 4 x 2 grid: vertex (x, y) looks along (-1 + 0.5 x, -0.5 + 0.5 y, 1)
            float[] identity = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 };
            float[] points =
            {
                0f, 0f, 2f,        // centre vertex (2, 1) at 2 m
                0.02f, 0.01f, 1.5f, // same vertex, nearer: the nearest point wins
                2f, 0f, 2f,        // right edge vertex (4, 1) at sqrt(8)
                0f, 0f, -1f,       // behind the camera
                5f, 0f, 1f,        // outside the frustum
                0f, 0f, 0.01f,     // nearer than 'near'
            };
            var distances = new float[5 * 3];
            int set = SplatPlacement.GridDistances(points, identity, -1f, 1f, -0.5f, 0.5f, 4, 2, 0.05f, distances);
            Check(set == 2, $"two vertices set, got {set}");
            Check(Near(distances[1 * 5 + 2], Math.Sqrt(0.02 * 0.02 + 0.01 * 0.01 + 1.5 * 1.5)), $"centre vertex takes the nearest point (1.5002 m), got {distances[7]}");
            Check(Near(distances[1 * 5 + 4], Math.Sqrt(8.0)), $"edge vertex at sqrt(8), got {distances[9]}");
            for (int i = 0; i < distances.Length; i++)
                if (i != 7 && i != 9) Check(float.IsPositiveInfinity(distances[i]), $"vertex {i} without a point is +infinity");
            // A camera 1 m behind the origin: the transform adds 1 to z
            float[] shifted = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1 };
            SplatPlacement.GridDistances(new[] { 0f, 0f, 1f }, shifted, -1f, 1f, -0.5f, 0.5f, 4, 2, 0.05f, distances);
            Check(Near(distances[7], 2.0), $"transform applied before projecting, got {distances[7]}");
        }

        private static void CheckCylinder()
        {
            // Person at z = 2 on the floor (y = 0), radius 0.3, 1.8 tall; head at 1.6 m
            float d = SplatPlacement.CylinderDistance(0f, 1.6f, 0f, 0f, 0f, 1f, 0f, 0f, 2f, 0.3f, 1.8f);
            Check(Near(d, 1.7), $"front hit at 1.7 m, got {d}");
            d = SplatPlacement.CylinderDistance(0f, 1.6f, 0f, 0.5f, 0f, (float)Math.Sqrt(0.75), 0f, 0f, 2f, 0.3f, 1.8f);
            Check(float.IsPositiveInfinity(d), "a ray 30 deg to the side misses");
            float up = (float)Math.Sin(20 * Math.PI / 180), forward = (float)Math.Cos(20 * Math.PI / 180);
            d = SplatPlacement.CylinderDistance(0f, 1.6f, 0f, 0f, up, forward, 0f, 0f, 2f, 0.3f, 1.8f);
            Check(float.IsPositiveInfinity(d), "a ray 20 deg up passes above the head");
            d = SplatPlacement.CylinderDistance(0f, 1f, 2f, 0f, 0f, 1f, 0f, 0f, 2f, 0.3f, 1.8f);
            Check(float.IsPositiveInfinity(d), "a ray starting inside is ignored");
            // From 2.5 m height straight above the cylinder's edge region, looking down
            d = SplatPlacement.CylinderDistance(0f, 2.5f, 2.1f, 0f, -1f, 0f, 0f, 0f, 2f, 0.3f, 1.8f);
            Check(Near(d, 0.7), $"top hit at 0.7 m, got {d}");
            // Floor below the cylinder's bottom is not part of it
            d = SplatPlacement.CylinderDistance(0f, 1.6f, 0f, 0f, -0.8f, 0.6f, 0f, 0f, 2f, 0.3f, 1.8f);
            Check(float.IsPositiveInfinity(d), "a ray reaching the floor before the cylinder misses");
        }

        private static void CheckFrustum()
        {
            // Off-axis image: tangents -0.6 .. 0.8 horizontally, -0.5 .. 0.4 vertically
            Check(SplatPlacement.Frustum(-0.6f * 2f, -0.5f * 2f, 2f, 0.8f * 3f, 0.4f * 3f, 3f, out float l, out float r, out float b, out float t),
                "valid frustum");
            Check(Near(l, -0.6) && Near(r, 0.8) && Near(b, -0.5) && Near(t, 0.4), "tangents from the corner rays");
            Check(SplatPlacement.Project(-0.6f, -0.5f, 1f, l, r, b, t, out float u, out float v) && Near(u, 0) && Near(v, 0), "bottom-left corner");
            Check(SplatPlacement.Project(0.8f, 0.4f, 1f, l, r, b, t, out u, out v) && Near(u, 1) && Near(v, 1), "top-right corner");
            Check(SplatPlacement.Project(0f, 0f, 1f, l, r, b, t, out u, out v) && Near(u, 0.6 / 1.4) && Near(v, 0.5 / 0.9), "optical axis");
            Check(!SplatPlacement.Project(0f, 0f, -1f, l, r, b, t, out _, out _), "behind the camera");
            Check(!SplatPlacement.Frustum(0f, 0f, -1f, 1f, 1f, 1f, out _, out _, out _, out _), "backward corner ray");
        }

        private static bool Near(double a, double b) => Math.Abs(a - b) < 1e-4;

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("FAIL splat placement: " + message);
        }
    }
}
