using System;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of the camera-ray projection (<see cref="CameraRayGeometry"/>) without Unity types: grid size and triangles, the crop
    /// mapping, hole filling, near dilation, and the registration of a near surface (an arm in front of a wall) for both eyes.
    /// The synthetic camera uses the pinhole model of MRUK PassthroughCameraAccess.ViewportPointToRay (focal length, principal point,
    /// sensor crop). Runs in Unity (MIRAGE > Validate > DR patch alignment checks) and outside Unity (Tests/Validate-Projection.ps1).
    /// </summary>
    public static class PatchAlignmentChecks
    {
        // Synthetic camera: 1280 x 1280 sensor delivering 1280 x 960, cropped by MIRAGE to 16:9; principal point off centre
        private const double FocalX = 870, FocalY = 870, PrincipalX = 652, PrincipalY = 628, SensorX = 1280, SensorY = 1280;
        private const double DeliveredX = 1280, DeliveredY = 960;
        private const float CropX = 1f, CropY = 0.75f;
        private const int Columns = 32;
        // Arm: plane in front of the camera, slightly slanted, left of x = 0.05 m; wall behind it
        private const double ArmDistance = 0.45, ArmSlant = 0.1, ArmEdgeX = 0.05, WallDistance = 2.5, FixedDistance = 2.0;
        // Eyes relative to the camera (m): the camera is close to the left eye, the right eye is one interpupillary distance away
        private static readonly double[][] Eyes = { new[] { -0.010, 0.020, -0.060 }, new[] { 0.054, 0.020, -0.060 } };

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("FAIL: " + message);
        }

        public static string Run()
        {
            CheckGrid();
            CheckFillHoles();
            CheckDilateNear();
            string registration = CheckRegistration();
            return "PASS DR patch alignment: grid, crop, hole filling and near dilation; " + registration;
        }

        private static void CheckGrid()
        {
            Check(CameraRayGeometry.Rows(32, 16f / 9f) == 18 && CameraRayGeometry.Rows(32, 4f / 3f) == 24 && CameraRayGeometry.Rows(4, 100f) == 1,
                "rows follow the aspect ratio");
            CameraRayGeometry.CropToViewport(0.5f, 0.5f, 1f, 0.75f, out float cx, out float cy);
            CameraRayGeometry.CropToViewport(0f, 0f, 1f, 0.75f, out float lx, out float ly);
            CameraRayGeometry.CropToViewport(1f, 1f, 1f, 0.75f, out float hx, out float hy);
            Check(Near(cx, 0.5) && Near(cy, 0.5) && Near(lx, 0) && Near(ly, 0.125) && Near(hx, 1) && Near(hy, 0.875),
                "a centre crop maps the frame to the middle of the camera viewport");
            var triangles = CameraRayGeometry.Triangles(3, 2);
            Check(triangles.Length == 36, "two triangles per cell");
            for (int cell = 0; cell < 6; cell++)
            {
                int x = cell % 3, y = cell / 3, corner = y * 4 + x;
                var used = new System.Collections.Generic.HashSet<int>();
                for (int k = 0; k < 6; k++) used.Add(triangles[cell * 6 + k]);
                Check(used.SetEquals(new[] { corner, corner + 1, corner + 4, corner + 5 }), "cell " + cell + " covers its four corners");
            }
        }

        private static void CheckFillHoles()
        {
            // 4 x 3 cells = 5 x 4 vertices
            var single = new float[20];
            var valid = new bool[20];
            single[0] = 1.5f; valid[0] = true;
            Check(CameraRayGeometry.FillHoles(single, valid, 4, 3, 9f) == 1 && Array.TrueForAll(single, d => d == 1.5f),
                "one measured vertex fills the grid");
            var none = new float[20];
            Check(CameraRayGeometry.FillHoles(none, new bool[20], 4, 3, 2f) == 0 && Array.TrueForAll(none, d => d == 2f),
                "no measured vertex gives the fallback");
            var sides = new float[20];
            var measured = new bool[20];
            for (int y = 0; y < 4; y++)
            {
                sides[y * 5] = 1f; measured[y * 5] = true;
                sides[y * 5 + 4] = 3f; measured[y * 5 + 4] = true;
            }
            sides[5] = float.NaN; // measured but unusable
            CameraRayGeometry.FillHoles(sides, measured, 4, 3, 9f);
            for (int y = 0; y < 4; y++)
                Check(sides[y * 5] == 1f && sides[y * 5 + 1] == 1f && sides[y * 5 + 3] == 3f && sides[y * 5 + 4] == 3f,
                    "holes take the nearest measured distance (row " + y + ")");
        }

        private static void CheckDilateNear()
        {
            var source = new float[25];
            for (int i = 0; i < 25; i++) source[i] = 3f;
            source[12] = 1f;
            var target = new float[25];
            CameraRayGeometry.DilateNear(source, target, 4, 4);
            for (int y = 0; y < 5; y++)
            for (int x = 0; x < 5; x++)
            {
                bool inside = Math.Abs(x - 2) <= 1 && Math.Abs(y - 2) <= 1;
                Check(target[y * 5 + x] == (inside ? 1f : 3f), "near distance spreads one vertex (" + x + ", " + y + ")");
            }
            Check(source[11] == 3f, "the source is not changed");
            var smooth = new float[25];
            for (int i = 0; i < 25; i++) smooth[i] = 1f + 0.02f * (i % 5);
            CameraRayGeometry.DilateNear(smooth, target, 4, 4);
            for (int i = 0; i < 25; i++) Check(target[i] == smooth[i], "a smooth surface keeps its distances (" + i + ")");
            bool threw = false;
            try { CameraRayGeometry.DilateNear(source, source, 4, 4); }
            catch (ArgumentException) { threw = true; }
            Check(threw, "in-place dilation is rejected");
        }

        /// <summary>
        /// Projects a synthetic arm in front of a wall with the camera-ray mesh and measures, for points inside the arm, the angle
        /// between where each eye sees the mesh point that shows the pixel and where it sees the real point.
        /// </summary>
        private static string CheckRegistration()
        {
            int rows = CameraRayGeometry.Rows(Columns, (float)(DeliveredX * CropX / (DeliveredY * CropY)));
            int width = Columns + 1, count = width * (rows + 1);
            var rays = new double[count][];
            var raw = new float[count];
            var hit = new bool[count];
            var armVertex = new bool[count];
            for (int y = 0; y <= rows; y++)
            for (int x = 0; x <= Columns; x++)
            {
                int i = y * width + x;
                CameraRayGeometry.VertexUv(x, y, Columns, rows, out float u, out float v);
                rays[i] = Ray(u, v);
                raw[i] = (float)Raycast(rays[i], out armVertex[i]);
                hit[i] = armVertex[i] || i % 7 != 3; // some rays on the wall find no surface; their distance comes from neighbours
            }
            var distances = new float[count];
            CameraRayGeometry.FillHoles(raw, hit, Columns, rows, (float)FixedDistance);
            CameraRayGeometry.DilateNear(raw, distances, Columns, rows);
            var triangles = CameraRayGeometry.Triangles(Columns, rows);
            Check(triangles.Length == Columns * rows * 6, "grid triangles");

            var depthError = new double[2];
            var fixedError = new double[2];
            int samples = 0;
            var random = new Random(7);
            for (int n = 0; n < 4000; n++)
            {
                double u = random.NextDouble(), v = random.NextDouble();
                int cx = Math.Min(Columns - 1, (int)(u * Columns)), cy = Math.Min(rows - 1, (int)(v * rows));
                if (!Interior(armVertex, cx, cy, width, rows)) continue;
                var ray = Ray(u, v);
                double t = Raycast(ray, out bool onArm);
                if (!onArm) continue;
                samples++;
                var real = Scale(ray, t);
                var withDepth = MeshPoint(rays, distances, u, v, cx, cy, width, rows, null);
                var atFixed = MeshPoint(rays, null, u, v, cx, cy, width, rows, FixedDistance);
                for (int e = 0; e < 2; e++)
                {
                    depthError[e] = Math.Max(depthError[e], Angle(Eyes[e], withDepth, real));
                    fixedError[e] = Math.Max(fixedError[e], Angle(Eyes[e], atFixed, real));
                }
            }
            Check(samples > 200, "enough arm samples (" + samples + ")");
            Check(depthError[0] < 0.05 && depthError[1] < 0.05,
                $"depth-placed arm lines up for both eyes (max {depthError[0]:0.000} / {depthError[1]:0.000} deg)");
            Check(fixedError[1] > 1.0, $"the check is sensitive: a fixed {FixedDistance} m surface misplaces the arm ({fixedError[1]:0.00} deg)");
            return $"arm at {ArmDistance} m, {samples} points: max error left/right eye {depthError[0]:0.000}/{depthError[1]:0.000} deg " +
                   $"with depth, {fixedError[0]:0.00}/{fixedError[1]:0.00} deg on a fixed {FixedDistance} m surface";
        }

        /// <summary>Camera-space ray (z forward, y up) of a frame point, as MRUK ViewportPointToLocalRay with MIRAGE's crop</summary>
        private static double[] Ray(double u, double v)
        {
            CameraRayGeometry.CropToViewport((float)u, (float)v, CropX, CropY, out float viewportX, out float viewportY);
            double scale = Math.Max(DeliveredX / SensorX, DeliveredY / SensorY);
            double regionWidth = DeliveredX / scale, regionHeight = DeliveredY / scale;
            double sensorX = (SensorX - regionWidth) * 0.5 + regionWidth * viewportX;
            double sensorY = (SensorY - regionHeight) * 0.5 + regionHeight * viewportY;
            var ray = new[] { (sensorX - PrincipalX) / FocalX, (sensorY - PrincipalY) / FocalY, 1.0 };
            double length = Math.Sqrt(ray[0] * ray[0] + ray[1] * ray[1] + 1.0);
            return new[] { ray[0] / length, ray[1] / length, ray[2] / length };
        }

        /// <summary>Distance along a unit ray from the camera to the arm (z = ArmDistance + ArmSlant x, x &lt; ArmEdgeX) or the wall</summary>
        private static double Raycast(double[] ray, out bool onArm)
        {
            double t = ArmDistance / (ray[2] - ArmSlant * ray[0]);
            onArm = t > 0 && t * ray[0] < ArmEdgeX;
            return onArm ? t : WallDistance / ray[2];
        }

        /// <summary>True if the cell and the cells around it have only arm vertices (away from the arm's edge)</summary>
        private static bool Interior(bool[] armVertex, int cx, int cy, int width, int rows)
        {
            for (int y = Math.Max(0, cy - 1); y <= Math.Min(rows, cy + 2); y++)
            for (int x = Math.Max(0, cx - 1); x <= Math.Min(width - 1, cx + 2); x++)
                if (!armVertex[y * width + x]) return false;
            return true;
        }

        /// <summary>3D point of the mesh that shows frame point (u, v): the triangle of the cell, interpolated linearly in UV</summary>
        private static double[] MeshPoint(double[][] rays, float[] distances, double u, double v, int cx, int cy, int width, int rows, double? fixedDistance)
        {
            double fu = u * Columns - cx, fv = v * rows - cy;
            int current = cy * width + cx, above = current + width;
            int a, b, c;
            double wa, wb, wc;
            // Triangles (current, above, current + 1) and (above, above + 1, current + 1), split along current + 1 .. above
            if (fu + fv <= 1) { a = current; b = above; c = current + 1; wb = fv; wc = fu; wa = 1 - fu - fv; }
            else { a = above + 1; b = current + 1; c = above; wb = 1 - fv; wc = 1 - fu; wa = fu + fv - 1; }
            var point = new double[3];
            foreach (var (index, weight) in new[] { (a, wa), (b, wb), (c, wc) })
            {
                double d = fixedDistance ?? distances[index];
                for (int k = 0; k < 3; k++) point[k] += weight * rays[index][k] * d;
            }
            return point;
        }

        private static double Angle(double[] eye, double[] a, double[] b) => CameraRayGeometry.AngleDegrees(
            a[0] - eye[0], a[1] - eye[1], a[2] - eye[2], b[0] - eye[0], b[1] - eye[1], b[2] - eye[2]);

        private static double[] Scale(double[] ray, double t) => new[] { ray[0] * t, ray[1] * t, ray[2] * t };

        private static bool Near(double a, double b) => Math.Abs(a - b) < 1e-5;
    }
}
