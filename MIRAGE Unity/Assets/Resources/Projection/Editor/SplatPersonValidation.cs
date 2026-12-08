using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;
using Object = UnityEngine.Object;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of the Gaussian splat person (<see cref="SplatPerson"/>) with the splat file in StreamingAssets/Splats, on the GPU:
    ///  1. <see cref="SplatPlacementChecks"/> (placement, cylinder, frustum) and <see cref="SplatPlyPrepareChecks"/>.
    ///  2. The renderer's internal render system is found (reflection) and the graphics API can render splats (Direct3D 12 or Vulkan).
    ///  3. The file loads, and the person is placed on the floor 1.5 m in front of a head at 1.6 m, facing it.
    ///  4. Rendered from a Quest-like camera next to the head (off-axis frustum), the person's coverage spans from the projected floor
    ///     point to the projected top of the head, centred on the projected feet.
    ///  5. ComposeSplat (StereoCompose.compute) keeps the camera image outside the person, replaces it inside, and writes the coverage,
    ///     in mono and stereo (the right half uses the right camera's view).
    ///  6. The DR patch mask with that coverage marks the person's pixels as changed on an unchanged frame.
    ///  7. A ray from the camera to the person's chest hits the cylinder at the expected distance.
    ///  8. The surface distances (SplatPerson.SurfaceDistances) of the front view place every grid vertex they set inside the person's
    ///     bounds, reach down to the floor (feet), and lie behind the cylinder's front at the chest.
    /// Writes front.png, back.png (views from the front and from behind) and composite.png to the output folder (-splatOutput &lt;folder&gt;,
    /// default Logs/SplatPersonValidation) to check by eye that the person stands upright, is not mirrored and faces the camera.
    /// Batch mode (no -nographics; the file loads asynchronously, so do not pass -quit):
    /// Unity -batchmode -force-d3d12 -projectPath ... -executeMethod Mirage.Validation.SplatPersonValidation.RunBatch -logFile ...
    /// </summary>
    public static class SplatPersonValidation
    {
        private const int Width = 640, Height = 360;
        private const float TimeoutSeconds = 120f;
        private static readonly Vector4 Tangents = new Vector4(-0.62f, 0.58f, -0.36f, 0.32f);
        private static Action<string, bool> finish;
        private static Stopwatch clock;
        private static SplatPerson person;
        private static GameObject root;
        private static bool polling;

        [MenuItem("MIRAGE/Validate/Splat person checks (placement, rendering, compose, patch mask)")]
        public static void Run() => Start((message, ok) => { if (ok) Debug.Log(message); else Debug.LogError(message); });

        public static void RunBatch() => Start((message, ok) =>
        {
            if (ok) Debug.Log(message); else Debug.LogError(message);
            EditorApplication.Exit(ok ? 0 : 1);
        });

        private static void Start(Action<string, bool> done)
        {
            finish = done;
            try
            {
                Debug.Log(SplatPlacementChecks.Run());
                Debug.Log(SplatPlyPrepareChecks.Run());
                if (!SplatPerson.BindRenderSystem(out string problem)) throw new Exception(problem);
                var api = SystemInfo.graphicsDeviceType;
                if (api != UnityEngine.Rendering.GraphicsDeviceType.Direct3D12 && api != UnityEngine.Rendering.GraphicsDeviceType.Vulkan)
                    throw new Exception($"graphics API is {api}; the splat renderer needs Direct3D 12 or Vulkan (pass -force-d3d12)");
                if (SplatPerson.ResolveSource("Splats", out problem) == null) throw new Exception(problem);

                // Tracking space at the origin with a head 1.6 m above the floor, looking along +z
                root = new GameObject("Splat validation tracking space") { hideFlags = HideFlags.DontSave };
                var head = new GameObject("Head", typeof(Camera)) { tag = "MainCamera", hideFlags = HideFlags.DontSave };
                head.transform.SetParent(root.transform, false);
                head.transform.localPosition = new Vector3(0f, 1.6f, 0f);
                person = new GameObject("Splat validation person") { hideFlags = HideFlags.DontSave }.AddComponent<SplatPerson>();
                person.DefaultVisible = true;
                Lifecycle("OnEnable");
                person.SetVisible(true, false);
                clock = Stopwatch.StartNew();
                EditorApplication.update += Poll;
            }
            catch (Exception exception) { End("FAIL splat person: " + exception.Message, false); }
        }

        private static void Poll()
        {
            try
            {
                if (!polling) { polling = true; Debug.Log("Splat person: waiting for the file to load"); }
                foreach (var renderer in Object.FindObjectsByType<GaussianSplatRenderer>(FindObjectsSortMode.None)) renderer.Update();
                Lifecycle("Update");
                if (!person.ReadyToRender)
                {
                    if (person.Status.StartsWith("Cannot load", StringComparison.Ordinal) || clock.Elapsed.TotalSeconds > TimeoutSeconds)
                        throw new Exception($"not ready after {clock.Elapsed.TotalSeconds:0} s: {person.Status}");
                    return;
                }
                Debug.Log($"Splat person ready after {clock.Elapsed.TotalSeconds:0.0} s: {person.Status}");
                End(Check(), true);
            }
            catch (Exception exception) { End("FAIL splat person: " + exception.Message + (person != null ? " (status: " + person.Status + ")" : ""), false); }
        }

        private static string Check()
        {
            string output = OutputFolder();
            Directory.CreateDirectory(output);
            var feet = FindPose().position;
            Expect(Mathf.Abs(feet.y) < 1e-4f && Mathf.Abs(feet.x) < 1e-4f && Mathf.Abs(feet.z - 1.5f) < 1e-4f, $"placed at {feet}, expected (0, 0, 1.5)");
            Expect(person.HeightMeters > 1.2f && person.HeightMeters < 2.3f, $"height {person.HeightMeters:0.00} m is not a person's");

            // Quest-like camera 3.5 m in front of the person, tilted down 10 degrees so the whole body fits its narrow vertical field of view
            var cameraPose = new Pose(new Vector3(-0.03f, 1.58f, -2.0f), Quaternion.Euler(10f, 0f, 0f));
            var front = NewView();
            var watch = Stopwatch.StartNew();
            Expect(person.RenderView(cameraPose, Tangents, front), "RenderView returned false");
            var pixels = Read(front);
            double renderMs = watch.Elapsed.TotalMilliseconds;
            Save(pixels, Path.Combine(output, "front.png"), true);
            var box = CoverageBox(pixels, out int covered);
            Expect(covered > 200, $"only {covered} covered pixels");

            float feetV = Project(cameraPose, new Vector3(0f, 0f, 1.5f)).y;
            float topV = Project(cameraPose, new Vector3(0f, person.HeightMeters, 1.5f)).y;
            float centreU = Project(cameraPose, new Vector3(0f, 0f, 1.5f)).x;
            float bottom = box.yMin / Height, top = box.yMax / Height, centre = box.center.x / Width;
            Expect(feetV > 0.02f && topV < 0.98f, $"the test view does not contain the whole person (v {feetV:0.000}..{topV:0.000})");
            Expect(Mathf.Abs(bottom - feetV) < 0.04f, $"coverage bottom v = {bottom:0.000}, floor point projects to {feetV:0.000}");
            Expect(top > topV - 0.08f && top < topV + 0.05f, $"coverage top v = {top:0.000}, head top projects to about {topV:0.000}");
            Expect(Mathf.Abs(centre - centreU) < 0.06f, $"coverage centre u = {centre:0.000}, feet project to {centreU:0.000}");

            // From behind (3 m further along +z, looking back)
            var back = NewView();
            person.RenderView(new Pose(new Vector3(0f, 1.58f, 5.0f), Quaternion.Euler(10f, 180f, 0f)), Tangents, back);
            Save(Read(back), Path.Combine(output, "back.png"), true);

            string compose = CheckCompose(front, back, output);
            string mask = CheckMask(front);

            float chest = person.RayDistance(cameraPose.position, new Vector3(0f, 1.3f, 1.5f) - cameraPose.position);
            float expected = Vector3.Distance(cameraPose.position, new Vector3(0f, 1.3f, 1.5f)) * (1f - person.RadiusMeters / Mathf.Max(1e-3f, 1.5f - cameraPose.position.z));
            Expect(Mathf.Abs(chest - expected) < 0.05f, $"chest ray distance {chest:0.000} m, expected about {expected:0.000} m");
            string surface = CheckSurface(person, cameraPose);

            Object.DestroyImmediate(front);
            Object.DestroyImmediate(back);
            return $"PASS splat person: {Path.GetFileName(person.FilePath)} {person.HeightMeters:0.00} m tall, radius {person.RadiusMeters:0.00} m, placed at " +
                   $"1.5 m; front view covers {covered} px, v {bottom:0.000}..{top:0.000} (floor {feetV:0.000}, head {topV:0.000}); {compose}; {mask}; " +
                   $"chest ray {chest:0.00} m; {surface}; first render and readback {renderMs:0} ms; images in {output}";
        }

        private static string CheckSurface(SplatPerson person, Pose cameraPose)
        {
            const int columns = 32; // QuestPassthroughCameraInput.GridColumns default
            int rows = CameraRayGeometry.Rows(columns, (Tangents.y - Tangents.x) / (Tangents.w - Tangents.z));
            var distances = new float[(columns + 1) * (rows + 1)];
            Expect(person.SurfaceDistances(cameraPose, Tangents, columns, rows, distances), "SurfaceDistances returned false (no splat centres)");
            float r = person.RadiusMeters, h = person.HeightMeters, lowest = float.MaxValue, best = float.MaxValue;
            float chestSurface = float.PositiveInfinity, chestCylinder = float.PositiveInfinity;
            int set = 0;
            for (int y = 0; y <= rows; y++)
            for (int x = 0; x <= columns; x++)
            {
                float d = distances[y * (columns + 1) + x];
                if (float.IsPositiveInfinity(d)) continue;
                set++;
                var local = new Vector3(Tangents.x + x / (float)columns * (Tangents.y - Tangents.x),
                                        Tangents.z + y / (float)rows * (Tangents.w - Tangents.z), 1f).normalized;
                var direction = cameraPose.rotation * local;
                var p = cameraPose.position + direction * d;
                // Half a grid cell at 3.5 m is about 7 cm: a vertex takes the distance of centres that project near it
                Expect(Mathf.Abs(p.x) <= r + 0.1f && p.y >= -0.1f && p.y <= h + 0.1f && Mathf.Abs(p.z - 1.5f) <= r + 0.1f,
                       $"surface point {p} at vertex ({x}, {y}) lies outside the person's bounds");
                lowest = Mathf.Min(lowest, p.y);
                float score = Mathf.Abs(p.x) + Mathf.Abs(p.y - 1.3f);
                if (score < best)
                {
                    best = score;
                    chestSurface = d;
                    chestCylinder = person.RayDistance(cameraPose.position, direction);
                }
            }
            Expect(set > 20, $"only {set} grid vertices on the person");
            Expect(lowest < 0.15f, $"the surface stops {lowest:0.00} m above the floor; the feet should reach it");
            Expect(chestSurface > chestCylinder, $"chest surface {chestSurface:0.00} m is not behind the cylinder front {chestCylinder:0.00} m");
            return $"surface on {set} of {distances.Length} grid vertices, lowest {lowest:0.00} m above the floor, chest {chestSurface:0.00} m " +
                   $"(cylinder {chestCylinder:0.00} m, {chestSurface - chestCylinder:0.00} m nearer)";
        }

        private static string CheckCompose(RenderTexture leftView, RenderTexture rightView, string output)
        {
            var shader = Resources.Load<ComputeShader>("Projection/StereoCompose");
            Expect(shader != null, "Resources/Projection/StereoCompose.compute missing");
            int kernel = shader.FindKernel("ComposeSplat");
            var gray = new Texture2D(Width, Height, TextureFormat.RGBA32, false, false);
            gray.SetPixels(Enumerable.Repeat(new Color(0.5f, 0.5f, 0.5f, 1f), Width * Height).ToArray());
            gray.Apply();
            string result = "";
            foreach (bool stereo in new[] { false, true })
            {
                int rows = stereo ? 2 * Height : Height;
                var frame = new RenderTexture(Width, rows, 0, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear) { enableRandomWrite = true };
                var coverage = new RenderTexture(Width, rows, 0, RenderTextureFormat.RHalf, RenderTextureReadWrite.Linear) { enableRandomWrite = true };
                frame.Create();
                coverage.Create();
                shader.SetTexture(kernel, "_Left", gray);
                shader.SetTexture(kernel, "_Right", gray);
                shader.SetTexture(kernel, "_LeftSplat", leftView);
                shader.SetTexture(kernel, "_RightSplat", rightView);
                shader.SetTexture(kernel, "_Output", frame);
                shader.SetTexture(kernel, "_Coverage", coverage);
                shader.SetVector("_Crop", Vector4.one);
                shader.SetInts("_EyeSize", Width, Height);
                shader.SetInt("_Stereo", stereo ? 1 : 0);
                shader.Dispatch(kernel, (Width + 7) / 8, (rows + 7) / 8, 1);
                var color = Read(frame);
                var alpha = Read(coverage);
                var left = Read(leftView);
                float grayLinear = Mathf.GammaToLinearSpace(0.5f);
                int outsideWrong = 0, insideSame = 0, inside = 0, coverageWrong = 0;
                for (int y = 0; y < Height; y++)
                for (int x = 0; x < Width; x++)
                {
                    int i = y * Width + x;
                    float a = Mathf.Clamp01(left[i].a);
                    if (Mathf.Abs(alpha[i].r - a) > 0.01f) coverageWrong++;
                    if (a <= 0f && Mathf.Abs(color[i].g - grayLinear) > 0.01f) outsideWrong++;
                    if (a > 0.98f) { inside++; if (Mathf.Abs(color[i].g - grayLinear) < 0.002f && Mathf.Abs(color[i].r - grayLinear) < 0.002f) insideSame++; }
                }
                Expect(outsideWrong == 0, $"{(stereo ? "stereo" : "mono")}: {outsideWrong} pixels outside the person changed");
                Expect(coverageWrong == 0, $"{(stereo ? "stereo" : "mono")}: coverage differs from the view's alpha at {coverageWrong} pixels");
                Expect(inside > 0 && insideSame < inside / 2, $"{(stereo ? "stereo" : "mono")}: the person did not replace the camera image");
                if (stereo)
                {
                    float leftMean = alpha.Take(Width * Height).Average(c => c.r), rightMean = alpha.Skip(Width * Height).Average(c => c.r);
                    float rightViewMean = Read(rightView).Average(c => Mathf.Clamp01(c.a));
                    Expect(Mathf.Abs(rightMean - rightViewMean) < 1e-3f && rightMean != leftMean, "stereo: the top half does not use the right camera's view");
                    result += $"compose stereo ok (coverage {leftMean:0.000} / {rightMean:0.000})";
                }
                else
                {
                    Save(color, Path.Combine(output, "composite.png"), false);
                    result += $"compose mono ok ({inside} px replaced), ";
                }
                Object.DestroyImmediate(frame);
                Object.DestroyImmediate(coverage);
            }
            Object.DestroyImmediate(gray);
            return result;
        }

        private static string CheckMask(RenderTexture view)
        {
            var coverage = new RenderTexture(Width, Height, 0, RenderTextureFormat.RHalf, RenderTextureReadWrite.Linear) { enableRandomWrite = true };
            coverage.Create();
            var pixels = Read(view);
            var alpha = new Texture2D(Width, Height, TextureFormat.RFloat, false, true);
            alpha.SetPixels(pixels.Select(c => new Color(Mathf.Clamp01(c.a), 0f, 0f, 1f)).ToArray());
            alpha.Apply();
            Graphics.Blit(alpha, coverage);
            var frame = new Texture2D(Width, Height, TextureFormat.RGBA32, false);
            frame.SetPixels(Enumerable.Repeat(Color.gray, Width * Height).ToArray());
            frame.Apply();
            var builder = PatchMaskBuilder.Create(1);
            Expect(builder != null, "PatchMaskBuilder shader missing");
            var mask = Read(builder.Build(frame, Array.Empty<Texture>(), Array.Empty<Color>(), 0.02f, 0f, 0f, 1, coverage));
            int expected = pixels.Count(c => c.a > 0.5f), marked = mask.Count(c => c.r > 0.5f);
            builder.Dispose();
            var none = PatchMaskBuilder.Create(1);
            int without = Read(none.Build(frame, Array.Empty<Texture>(), Array.Empty<Color>(), 0.02f, 0f, 0f, 1)).Count(c => c.r > 0.5f);
            none.Dispose();
            Object.DestroyImmediate(frame);
            Object.DestroyImmediate(alpha);
            Object.DestroyImmediate(coverage);
            Expect(without == 0, $"{without} texels marked on an unchanged frame without coverage");
            Expect(Mathf.Abs(marked - expected) <= Mathf.Max(20, expected / 50), $"mask marks {marked} texels, the person covers {expected} pixels");
            return $"patch mask marks {marked} of {expected} person pixels";
        }

        /// <summary>Image point (0..1, bottom left origin) of a world point in the test camera</summary>
        private static Vector2 Project(Pose camera, Vector3 world)
        {
            var d = Quaternion.Inverse(camera.rotation) * (world - camera.position);
            SplatPlacement.Project(d.x, d.y, d.z, Tangents.x, Tangents.y, Tangents.z, Tangents.w, out float u, out float v);
            return new Vector2(u, v);
        }

        private static RenderTexture NewView()
        {
            var view = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear);
            view.Create();
            return view;
        }

        private static Color[] Read(RenderTexture texture)
        {
            // Blit to a float RT and read it on the CPU; synchronous on every graphics API, also in batch mode
            var copy = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
            Graphics.Blit(texture, copy);
            var cpu = new Texture2D(texture.width, texture.height, TextureFormat.RGBAFloat, false, true);
            var previous = RenderTexture.active;
            RenderTexture.active = copy;
            cpu.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0, false);
            RenderTexture.active = previous;
            RenderTexture.ReleaseTemporary(copy);
            var pixels = cpu.GetPixels();
            Object.DestroyImmediate(cpu);
            return pixels;
        }

        /// <summary>
        /// Box (pixels, bottom-left origin) from the 0.5th to the 99.5th percentile of the x and y of the pixels with coverage above 0.5.
        /// The percentiles ignore isolated splats of a scan (e.g. floor remnants) that a full bounding box would include.
        /// </summary>
        private static Rect CoverageBox(Color[] pixels, out int count)
        {
            var xs = new System.Collections.Generic.List<int>();
            var ys = new System.Collections.Generic.List<int>();
            for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                if (pixels[y * Width + x].a <= 0.5f) continue;
                xs.Add(x);
                ys.Add(y);
            }
            count = xs.Count;
            if (count == 0) return Rect.zero;
            xs.Sort();
            ys.Sort();
            int low = (int)(0.005 * (count - 1)), high = (int)Math.Ceiling(0.995 * (count - 1));
            return Rect.MinMaxRect(xs[low], ys[low], xs[high] + 1, ys[high] + 1);
        }

        /// <summary>PNG of a view (premultiplied sRGB, shown over dark gray) or of a linear frame</summary>
        private static void Save(Color[] pixels, string path, bool premultipliedView)
        {
            var image = new Texture2D(Width, pixels.Length / Width, TextureFormat.RGBA32, false);
            var background = new Color(0.15f, 0.15f, 0.15f);
            image.SetPixels(pixels.Select(c =>
            {
                if (!premultipliedView) return new Color(Mathf.LinearToGammaSpace(c.r), Mathf.LinearToGammaSpace(c.g), Mathf.LinearToGammaSpace(c.b), 1f);
                float a = Mathf.Clamp01(c.a);
                return new Color(c.r + background.r * (1f - a), c.g + background.g * (1f - a), c.b + background.b * (1f - a), 1f);
            }).ToArray());
            image.Apply();
            File.WriteAllBytes(path, image.EncodeToPNG());
            Object.DestroyImmediate(image);
        }

        private static Transform FindPose() => Object.FindObjectsByType<GaussianSplatRenderer>(FindObjectsSortMode.None).First().transform.parent;

        private static string OutputFolder()
        {
            var args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, "-splatOutput");
            return index >= 0 && index + 1 < args.Length ? args[index + 1] : Path.GetFullPath("Logs/SplatPersonValidation");
        }

        private static void Lifecycle(string method) =>
            typeof(SplatPerson).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)?.Invoke(person, null);

        private static void Expect(bool condition, string message)
        {
            if (!condition) throw new Exception(message);
        }

        private static void End(string message, bool ok)
        {
            EditorApplication.update -= Poll;
            try
            {
                if (person != null) { Lifecycle("OnDisable"); Object.DestroyImmediate(person.gameObject); }
                if (root != null) Object.DestroyImmediate(root);
                foreach (var renderer in Object.FindObjectsByType<GaussianSplatRenderer>(FindObjectsSortMode.None))
                    if (renderer != null) Object.DestroyImmediate(renderer.transform.root.gameObject);
            }
            catch (Exception exception) { message += " (cleanup: " + exception.Message + ")"; }
            person = null;
            root = null;
            finish?.Invoke(message, ok);
        }
    }
}
