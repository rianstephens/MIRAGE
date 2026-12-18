using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEngine;
using Debug = UnityEngine.Debug;
using Object = UnityEngine.Object;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of the preference study (<see cref="PreferenceStudy"/>) in Unity:
    ///  1. <see cref="PreferenceChecks"/>: the parameter mapping and the CPU field of a mapped option.
    ///  2. BoneDrField.compute with two persons whose slots have different bone values and fades matches the CPU reference per person
    ///     (per-person DR, <see cref="PoseRunner.PersonDr"/>).
    ///  3. The splat pair (<see cref="SplatPerson.SetPair"/>, the splat file in StreamingAssets/Splats): the copies stand
    ///     PairSpacingMeters apart, PairDistanceMeters in front of the head, copy 0 on the viewer's left; the projected copy positions
    ///     (<see cref="SplatPerson.TryGetCopyPositions"/>) match the centres of the rendered coverage; suppression stops rendering; the
    ///     surface distances reach both copies. Writes pair.png (-pboOutput &lt;folder&gt;, default Logs/PreferenceBoValidation).
    ///  4. With the BO service running (-pboUrl, default http://127.0.0.1:8765): a session of -pboTrials (default 6) pairs through
    ///     <see cref="PreferenceClient"/> with a simulated participant, every option mapped to bone values. Skipped when the service does
    ///     not answer, unless -pboUrl is given.
    /// Batch mode (no -nographics; the splat loads asynchronously, so do not pass -quit):
    /// Unity -batchmode -force-d3d12 -projectPath ... -executeMethod Mirage.Validation.PreferenceBoValidation.RunBatch -logFile ...
    /// </summary>
    public static class PreferenceBoValidation
    {
        private const int Width = 640, Height = 360;
        private const float TimeoutSeconds = 180f;
        private static readonly Vector4 Tangents = new Vector4(-0.62f, 0.58f, -0.36f, 0.32f);
        // Target of the simulated participant (as PreferenceBO/mirage_pbo/simulate.py), in the order of PreferenceSpace.ParameterNames
        private static readonly float[] Target = { 0.9f, 0.2f, 0f, 0.7f, 0.1f, 0.5f, 0.3f, 0.8f, 0.5f, 0.2f, 0.6f, 0.4f };

        private static Action<string, bool> finish;
        private static Stopwatch clock;
        private static SplatPerson person;
        private static GameObject root;
        private static readonly List<string> results = new List<string>();
        private static string serviceUrl;
        private static bool serviceRequired;
        private static int serviceTrials;
        private static Task<string> service;
        private static bool splatDone;

        [MenuItem("MIRAGE/Validate/Preference BO checks (mapping, per-person field, splat pair, service)")]
        public static void Run() => Start((message, ok) => { if (ok) Debug.Log(message); else Debug.LogError(message); });

        public static void RunBatch() => Start((message, ok) =>
        {
            if (ok) Debug.Log(message); else Debug.LogError(message);
            EditorApplication.Exit(ok ? 0 : 1);
        });

        private static void Start(Action<string, bool> done)
        {
            finish = done;
            results.Clear();
            splatDone = false;
            service = null;
            try
            {
                string spacePy = Path.GetFullPath(Path.Combine(Application.dataPath, "../../PreferenceBO/mirage_pbo/space.py"));
                results.Add(PreferenceChecks.Run(spacePy));
                results.Add(CheckPerPersonField());

                serviceUrl = Argument("-pboUrl");
                serviceRequired = serviceUrl != null;
                serviceUrl ??= "http://127.0.0.1:8765";
                serviceTrials = int.TryParse(Argument("-pboTrials"), out int trials) ? trials : 6;
                service = RunService(serviceUrl, serviceTrials);

                if (!SplatPerson.BindRenderSystem(out string problem)) throw new Exception(problem);
                var api = SystemInfo.graphicsDeviceType;
                if (api != UnityEngine.Rendering.GraphicsDeviceType.Direct3D12 && api != UnityEngine.Rendering.GraphicsDeviceType.Vulkan)
                    throw new Exception($"graphics API is {api}; the splat renderer needs Direct3D 12 or Vulkan (pass -force-d3d12)");
                if (SplatPerson.ResolveSource("Splats", out problem) == null) throw new Exception(problem);

                // Tracking space at the origin with a head 1.6 m above the floor, looking along +z
                root = new GameObject("Preference validation tracking space") { hideFlags = HideFlags.DontSave };
                var head = new GameObject("Head", typeof(Camera)) { tag = "MainCamera", hideFlags = HideFlags.DontSave };
                head.transform.SetParent(root.transform, false);
                head.transform.localPosition = new Vector3(0f, 1.6f, 0f);
                person = new GameObject("Preference validation person") { hideFlags = HideFlags.DontSave }.AddComponent<SplatPerson>();
                Lifecycle("OnEnable");
                person.SetVisible(true, false);
                person.SetPair(true);
                clock = Stopwatch.StartNew();
                EditorApplication.update += Poll;
            }
            catch (Exception exception) { End("FAIL preference BO: " + exception.Message, false); }
        }

        private static void Poll()
        {
            try
            {
                if (!splatDone)
                {
                    foreach (var renderer in Object.FindObjectsByType<GaussianSplatRenderer>()) renderer.Update();
                    Lifecycle("Update");
                    if (!person.ReadyToRender)
                    {
                        if (person.Status.StartsWith("Cannot load", StringComparison.Ordinal) || clock.Elapsed.TotalSeconds > TimeoutSeconds)
                            throw new Exception($"splat pair not ready after {clock.Elapsed.TotalSeconds:0} s: {person.Status}");
                        return;
                    }
                    results.Add(CheckPair());
                    splatDone = true;
                }
                if (!service.IsCompleted)
                {
                    if (clock.Elapsed.TotalSeconds > TimeoutSeconds + 120f) throw new Exception("the service session did not finish");
                    return;
                }
                if (service.IsFaulted)
                {
                    string message = service.Exception?.GetBaseException().Message;
                    if (serviceRequired) throw new Exception("service session: " + message);
                    results.Add("SKIP service session (start it with: cd PreferenceBO; uv run mirage-pbo serve): " + message);
                }
                else results.Add(service.Result);
                End("PASS preference BO:\n  " + string.Join("\n  ", results), true);
            }
            catch (Exception exception) { End("FAIL preference BO: " + exception.Message + (person != null ? " (splat status: " + person.Status + ")" : ""), false); }
        }

        /// <summary>Two persons side by side, slot 0 and slot 1 with different bone values and fades, against the CPU reference per slot</summary>
        private static string CheckPerPersonField()
        {
            const int width = 640, height = 400;
            const float softness = 6f;
            const float shift = 240f;
            var keypoints = new[] { (float[])PreferenceChecks.Person.Clone(), (float[])PreferenceChecks.Person.Clone() };
            for (int k = 0; k < Skeleton.KeypointCount; k++) keypoints[1][k * 3] += shift;
            int[] order = Enumerable.Range(0, PreferenceSpace.Dimensions).ToArray();
            // Order of PreferenceSpace.ParameterNames: head, torso, arms, hands, legs, feet, then their fades.
            // Slot 0: head removed, torso half, sharp fades. Slot 1: head kept, torso, hands and feet removed, mixed fades.
            var values = new[]
            {
                new[] { 1f, 0.5f, 0f, 0f, 0f, 0f, 0.2f, 0.3f, 0.5f, 0.5f, 0.5f, 0.5f },
                new[] { 0f, 1f, 0.3f, 1f, 0f, 1f, 1f, 0.9f, 0.1f, 0.6f, 0.4f, 0.8f }
            };
            var channels = new float[2][];
            var fades = new float[2][];
            var primitives = new float[2][];
            var start = new float[2][];
            var end = new float[2][];
            var bones = new Vector4[2 * Skeleton.BoneCount * PoseRunner.BoneStride];
            var boneValues = new Vector4[2 * Skeleton.BoneCount];
            for (int slot = 0; slot < 2; slot++)
            {
                channels[slot] = new float[Skeleton.BoneCount * Skeleton.Channels];
                fades[slot] = new float[Skeleton.BoneCount];
                PreferenceSpace.ToBones(values[slot], order, channels[slot], fades[slot]);
                primitives[slot] = new float[Skeleton.BoneCount * Skeleton.PrimitiveStride];
                start[slot] = new float[Skeleton.BoneCount * Skeleton.Channels];
                end[slot] = new float[Skeleton.BoneCount * Skeleton.Channels];
                PoseRunner.PackPerson(keypoints[slot], 0.25f, 0.5f, channels[slot], slot, bones, primitives[slot], start[slot], end[slot]);
                for (int b = 0; b < Skeleton.BoneCount; b++)
                    boneValues[slot * Skeleton.BoneCount + b] = new Vector4(channels[slot][b * 3], channels[slot][b * 3 + 1], channels[slot][b * 3 + 2], fades[slot][b]);
            }
            var segmentation = new Vector2Int[width * height];
            var owner = new int[width * height];
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                int index = y * width + x;
                owner[index] = -1;
                for (int slot = 0; slot < 2 && owner[index] < 0; slot++)
                for (int b = 0; b < Skeleton.BoneCount; b++)
                    if (Skeleton.PrimitiveDistance(x + .5f, y + .5f, primitives[slot], b * Skeleton.PrimitiveStride) <= 10f) { owner[index] = slot; break; }
                segmentation[index] = owner[index] >= 0 ? new Vector2Int(owner[index], BodyParts.PersonClassId) : new Vector2Int(-1, -1);
            }

            var shader = Resources.Load<ComputeShader>("Models/Pose/BoneDrField");
            int kernel = shader.FindKernel("BuildField");
            var buffers = new List<ComputeBuffer>();
            ComputeBuffer Make<T>(T[] data, int stride) where T : struct
            {
                var buffer = new ComputeBuffer(data.Length, stride);
                buffer.SetData(data);
                buffers.Add(buffer);
                return buffer;
            }
            try
            {
                var field = Make(new Vector4[width * height], 16);
                shader.SetInt("Width", width);
                shader.SetInt("Height", height);
                shader.SetInt("NumObjects", 2);
                shader.SetInt("PersonClass", BodyParts.PersonClassId);
                shader.SetBuffer(kernel, "Segmentation", Make(segmentation, 8));
                shader.SetBuffer(kernel, "ObjectSlot", Make(new[] { 0, 1 }, 4));
                shader.SetBuffer(kernel, "Bones", Make(bones, 16));
                shader.SetBuffer(kernel, "SlotParams", Make(new[] { new Vector4(softness, 1f, 0f, 0f), new Vector4(softness, 1f, 0f, 0f) }, 16));
                shader.SetBuffer(kernel, "BoneValues", Make(boneValues, 16));
                shader.SetBuffer(kernel, "Field", field);
                shader.Dispatch(kernel, Mathf.CeilToInt(width / 8f), Mathf.CeilToInt(height / 8f), 1);
                var gpu = new Vector4[width * height];
                field.GetData(gpu);

                var cpu = new float[Skeleton.Channels];
                float maxDiff = 0f;
                for (int i = 0; i < gpu.Length; i++)
                {
                    int slot = owner[i];
                    if (slot < 0) { if (gpu[i] != Vector4.zero) throw new Exception($"background pixel {i} has DR {gpu[i]}"); continue; }
                    Skeleton.Evaluate(i % width + .5f, i / width + .5f, primitives[slot], 0, softness, 1f, channels[slot], start[slot], end[slot], cpu, fades[slot]);
                    maxDiff = Mathf.Max(maxDiff, Mathf.Max(Mathf.Abs(gpu[i].x - cpu[0]), Mathf.Abs(gpu[i].y - cpu[1])));
                }
                if (maxDiff > 2e-3f) throw new Exception($"per-person field differs from the CPU reference by {maxDiff:0.0000}");
                Vector4 At(float x, float y) => gpu[(int)y * width + (int)x];
                var head0 = At(320f, 55f);
                var head1 = At(320f + shift, 55f);
                if (head0.x < 0.9f || head1.x > 0.1f || head0.y > 0f || head1.y > 0f)
                    throw new Exception($"head centres: person 0 {head0}, person 1 {head1}; expected opacity on 0 only");
                return $"per-person field: two persons with their own bone opacities and per-bone fades match the CPU reference (max |diff| {maxDiff:0.00000}); " +
                       $"head opacity {head0.x:0.00} vs {head1.x:0.00}";
            }
            finally
            {
                foreach (var buffer in buffers) buffer.Release();
            }
        }

        private static string CheckPair()
        {
            var copies = Object.FindObjectsByType<GaussianSplatRenderer>().Select(r => r.transform.parent).Where(t => t != null).ToArray();
            Expect(copies.Length == 2, $"{copies.Length} splat renderers, expected 2");
            var copy0 = copies.First(t => t.name == "Copy 1");
            var copy1 = copies.First(t => t.name == "Copy 2");
            Expect(Mathf.Abs(copy0.position.z - person.PairDistanceMeters) < 1e-3f && Mathf.Abs(copy1.position.z - person.PairDistanceMeters) < 1e-3f,
                   $"copies at z {copy0.position.z:0.000} and {copy1.position.z:0.000}, expected {person.PairDistanceMeters}");
            Expect(Mathf.Abs(copy1.position.x - copy0.position.x - person.PairSpacingMeters) < 1e-3f, "copies not PairSpacingMeters apart");
            // The head looks along +z: its left is -x
            Expect(copy0.position.x < 0f && copy1.position.x > 0f, $"copy 0 at x {copy0.position.x:0.00} is not on the viewer's left");

            // Camera 2 m behind the head, tilted down 10 degrees, so both persons fit from head to feet
            var cameraPose = new Pose(new Vector3(-0.03f, 1.58f, -2.0f), Quaternion.Euler(10f, 0f, 0f));
            var view = new RenderTexture(Width, Height, 24, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear);
            view.Create();
            try
            {
                Expect(person.RenderView(cameraPose, Tangents, view), "RenderView returned false");
                person.StoreCoverage(1, view);
                Expect(person.TryGetCopyPositions(1, out var u), "no copy positions for the rendered frame");
                Expect(u.x > 0.05f && u.x < u.y && u.y < 0.95f, $"copy positions u {u.x:0.000}, {u.y:0.000}: copy 0 is not left of copy 1 in the image");

                var pixels = Read(view);
                float mid = 0.5f * (u.x + u.y);
                double sumLeft = 0, sumRight = 0;
                int left = 0, right = 0;
                for (int y = 0; y < Height; y++)
                for (int x = 0; x < Width; x++)
                {
                    if (pixels[y * Width + x].a <= 0.5f) continue;
                    float pu = (x + 0.5f) / Width;
                    if (pu < mid) { sumLeft += pu; left++; } else { sumRight += pu; right++; }
                }
                Expect(left > 200 && right > 200, $"coverage left {left} px, right {right} px");
                float centreLeft = (float)(sumLeft / left), centreRight = (float)(sumRight / right);
                Expect(Mathf.Abs(centreLeft - u.x) < 0.03f && Mathf.Abs(centreRight - u.y) < 0.03f,
                       $"coverage centres u {centreLeft:0.000}, {centreRight:0.000}; projected copies {u.x:0.000}, {u.y:0.000}");
                foreach (var (pu, side) in new[] { (centreLeft, 0), (centreRight, 1) })
                    Expect(PreferenceSpace.Side(pu, u.x, u.y) == side, $"a person at u {pu:0.000} is not matched to copy {side}");
                string output = OutputFolder();
                Directory.CreateDirectory(output);
                Save(pixels, Path.Combine(output, "pair.png"));

                // Surface distances reach both copies
                const int columns = 32;
                int rows = CameraRayGeometry.Rows(columns, (Tangents.y - Tangents.x) / (Tangents.w - Tangents.z));
                var distances = new float[(columns + 1) * (rows + 1)];
                Expect(person.SurfaceDistances(cameraPose, Tangents, columns, rows, distances), "SurfaceDistances returned false in pair mode");
                int nearLeft = 0, nearRight = 0;
                for (int y = 0; y <= rows; y++)
                for (int x = 0; x <= columns; x++)
                {
                    float d = distances[y * (columns + 1) + x];
                    if (float.IsPositiveInfinity(d)) continue;
                    var direction = cameraPose.rotation * new Vector3(Tangents.x + x / (float)columns * (Tangents.y - Tangents.x),
                                                                      Tangents.z + y / (float)rows * (Tangents.w - Tangents.z), 1f).normalized;
                    float px = (cameraPose.position + direction * d).x;
                    if (Mathf.Abs(px - copy0.position.x) < person.RadiusMeters + 0.1f) nearLeft++;
                    if (Mathf.Abs(px - copy1.position.x) < person.RadiusMeters + 0.1f) nearRight++;
                }
                Expect(nearLeft > 10 && nearRight > 10, $"surface vertices: {nearLeft} on copy 0, {nearRight} on copy 1");

                person.Suppressed = true;
                Expect(!person.RenderView(cameraPose, Tangents, view), "a suppressed person still renders");
                person.Suppressed = false;
                return $"splat pair: copies {person.PairSpacingMeters:0.0} m apart at {person.PairDistanceMeters:0.0} m, copy 0 on the left; projected " +
                       $"u {u.x:0.000}/{u.y:0.000} vs coverage centres {centreLeft:0.000}/{centreRight:0.000} ({left}/{right} px); surface on " +
                       $"{nearLeft}/{nearRight} vertices; suppression stops rendering; image in {output}";
            }
            finally
            {
                view.Release();
                Object.DestroyImmediate(view);
            }
        }

        /// <summary>A session through the C# client with a simulated participant (utility: negative squared distance to <see cref="Target"/>)</summary>
        private static async Task<string> RunService(string url, int trials)
        {
            var client = new PreferenceClient(url);
            var session = await client.CreateSession(new PreferenceClient.SessionRequest { participant = "unity-validation", seed = 11, trials = trials });
            if (!PreferenceSpace.TryOrder(session.names, out int[] order, out string error)) throw new Exception(error);
            var channels = new float[Skeleton.BoneCount * Skeleton.Channels];
            var fades = new float[Skeleton.BoneCount];
            var target = new float[order.Length];
            for (int i = 0; i < order.Length; i++) target[i] = Target[order[i]];
            float Utility(float[] x)
            {
                float sum = 0f;
                for (int i = 0; i < x.Length; i++) sum -= Mathf.Pow((x[i] - target[i]) / (session.high[i] - session.low[i]), 2f);
                return sum;
            }
            int shown = 0, left = 0;
            PreferenceClient.Best best = null;
            while (best == null)
            {
                var pair = await client.Next(session.session);
                if (pair.done) { best = pair.best; break; }
                if (pair.left == null || pair.right == null || pair.left.Length != order.Length || pair.right.Length != order.Length)
                    throw new Exception($"trial {pair.trial}: the pair does not have {order.Length} values");
                PreferenceSpace.ToBones(pair.left, order, channels, fades);
                PreferenceSpace.ToBones(pair.right, order, channels, fades);
                shown++;
                bool chooseLeft = Utility(pair.left) >= Utility(pair.right);
                if (chooseLeft) left++;
                var reply = await client.Send(session.session, new PreferenceClient.Choice
                {
                    trial = pair.trial, choice = chooseLeft ? "left" : "right", response_ms = 0f,
                    client = new PreferenceClient.ClientInfo { input = "validation" }
                });
                if (reply.done) best = reply.best;
            }
            if (shown != trials || best == null || best.comparisons != trials || best.model == null || best.model.Length != order.Length)
                throw new Exception($"session ended after {shown} pairs with {(best == null ? "no" : best.comparisons + " comparisons in its")} estimate");
            float distance = 0f;
            for (int i = 0; i < order.Length; i++) distance += Mathf.Pow((best.model[i] - target[i]) / (session.high[i] - session.low[i]), 2f);
            distance = Mathf.Sqrt(distance / order.Length);
            return $"service session: {trials} pairs ({left} left) through PreferenceClient at {url}, every option mapped to bone values; " +
                   $"estimate after {best.comparisons} comparisons {PreferenceSpace.Describe(session.names, best.model)} " +
                   $"(RMS distance to the simulated target {distance:0.000}); log PreferenceBO/logs/{session.log}";
        }

        private static Color[] Read(RenderTexture texture)
        {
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

        private static void Save(Color[] pixels, string path)
        {
            // Premultiplied colour over black, coverage as is
            var image = new Texture2D(Width, Height, TextureFormat.RGBA32, false, false);
            image.SetPixels(pixels.Select(p => new Color(p.r, p.g, p.b, 1f)).ToArray());
            image.Apply();
            File.WriteAllBytes(path, image.EncodeToPNG());
            Object.DestroyImmediate(image);
        }

        private static string Argument(string name)
        {
            var args = Environment.GetCommandLineArgs();
            int index = Array.IndexOf(args, name);
            return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
        }

        private static string OutputFolder() => Argument("-pboOutput") ?? Path.GetFullPath("Logs/PreferenceBoValidation");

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
                foreach (var renderer in Object.FindObjectsByType<GaussianSplatRenderer>())
                    if (renderer != null) Object.DestroyImmediate(renderer.transform.root.gameObject);
            }
            catch (Exception exception) { message += " (cleanup: " + exception.Message + ")"; }
            person = null;
            root = null;
            finish?.Invoke(message, ok);
        }
    }
}
