#if UNITY_EDITOR
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of the face-gradient DR. Run with a graphics device (do not use -nographics):
    ///  1. CPU: region data (FaceRegions.bytes) and layout, the field of FaceRegions.Evaluate (own value inside a region, continuity across
    ///     region boundaries, fade), face crops, face presets.
    ///  2. GPU: FaceDrField.compute (RasterizeFaces, ShadeFaces) against FaceRegions.Evaluate on two synthetic faces of two persons.
    ///  3. FaceRunner on test.jpg (CropFaces, landmark model graph, readback, crop to image transform) against onnxruntime.
    ///     Skipped if the model or image is missing.
    /// Batch mode: Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.FaceDrValidation.RunBatch -logFile ...
    /// </summary>
    public static class FaceDrValidation
    {
        private const string ModelPath = "Assets/Resources/Models/Face/face_landmarker_Nx3x256x256.onnx";
        private const string ImagePath = "Assets/Resources/Videos/test.jpg";
        private const int Regions = FaceRegions.RegionCount, Channels = FaceRegions.Channels;
        // Face crop in test.jpg (412 x 612) and onnxruntime 1.32 landmarks on it (crop pixels), as in FaceLandmarkerGpuValidation
        private static readonly RectInt Box = new RectInt(88, 22, 104, 104);
        private static readonly (int index, float x, float y)[] Expected =
        {
            (1, 131.76f, 151.26f), (10, 126.02f, 72.84f), (152, 135.74f, 214.96f), (468, 104.15f, 120.38f), (473, 151.36f, 117.33f)
        };

        [MenuItem("MIRAGE/Validate/Face DR checks (CPU, GPU field, face runner)")]
        public static void Run()
        {
            if (!SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("Face DR validation requires a compute-capable graphics device.");
            var data = FaceRunner.LoadRegions();
            string cpu = ValidateCpu(data);
            string gpu = ValidateField(data);
            string runner = ValidateRunner();
            Debug.Log("PASS face DR: " + cpu + " " + gpu + " " + runner);
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL face DR: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception(message);
        }

        private static Vector2 Uv(FaceRegions.Data data, int landmark) => new Vector2(data.VertexUv[2 * landmark], data.VertexUv[2 * landmark + 1]);

        private static Vector2 Mid(FaceRegions.Data data, int a, int b) => 0.5f * (Uv(data, a) + Uv(data, b));

        private static float[] OneHot(int region, float opacity)
        {
            var values = new float[Regions * Channels];
            values[region * Channels] = opacity;
            return values;
        }

        /// <summary>FaceRegions.Evaluate at a UV of the layout</summary>
        private static void Evaluate(FaceRegions.Data data, float[] values, float fade, Vector2 uv, float[] distances, float[] result)
        {
            FaceRegions.Sample(data, uv.x, uv.y, distances);
            FaceRegions.Evaluate(distances, data.Inradius, values, fade, FaceRegions.DefaultBoundarySoftness, result);
        }

#region CPU
        private static string ValidateCpu(FaceRegions.Data data)
        {
            var distances = new float[Regions];
            var result = new float[Channels];

            // Layout: landmarks of the MediaPipe canonical face mesh that lie inside each region
            var anchors = new (int region, Vector2 uv)[]
            {
                (FaceRegions.Forehead, Uv(data, 151)), (FaceRegions.RightBrow, Mid(data, 105, 52)), (FaceRegions.LeftBrow, Mid(data, 334, 282)),
                (FaceRegions.RightEye, Uv(data, 468)), (FaceRegions.LeftEye, Uv(data, 473)), (FaceRegions.Nose, Uv(data, 1)),
                (FaceRegions.RightCheek, Uv(data, 50)), (FaceRegions.LeftCheek, Uv(data, 280)), (FaceRegions.Mouth, Mid(data, 13, 14)),
                (FaceRegions.Chin, Uv(data, 175))
            };
            foreach (var (region, uv) in anchors)
            {
                int found = FaceRegions.RegionAt(data, uv.x, uv.y);
                Check(found == region, $"{FaceRegions.RegionNames[region]} anchor at UV ({uv.x:0.000}, {uv.y:0.000}) lies in " +
                                       (found >= 0 ? FaceRegions.RegionNames[found] : "no region"));
            }
            Check(Uv(data, FaceRegions.LeftEyeOuter).x > Uv(data, FaceRegions.RightEyeOuter).x && Uv(data, 473).x > Uv(data, 468).x,
                "the person's left must be on the right of the layout");
            Check(Uv(data, 10).y < Uv(data, 152).y, "v must point down (forehead above chin)");
            Check(FaceRegions.RegionAt(data, 0.002f, 0.002f) == -1, "the layout corner must be outside the face");
            float minInradius = float.MaxValue;
            for (int r = 0; r < Regions; r++) minInradius = Mathf.Min(minInradius, data.Inradius[r]);
            Check(minInradius > 0.005f, $"a region is too thin (inradius {minInradius:0.0000} UV)");

            // Own value at the deepest texel of each region; with fade 0.5 exactly the own value
            int n = data.AtlasSize;
            var deepest = new Vector2[Regions];
            var depth = new float[Regions];
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                    for (int r = 0; r < Regions; r++)
                    {
                        float inside = -data.Distances[(y * n + x) * Regions + r];
                        if (inside <= depth[r]) continue;
                        depth[r] = inside;
                        deepest[r] = new Vector2((x + 0.5f) / n, (y + 0.5f) / n);
                    }
            for (int r = 0; r < Regions; r++)
            {
                var values = OneHot(r, 1f);
                Evaluate(data, values, 1f, deepest[r], distances, result);
                Check(result[0] > 0.95f, $"{FaceRegions.RegionNames[r]}: value at its centre is {result[0]:0.000} with fade 100%");
                Evaluate(data, values, 0.5f, deepest[r], distances, result);
                Check(Mathf.Abs(result[0] - 1f) < 1e-4f, $"{FaceRegions.RegionNames[r]}: value at its centre is {result[0]:0.000} with fade 50%");
            }

            // Boundary of the mouth (1) towards the right cheek (0): the blend of both, about half
            Vector2 mouth = Mid(data, 13, 14), cheek = Uv(data, 50);
            float boundaryValue = float.NaN;
            string neighbour = "none";
            for (int i = 1; i <= 4096; i++)
            {
                var uv = Vector2.Lerp(mouth, cheek, i / 4096f);
                int region = FaceRegions.RegionAt(data, uv.x, uv.y);
                if (region == FaceRegions.Mouth) continue;
                neighbour = region >= 0 ? FaceRegions.RegionNames[region] : "outside";
                Evaluate(data, OneHot(FaceRegions.Mouth, 1f), 1f, uv, distances, result);
                boundaryValue = result[0];
                break;
            }
            Check(boundaryValue > 0.3f && boundaryValue < 0.7f,
                $"value at the boundary of the mouth and {neighbour} is {boundaryValue:0.000}, expected the blend of 1 and 0");

            // A shorter fade keeps more of the own value: inside the mouth fade 30% >= fade 100%, and reaches 1 where fade 100% does not
            bool reached = false;
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                {
                    var uv = new Vector2((x + 0.5f) / n, (y + 0.5f) / n);
                    if (FaceRegions.RegionAt(data, uv.x, uv.y) != FaceRegions.Mouth) continue;
                    Evaluate(data, OneHot(FaceRegions.Mouth, 1f), 1f, uv, distances, result);
                    float wide = result[0];
                    Evaluate(data, OneHot(FaceRegions.Mouth, 1f), 0.3f, uv, distances, result);
                    Check(result[0] >= wide - 1e-6f, $"fade 30% gives less DR than fade 100% at UV ({uv.x:0.000}, {uv.y:0.000})");
                    reached |= wide < 0.9f && result[0] > 1f - 1e-5f;
                }
            Check(reached, "fade 30% never reaches the full mouth DR where fade 100% blends");

            // Continuity: no jumps along lines across the face (random DR per region)
            var random = new System.Random(5);
            var randomValues = new float[Regions * Channels];
            for (int i = 0; i < randomValues.Length; i++) randomValues[i] = i % Channels == 2 ? 0f : (float)random.NextDouble();
            const int Steps = 16384;
            float worstJump = 0f;
            foreach (float fade in new[] { 1f, 0.5f })
                for (int line = 0; line < 18; line++)
                {
                    float previousOpacity = float.NaN, previousBlur = float.NaN;
                    for (int i = 0; i <= Steps; i++)
                    {
                        float t = 0.05f + 0.9f * i / Steps, across = 0.15f + 0.7f * (line % 9) / 8f;
                        var uv = line < 9 ? new Vector2(across, t) : new Vector2(t, across);
                        FaceRegions.Sample(data, uv.x, uv.y, distances);
                        float nearest = float.MaxValue;
                        for (int r = 0; r < Regions; r++) nearest = Mathf.Min(nearest, distances[r]);
                        if (nearest > 0.5f / n)
                        {
                            previousOpacity = float.NaN;
                            continue;
                        }
                        FaceRegions.Evaluate(distances, data.Inradius, randomValues, fade, FaceRegions.DefaultBoundarySoftness, result);
                        if (!float.IsNaN(previousOpacity))
                            worstJump = Mathf.Max(worstJump, Mathf.Max(Mathf.Abs(result[0] - previousOpacity), Mathf.Abs(result[1] - previousBlur)));
                        previousOpacity = result[0];
                        previousBlur = result[1];
                    }
                }
            Check(worstJump < 0.04f, $"the field jumps by {worstJump:0.000} between neighbouring samples (1/{Steps} UV)");

            // Crops: round trip, crop from landmarks follows the roll, crop from the pose
            var crop = new FaceRegions.Crop { CenterX = 200f, CenterY = 150f, Side = 120f, Angle = 0.3f };
            crop.ToCrop(173.5f, 121.25f, out float qx, out float qy);
            crop.ToImage(qx, qy, out float px, out float py);
            Check(Mathf.Abs(px - 173.5f) < 1e-3f && Mathf.Abs(py - 121.25f) < 1e-3f, "crop to image transform does not round-trip");
            crop.ToImage(128f, 128f, out px, out py);
            Check(Mathf.Abs(px - 200f) < 1e-3f && Mathf.Abs(py - 150f) < 1e-3f, "crop centre is not the centre of the crop");
            var face = SyntheticFace(data, new Vector2(200f, 150f), 100f, 0.3f);
            var fromLandmarks = FaceRegions.CropFromLandmarks(face);
            Check(Mathf.Abs(fromLandmarks.Angle - 0.3f) < 0.02f, $"crop from landmarks has roll {fromLandmarks.Angle:0.000}, expected 0.300");
            for (int i = 0; i < FaceRegions.MeshVertexCount; i++)
            {
                fromLandmarks.ToCrop(face[i * 3], face[i * 3 + 1], out qx, out qy);
                Check(qx > 0f && qx < FaceRegions.CropSize && qy > 0f && qy < FaceRegions.CropSize, $"landmark {i} is outside the crop from landmarks");
            }
            var keypoints = new float[17 * 3];
            void Keypoint(int k, float x, float y) { keypoints[k * 3] = x; keypoints[k * 3 + 1] = y; keypoints[k * 3 + 2] = 0.9f; }
            Keypoint(Skeleton.RightEye, 100f, 100f);
            Keypoint(Skeleton.LeftEye, 130f, 100f);
            Keypoint(Skeleton.Nose, 115f, 118f);
            Check(FaceRegions.CropFromPose(keypoints, 0.5f, out var fromPose), "no crop from a pose with nose and eyes");
            Check(Mathf.Abs(fromPose.Side - FaceRegions.PoseCropSide * 30f) < 1e-3f && Mathf.Abs(fromPose.CenterX - 115f) < 1e-3f &&
                  Mathf.Abs(fromPose.CenterY - (100f + FaceRegions.PoseCropCentreBelowEyes * 30f)) < 1e-3f && Mathf.Abs(fromPose.Angle) < 1e-5f,
                "crop from the pose does not follow the canonical face proportions");

            // Presets
            var set = new FaceDrSet();
            set.Regions[FaceRegions.Mouth].Set(1f, 0.25f);
            set.Regions[FaceRegions.Chin].SetOutline(12f);
            set.SetFade(0.35f);
            var preset = set.ToPreset();
            var restored = new FaceDrSet();
            restored.Load(preset);
            Check(preset.items.Count == 2 && restored.Fade == 0.35f && restored.Regions[FaceRegions.Mouth].Opacity == 1f &&
                  Mathf.Abs(restored.Regions[FaceRegions.Mouth].Blur - 0.25f) < 1e-5f && restored.Regions[FaceRegions.Chin].OutlinePx == 12 &&
                  restored.Regions[FaceRegions.Nose].IsIdentity, "face DR does not survive a preset round trip");
            var applied = FaceDrSet.ToValues(preset);
            Check(applied.Length == Regions && applied[FaceRegions.Mouth].Opacity == 1f && applied[FaceRegions.Chin].Outline == 12f && FaceDrSet.HasDr(preset),
                "face preset does not reach the runner values");
            var full = new MiragePreset
            {
                schemaVersion = MiragePreset.CurrentVersion, name = "face", depthUnits = "relative", layers = new List<MiragePresetLayer>(),
                runners = new List<MiragePresetRunner>(), classes = new List<MiragePresetClass>(), face = preset
            };
            Check(MiragePresetStore.Validate(full, out string error), "valid face preset rejected: " + error);
            preset.items.Add(new MiragePresetFaceRegion { region = "Ear", opacity = 1f });
            Check(!MiragePresetStore.Validate(full, out _), "face preset with an unknown region accepted");

            return $"CPU: layout, centre values, boundary blend {boundaryValue:0.00} (mouth / {neighbour}), min inradius {minInradius:0.0000} UV, fade, continuity (max step {worstJump:0.0000}), crops, presets;";
        }

        /// <summary>Landmarks of a flat face built from the layout: image point = centre + R(angle) (uv - 0.5) size, depth 0</summary>
        private static float[] SyntheticFace(FaceRegions.Data data, Vector2 centre, float size, float angle)
        {
            var landmarks = new float[FaceRegions.LandmarkCount * 3];
            float c = Mathf.Cos(angle), s = Mathf.Sin(angle);
            for (int i = 0; i < FaceRegions.LandmarkCount; i++)
            {
                float u = (data.VertexUv[2 * i] - 0.5f) * size, v = (data.VertexUv[2 * i + 1] - 0.5f) * size;
                landmarks[i * 3] = centre.x + c * u - s * v;
                landmarks[i * 3 + 1] = centre.y + s * u + c * v;
            }
            return landmarks;
        }
#endregion

#region GPU field
        private static string ValidateField(FaceRegions.Data data)
        {
            const int width = 320, height = 240;
            // Person 0 (slot 0) left of x = 180, person 1 (slot 1) right of it, background above y = 40.
            // Face 0 is large, rolled and reaches into person 1 (must not be drawn there); face 1 is small with presence 0.5.
            var faces = new[]
            {
                (centre: new Vector2(110f, 125f), size: 180f, angle: 0.25f, presence: 1f, slot: 0),
                (centre: new Vector2(250f, 110f), size: 70f, angle: -0.1f, presence: 0.5f, slot: 1)
            };
            var segmentation = new Vector2Int[width * height];
            var slotOf = new int[width * height];
            var initial = new Vector4[width * height];
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    int i = y * width + x, person = y < 40 ? -1 : x < 180 ? 0 : 1;
                    segmentation[i] = person < 0 ? new Vector2Int(-1, -1) : new Vector2Int(person, BodyParts.PersonClassId);
                    slotOf[i] = person;
                    // Bone field of the frame: some DR on the persons, w = 0.5 so the face pixels (w = 1) can be told apart
                    initial[i] = person < 0 ? Vector4.zero : new Vector4(0.2f, 0.6f, 3f, 0.5f);
                }

            var random = new System.Random(11);
            var values = new float[Regions * Channels];
            var regionValues = new Vector4[Regions];
            for (int r = 0; r < Regions; r++)
            {
                values[r * Channels] = (float)random.NextDouble();
                values[r * Channels + 1] = (float)random.NextDouble();
                values[r * Channels + 2] = random.Next(0, 40);
                regionValues[r] = new Vector4(values[r * Channels], values[r * Channels + 1], values[r * Channels + 2], data.Inradius[r]);
            }
            const float fade = 0.6f, softness = FaceRegions.DefaultBoundarySoftness;

            var vertices = new Vector4[faces.Length * FaceRegions.LandmarkCount];
            var faceParams = new Vector4[faces.Length];
            for (int f = 0; f < faces.Length; f++)
            {
                FaceRunner.PackFace(f, SyntheticFace(data, faces[f].centre, faces[f].size, faces[f].angle), Vector2.one, vertices);
                faceParams[f] = new Vector4(softness, faces[f].presence, fade, faces[f].slot);
            }

            // CPU coverage with the rule of RasterizeFaces (pixel centre inside a triangle, on the face's person)
            var cover = new int[width * height];
            Array.Fill(cover, -1);
            for (int f = 0; f < faces.Length; f++)
                for (int t = 0; t < data.TriangleCount; t++)
                {
                    Vector2 a = vertices[f * FaceRegions.LandmarkCount + data.Triangles[t * 3]];
                    Vector2 b = vertices[f * FaceRegions.LandmarkCount + data.Triangles[t * 3 + 1]];
                    Vector2 c = vertices[f * FaceRegions.LandmarkCount + data.Triangles[t * 3 + 2]];
                    float area = Cross(b - a, c - a);
                    if (Mathf.Abs(area) < 1e-6f) continue;
                    int x0 = Mathf.Max(0, Mathf.FloorToInt(Mathf.Min(a.x, Mathf.Min(b.x, c.x))));
                    int x1 = Mathf.Min(width, Mathf.CeilToInt(Mathf.Max(a.x, Mathf.Max(b.x, c.x))));
                    int y0 = Mathf.Max(0, Mathf.FloorToInt(Mathf.Min(a.y, Mathf.Min(b.y, c.y))));
                    int y1 = Mathf.Min(height, Mathf.CeilToInt(Mathf.Max(a.y, Mathf.Max(b.y, c.y))));
                    for (int y = y0; y < y1; y++)
                        for (int x = x0; x < x1; x++)
                        {
                            var p = new Vector2(x + 0.5f, y + 0.5f);
                            float wa = Cross(c - b, p - b) / area, wb = Cross(a - c, p - c) / area, wc = 1f - wa - wb;
                            if (wa < -1e-4f || wb < -1e-4f || wc < -1e-4f || slotOf[y * width + x] != faces[f].slot) continue;
                            cover[y * width + x] = f;
                        }
                }

            var shader = Resources.Load<ComputeShader>("Models/Face/FaceDrField");
            int rasterize = shader.FindKernel("RasterizeFaces"), shade = shader.FindKernel("ShadeFaces");
            var buffers = new List<ComputeBuffer>();
            ComputeBuffer Make<T>(T[] array, int stride, int count = -1) where T : struct
            {
                var buffer = new ComputeBuffer(count < 0 ? array.Length : count, stride);
                buffer.SetData(array);
                buffers.Add(buffer);
                return buffer;
            }
            try
            {
                var ids = new uint[width * height];
                Array.Fill(ids, uint.MaxValue);
                var idsBuffer = Make(ids, 4);
                var fieldBuffer = Make(initial, 16);
                shader.SetInt("Width", width);
                shader.SetInt("Height", height);
                shader.SetInt("NumObjects", 2);
                shader.SetInt("PersonClass", BodyParts.PersonClassId);
                shader.SetInt("NumFaces", faces.Length);
                shader.SetInt("TriangleCount", data.TriangleCount);
                shader.SetInt("AtlasSize", data.AtlasSize);
                var segmentationBuffer = Make(segmentation, 8);
                var slotsBuffer = Make(new[] { 0, 1 }, 4);
                var verticesBuffer = Make(vertices, 16);
                var paramsBuffer = Make(faceParams, 16);
                var uvBuffer = Make(data.VertexUv, 8, FaceRegions.LandmarkCount);
                var trianglesBuffer = Make(data.Triangles, 4);
                foreach (int kernel in new[] { rasterize, shade })
                {
                    shader.SetBuffer(kernel, "Segmentation", segmentationBuffer);
                    shader.SetBuffer(kernel, "ObjectSlot", slotsBuffer);
                    shader.SetBuffer(kernel, "FaceVertices", verticesBuffer);
                    shader.SetBuffer(kernel, "FaceParams", paramsBuffer);
                    shader.SetBuffer(kernel, "VertexUv", uvBuffer);
                    shader.SetBuffer(kernel, "Triangles", trianglesBuffer);
                    shader.SetBuffer(kernel, "FaceIds", idsBuffer);
                }
                shader.SetBuffer(shade, "RegionValues", Make(regionValues, 16));
                shader.SetBuffer(shade, "Distances", Make(data.Distances, 4));
                shader.SetBuffer(shade, "Field", fieldBuffer);
                shader.Dispatch(rasterize, Mathf.CeilToInt(data.TriangleCount / 64f), faces.Length, 1);
                shader.Dispatch(shade, Mathf.CeilToInt(width / 8f), Mathf.CeilToInt(height / 8f), 1);
                var gpu = new Vector4[width * height];
                fieldBuffer.GetData(gpu);
                idsBuffer.GetData(ids);

                var distances = new float[Regions];
                var expected = new float[Channels];
                int covered = 0, coverageMismatch = 0, leaked = 0;
                float maxDr = 0f, maxOutline = 0f;
                for (int i = 0; i < gpu.Length; i++)
                {
                    Check(ids[i] == uint.MaxValue, $"face id of pixel {i} was not cleared after shading");
                    bool marked = gpu[i].w == 1f;
                    if (cover[i] >= 0) covered++;
                    if (marked != cover[i] >= 0)
                    {
                        coverageMismatch++;
                        continue;
                    }
                    if (!marked)
                    {
                        if (gpu[i] != initial[i]) leaked++;
                        continue;
                    }
                    var f = faces[cover[i]];
                    // Inverse of the synthetic face transform: the UV the mesh interpolates at this pixel
                    var d = new Vector2(i % width + 0.5f, i / width + 0.5f) - f.centre;
                    float c = Mathf.Cos(f.angle), s = Mathf.Sin(f.angle);
                    var uv = new Vector2((c * d.x + s * d.y) / f.size + 0.5f, (-s * d.x + c * d.y) / f.size + 0.5f);
                    Evaluate(data, values, fade, uv, distances, expected);
                    for (int k = 0; k < Channels; k++) expected[k] = Mathf.Max(initial[i][k], expected[k] * f.presence);
                    maxDr = Mathf.Max(maxDr, Mathf.Max(Mathf.Abs(gpu[i].x - expected[0]), Mathf.Abs(gpu[i].y - expected[1])));
                    maxOutline = Mathf.Max(maxOutline, Mathf.Abs(gpu[i].z - expected[2]));
                }
                Check(leaked == 0, $"{leaked} pixels outside the faces changed");
                Check(covered > 5000 && coverageMismatch <= covered / 200, $"GPU face coverage differs from the CPU rasterization in {coverageMismatch} of {covered} pixels");
                Check(maxDr < 2e-3f && maxOutline < 0.05f, $"GPU face field differs from FaceRegions.Evaluate: DR {maxDr:0.0000}, outline {maxOutline:0.000} px");
                return $"GPU: field matches FaceRegions.Evaluate on {covered} face pixels (max |diff| DR {maxDr:0.00000}, outline {maxOutline:0.0000} px, " +
                       $"coverage differs in {coverageMismatch}), person and background masks respected;";
            }
            finally
            {
                foreach (var buffer in buffers) buffer.Release();
            }
        }

        private static float Cross(Vector2 a, Vector2 b) => a.x * b.y - a.y * b.x;
#endregion

#region Face runner
        private static string ValidateRunner()
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
            if (model == null || !File.Exists(ImagePath)) return "face runner check skipped (" + ModelPath + " or " + ImagePath + " missing).";

            var image = new Texture2D(2, 2);
            image.LoadImage(File.ReadAllBytes(ImagePath));
            var go = new GameObject("FaceValidation") { hideFlags = HideFlags.HideAndDontSave };
            FaceRunner runner = null;
            // Edit mode does not call Awake/OnDestroy, so the runner's own lifecycle methods are invoked explicitly
            void Lifecycle(string method) => typeof(FaceRunner).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic)?.Invoke(runner, null);
            try
            {
                runner = go.AddComponent<FaceRunner>();
                runner.ModelAsset = model;
                runner.ImageWidth = runner.OutputWidth = image.width;
                runner.ImageHeight = runner.OutputHeight = image.height;
                Lifecycle("Awake");
                if (!runner.IsPrepared) throw new Exception("FaceRunner could not prepare the model.");

                // The crop of FaceLandmarkerGpuValidation, cut by the CropFaces kernel instead of on the CPU
                var crop = new FaceRegions.Crop { CenterX = Box.x + Box.width * 0.5f, CenterY = Box.y + Box.height * 0.5f, Side = Box.width, Angle = 0f };
                runner.SetInputFrame(1, 0);
                Drive(runner.RunCrops(image, new[] { crop }));
                Check(runner.OutputFrameId == 1 && runner.PendingFaces == 1, "face inference did not finish.");
                var landmarks = new float[FaceRegions.LandmarkCount * 3];
                runner.GetResult(0, landmarks, out float presence);
                float worst = 0f;
                float scale = (float)Box.width / FaceRegions.CropSize;
                foreach (var (index, x, y) in Expected)
                {
                    float ex = Box.x + x * scale, ey = Box.y + y * scale;
                    worst = Mathf.Max(worst, Mathf.Max(Mathf.Abs(landmarks[index * 3] - ex), Mathf.Abs(landmarks[index * 3 + 1] - ey)));
                }
                Check(worst < 1f && presence > 0.95f,
                    $"face runner differs from onnxruntime: max landmark error {worst:0.00} image px, presence {presence:0.000}");
                return $"face runner on test.jpg matches onnxruntime (max landmark error {worst:0.00} image px, presence {presence:0.000}).";
            }
            finally
            {
                if (runner != null && runner.IsPrepared) Lifecycle("OnDestroy");
                UnityEngine.Object.DestroyImmediate(go);
                UnityEngine.Object.DestroyImmediate(image);
            }
        }

        /// <summary>Runs a runner coroutine to completion without the player loop, waiting for GPU readbacks</summary>
        private static void Drive(IEnumerator routine)
        {
            var stack = new Stack<IEnumerator>();
            stack.Push(routine);
            for (int guard = 0; stack.Count > 0; guard++)
            {
                if (guard > 10000) throw new Exception("face inference did not complete.");
                var top = stack.Peek();
                if (!top.MoveNext()) { stack.Pop(); continue; }
                if (top.Current is IEnumerator nested) stack.Push(nested);
                else AsyncGPUReadback.WaitAllRequests();
            }
        }
#endregion
    }
}
#endif
