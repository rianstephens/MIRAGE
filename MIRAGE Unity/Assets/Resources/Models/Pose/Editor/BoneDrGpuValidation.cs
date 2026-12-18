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
    /// Real GPU checks of the bone-gradient DR. Run with a graphics device (do not use -nographics):
    ///  1. BoneDrField.compute against its CPU reference Skeleton.Evaluate on a synthetic pose (no model needed).
    ///  2. The pose model graph built by PoseRunner (letterbox, NMS, readback, coordinates) on an image, compared with the result of
    ///     onnxruntime on the same ONNX (Models/Pose/check_pose_onnx.py). Skipped if the model or image is missing.
    /// Batch mode: Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.BoneDrGpuValidation.RunBatch -logFile ...
    /// </summary>
    public static class BoneDrGpuValidation
    {
        private const string ModelPath = "Assets/Resources/Models/Pose/yolo26n-pose.onnx";
        private const string ImagePath = "Assets/Resources/Videos/test.jpg";
        // onnxruntime 1.23 (CPU) on test.jpg (412 x 612), same letterbox (top-left, grey 114): top pose, nose in UV of the image
        private const float ExpectedNoseU = 139f / 412f, ExpectedNoseV = 79f / 612f, ExpectedScore = 0.93f;

        [MenuItem("MIRAGE/Validate/Bone DR GPU and pose model check")]
        public static void Run()
        {
            if (!SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("Bone DR validation requires a compute-capable graphics device.");
            string field = ValidateField();
            string pose = ValidatePoseModel();
            Debug.Log("PASS bone DR GPU: " + field + " " + pose);
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL bone DR GPU: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static string ValidateField()
        {
            const int width = 480, height = 360;
            // Standing person facing the camera (same as Tests/BoneDrChecks.cs)
            float[] keypoints =
            {
                320, 40, .95f, 326, 35, .95f, 314, 35, .95f, 334, 40, .95f, 306, 40, .95f, 350, 80, .95f, 290, 80, .95f,
                368, 140, .95f, 272, 140, .95f, 376, 195, .95f, 264, 195, .95f, 340, 190, .95f, 300, 190, .95f,
                342, 270, .95f, 298, 270, .95f, 344, 340, .95f, 296, 340, .95f
            };
            var channels = new float[Skeleton.BoneCount * Skeleton.Channels];
            var random = new System.Random(3);
            for (int i = 0; i < channels.Length; i++) channels[i] = (i % 3 == 2) ? random.Next(0, 40) : (float)random.NextDouble();
            const float softness = 6.5f, fade = 0.6f;

            var primitives = new float[Skeleton.BoneCount * Skeleton.PrimitiveStride];
            var start = new float[Skeleton.BoneCount * Skeleton.Channels];
            var end = new float[Skeleton.BoneCount * Skeleton.Channels];
            var bones = new Vector4[Skeleton.BoneCount * PoseRunner.BoneStride];
            PoseRunner.PackPerson(keypoints, 0.25f, 0.5f, channels, 0, bones, primitives, start, end);

            // Person mask: within 10 px of a bone; everything else background. Object 0, class 0 (person).
            var segmentation = new Vector2Int[width * height];
            var mask = new bool[width * height];
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                {
                    bool person = false;
                    for (int b = 0; b < Skeleton.BoneCount && !person; b++)
                        person = Skeleton.PrimitiveDistance(x + .5f, y + .5f, primitives, b * Skeleton.PrimitiveStride) <= 10f;
                    mask[y * width + x] = person;
                    segmentation[y * width + x] = person ? new Vector2Int(0, 0) : new Vector2Int(-1, -1);
                }
            var values = new Vector4[Skeleton.BoneCount];
            for (int b = 0; b < values.Length; b++) values[b] = new Vector4(channels[b * 3], channels[b * 3 + 1], channels[b * 3 + 2], fade); // per-bone fade, the same for all here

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
                var fieldBuffer = Make(new Vector4[width * height], 16);
                shader.SetInt("Width", width);
                shader.SetInt("Height", height);
                shader.SetInt("NumObjects", 1);
                shader.SetInt("PersonClass", BodyParts.PersonClassId);
                shader.SetBuffer(kernel, "Segmentation", Make(segmentation, 8));
                shader.SetBuffer(kernel, "ObjectSlot", Make(new[] { 0 }, 4));
                shader.SetBuffer(kernel, "Bones", Make(bones, 16));
                shader.SetBuffer(kernel, "SlotParams", Make(new[] { new Vector4(softness, 1f, fade, 0f) }, 16));
                shader.SetBuffer(kernel, "BoneValues", Make(values, 16));
                shader.SetBuffer(kernel, "Field", fieldBuffer);
                shader.Dispatch(kernel, Mathf.CeilToInt(width / 8f), Mathf.CeilToInt(height / 8f), 1);
                var gpu = new Vector4[width * height];
                fieldBuffer.GetData(gpu);

                float maxDr = 0f, maxOutline = 0f;
                var cpu = new float[Skeleton.Channels];
                for (int i = 0; i < gpu.Length; i++)
                {
                    if (!mask[i])
                    {
                        if (gpu[i] != Vector4.zero) throw new Exception($"background pixel {i} has bone DR {gpu[i]}");
                        continue;
                    }
                    Skeleton.Evaluate(i % width + .5f, i / width + .5f, primitives, 0, softness, fade, channels, start, end, cpu);
                    maxDr = Mathf.Max(maxDr, Mathf.Max(Mathf.Abs(gpu[i].x - cpu[0]), Mathf.Abs(gpu[i].y - cpu[1])));
                    maxOutline = Mathf.Max(maxOutline, Mathf.Abs(gpu[i].z - cpu[2]));
                    if (gpu[i].w != 1f) throw new Exception($"person pixel {i} is not marked");
                }
                if (maxDr > 2e-3f || maxOutline > 0.05f)
                    throw new Exception($"GPU field differs from the CPU reference: DR {maxDr:0.0000}, outline {maxOutline:0.000} px");
                return $"field matches CPU reference (max |diff| DR {maxDr:0.00000}, outline {maxOutline:0.0000} px);";
            }
            finally
            {
                foreach (var buffer in buffers) buffer.Release();
            }
        }

        private static string ValidatePoseModel()
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
            if (model == null || !File.Exists(ImagePath)) return "pose model check skipped (" + ModelPath + " or " + ImagePath + " missing).";

            var image = new Texture2D(2, 2);
            image.LoadImage(File.ReadAllBytes(ImagePath));
            var go = new GameObject("PoseValidation") { hideFlags = HideFlags.HideAndDontSave };
            PoseRunner runner = null;
            // Edit mode does not call Awake/OnDestroy, so the runner's own lifecycle methods are invoked explicitly
            void Lifecycle(string method) => typeof(PoseRunner).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic)?.Invoke(runner, null);
            try
            {
                runner = go.AddComponent<PoseRunner>();
                runner.ModelAsset = model;
                runner.ImageWidth = image.width;
                runner.ImageHeight = image.height;
                runner.InputWidth = runner.InputHeight = 640;
                runner.OutputWidth = image.width;
                runner.OutputHeight = image.height;
                Lifecycle("Awake");
                if (!runner.IsPrepared) throw new Exception("PoseRunner could not prepare the model.");

                runner.SetInputFrame(1, 0);
                Drive(runner.RunModel(image));
                if (runner.OutputFrameId != 1) throw new Exception("pose inference did not finish.");
                var detections = runner.PendingDetections;
                if (detections.Count == 0) throw new Exception("no pose detected in " + ImagePath);
                var top = detections[0];
                string result = $"pose model: {detections.Count} pose(s), top score {top.Score:0.00}, nose UV ({top.Keypoints[0]:0.000}, {top.Keypoints[1]:0.000}).";
                if (image.width == 412 && image.height == 612)
                {
                    float error = Mathf.Max(Mathf.Abs(top.Keypoints[0] - ExpectedNoseU), Mathf.Abs(top.Keypoints[1] - ExpectedNoseV));
                    if (error > 0.02f || Mathf.Abs(top.Score - ExpectedScore) > 0.05f)
                        throw new Exception($"pose differs from onnxruntime: {result} expected nose ({ExpectedNoseU:0.000}, {ExpectedNoseV:0.000}), score {ExpectedScore:0.00}");
                    result += " Matches onnxruntime.";
                }
                return result;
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
                if (guard > 10000) throw new Exception("pose inference did not complete.");
                var top = stack.Peek();
                if (!top.MoveNext()) { stack.Pop(); continue; }
                if (top.Current is IEnumerator nested) stack.Push(nested);
                else AsyncGPUReadback.WaitAllRequests();
            }
        }
    }
}
#endif
