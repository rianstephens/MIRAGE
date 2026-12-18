#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEditor;
using Debug = UnityEngine.Debug;

namespace Mirage.Validation
{
    /// <summary>
    /// Times every ONNX model of the pipeline on the GPU (Inference Engine GPUCompute) at the input sizes the VR scenes use. For each model
    /// it reports the main-thread time to schedule all layers and the time until the output is back on the CPU (schedule plus GPU work
    /// plus a readback of the output), as medians over <see cref="Iterations"/> runs after warm-up. Run with a graphics device:
    /// Unity -batchmode -force-d3d12 -projectPath ... -executeMethod Mirage.Validation.MirageModelBenchmark.RunBatch -logFile ...
    /// </summary>
    public static class MirageModelBenchmark
    {
        private const int Warmup = 5;
        private const int Iterations = 30;

        private sealed class Case
        {
            public string Name, Path;
            public int[][] Shapes; // one shape per model input
        }

        // Sizes as configured in VR.unity / VR Study.unity: YOLO and pose letterbox 1280x720 into 640x640, depth 640x360 padded to a
        // multiple of 14, MI-GAN 512x512 crops, RTMW 256x192 person crops, face 256x256 crops (batch = persons).
        private static readonly Case[] Cases =
        {
            new Case { Name = "YOLO26s-seg (segmentation)", Path = "Assets/Resources/Models/YOLO/yolo26s-seg.onnx", Shapes = new[] { new[] { 1, 3, 640, 640 } } },
            new Case { Name = "DA3-small (depth)", Path = "Assets/Resources/Models/DepthAnthing/DA3-SMALL-504.onnx", Shapes = new[] { new[] { 1, 3, 364, 644 } } },
            new Case { Name = "MI-GAN (inpainting)", Path = "Assets/Resources/Models/MI-GAN/migan_input.onnx", Shapes = new[] { new[] { 1, 3, 512, 512 }, new[] { 1, 1, 512, 512 } } },
            new Case { Name = "YOLO26n-pose (pose; after strip_pose_topk.py without its TopK)", Path = "Assets/Resources/Models/Pose/yolo26n-pose.onnx", Shapes = new[] { new[] { 1, 3, 640, 640 } } },
            new Case { Name = "RTMW-m (hands and feet, 2 persons)", Path = "Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx", Shapes = new[] { new[] { 2, 3, 256, 192 } } },
            new Case { Name = "RTMW-m (hands and feet, 6 persons: 3 per eye in stereo)", Path = "Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx", Shapes = new[] { new[] { 6, 3, 256, 192 } } },
            new Case { Name = "Face landmarker (2 faces)", Path = "Assets/Resources/Models/Face/face_landmarker_Nx3x256x256.onnx", Shapes = new[] { new[] { 2, 3, 256, 256 } } },
        };

        [MenuItem("MIRAGE/Benchmark/Model GPU times")]
        public static void Run()
        {
            var report = new StringBuilder("MIRAGE model benchmark (GPUCompute, median of " + Iterations + " runs after " + Warmup + " warm-up runs)\n");
            report.AppendLine($"  device: {UnityEngine.SystemInfo.graphicsDeviceName}, {UnityEngine.SystemInfo.graphicsDeviceType}");
            report.AppendLine("  model | layers | schedule (main thread) ms | until output on CPU ms | p90 ms");
            // -benchModels <folder in Assets>: also time every ONNX there (e.g. cuts of a model to find a slow operator), batch 2
            var extra = Array.IndexOf(Environment.GetCommandLineArgs(), "-benchModels");
            var cases = Cases.ToList();
            if (extra >= 0)
                foreach (var path in Directory.GetFiles(Environment.GetCommandLineArgs()[extra + 1], "*.onnx").OrderBy(f => f))
                {
                    var shape = ModelLoader.Load(AssetDatabase.LoadAssetAtPath<ModelAsset>(path.Replace('\\', '/'))).inputs[0].shape;
                    cases.Add(new Case { Name = Path.GetFileNameWithoutExtension(path), Path = path.Replace('\\', '/'),
                        Shapes = new[] { Enumerable.Range(0, shape.rank).Select(i => shape.Get(i) > 0 ? shape.Get(i) : 2).ToArray() } });
                }
            foreach (var c in cases)
            {
                if (!File.Exists(c.Path)) { report.AppendLine($"  {c.Name}: SKIP, {c.Path} missing"); continue; }
                report.AppendLine("  " + Time(c));
            }
            report.AppendLine("  runner (whole RunModel: input conversion, graph, readback, CPU selection, masks) | until done ms | p90 ms");
            foreach (var (label, image, mask) in new[] { ("mono 1280x720, mask 640x360", new UnityEngine.Vector2Int(1280, 720), new UnityEngine.Vector2Int(640, 360)),
                                                         ("Ultra stereo 1728x3456, mask 1152x2304", new UnityEngine.Vector2Int(1728, 3456), new UnityEngine.Vector2Int(1152, 2304)) })
                report.AppendLine("  " + TimeSegmentationRunner(label, image, mask));
            Debug.Log(report.ToString());
        }

        /// <summary>YOLOSegmentationRunner on a test frame (DetectionValidation's frames, stacked per eye) at a MirageResolution size</summary>
        private static string TimeSegmentationRunner(string label, UnityEngine.Vector2Int image, UnityEngine.Vector2Int mask)
        {
            string file = Path.Combine(Path.GetTempPath(), "mirage-detect", "frame_2.png");
            if (!File.Exists(file)) return $"YOLO segmentation runner, {label}: SKIP, run Models/YOLO/extract_test_frames.py";
            var photo = new UnityEngine.Texture2D(2, 2);
            photo.LoadImage(File.ReadAllBytes(file));
            var frame = new UnityEngine.RenderTexture(image.x, image.y, 0);
            int eyes = image.y > image.x ? 2 : 1;
            for (int eye = 0; eye < eyes; eye++)
            {
                var band = UnityEngine.RenderTexture.GetTemporary(image.x, image.y / eyes);
                UnityEngine.Graphics.Blit(photo, band);
                UnityEngine.Graphics.CopyTexture(band, 0, 0, 0, 0, band.width, band.height, frame, 0, 0, 0, eye * band.height);
                UnityEngine.RenderTexture.ReleaseTemporary(band);
            }
            var go = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<UnityEngine.GameObject>("Assets/Resources/Models/YOLO/YOLO.prefab"));
            try
            {
                var yolo = go.GetComponent<YOLOSegmentationRunner>();
                yolo.ModelAsset = AssetDatabase.LoadAssetAtPath<ModelAsset>("Assets/Resources/Models/YOLO/yolo26s-seg.onnx");
                yolo.PublishOutputToUI = false;
                yolo.ImageWidth = image.x; yolo.ImageHeight = image.y;
                yolo.OutputWidth = mask.x; yolo.OutputHeight = mask.y;
                yolo.ClipPadding = true;
                typeof(ModelRunner).GetMethod("InitializeRunner", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic).Invoke(yolo, null);
                var total = new List<double>();
                int detections = 0;
                for (int i = 0; i < Warmup + Iterations; i++)
                {
                    var watch = Stopwatch.StartNew();
                    DetectionValidation.Drain(yolo.RunModel(frame));
                    var request = UnityEngine.Rendering.AsyncGPUReadback.Request(yolo.OutputBuffer, sizeof(int) * 2, 0); // the instance buffer is written
                    request.WaitForCompletion();
                    double done = watch.Elapsed.TotalMilliseconds;
                    detections = yolo.NumObjDetected;
                    if (i >= Warmup) total.Add(done);
                }
                typeof(YOLOSegmentationRunner).GetMethod("OnDestroy", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public)?.Invoke(yolo, null);
                return $"YOLO segmentation runner, {label}, {detections} detections | {Median(total):F2} | {Percentile(total, 0.9):F2}";
            }
            finally
            {
                UnityEngine.Object.DestroyImmediate(go);
                UnityEngine.Object.DestroyImmediate(frame);
                UnityEngine.Object.DestroyImmediate(photo);
            }
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL model benchmark: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static string Time(Case c)
        {
            var model = ModelLoader.Load(AssetDatabase.LoadAssetAtPath<ModelAsset>(c.Path));
            var inputs = c.Shapes.Select(s => new Tensor<float>(new TensorShape(s), Enumerable.Repeat(0.5f, s.Aggregate(1, (a, b) => a * b)).ToArray())).ToArray();
            using var worker = new Worker(model, BackendType.GPUCompute);
            var schedule = new List<double>();
            var total = new List<double>();
            for (int i = 0; i < Warmup + Iterations; i++)
            {
                var watch = Stopwatch.StartNew();
                worker.Schedule(inputs);
                double scheduled = watch.Elapsed.TotalMilliseconds;
                using (var output = worker.PeekOutput(0).ReadbackAndClone()) { }
                double done = watch.Elapsed.TotalMilliseconds;
                if (i < Warmup) continue;
                schedule.Add(scheduled);
                total.Add(done);
            }
            foreach (var input in inputs) input.Dispose();
            return $"{c.Name} | {model.layers.Count} | {Median(schedule):F2} | {Median(total):F2} | {Percentile(total, 0.9):F2}";
        }

        private static double Median(List<double> values) => Percentile(values, 0.5);

        private static double Percentile(List<double> values, double p)
        {
            var sorted = values.OrderBy(v => v).ToList();
            return sorted[Math.Min(sorted.Count - 1, (int)Math.Floor(p * sorted.Count))];
        }
    }
}
#endif
