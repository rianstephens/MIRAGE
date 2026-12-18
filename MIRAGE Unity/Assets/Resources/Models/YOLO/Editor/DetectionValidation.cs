#if UNITY_EDITOR
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks the CPU detection selection of the YOLO segmentation and pose runners (<see cref="CandidateSelector"/>).
    /// 1. Selection on synthetic rows: score order, threshold, NaN, IoU suppression, NMS-free mode, maximum count.
    /// 2. Segmentation on real frames: the runner's detections equal those of the previous graph with <c>Functional.NMS</c> (same count,
    ///    labels, scores and boxes), the instance buffer equals the previous full-resolution mask path on 99.5% of the pixels and labels
    ///    person pixels, and the inpainting crop bounds from the boxes enclose the
    ///    hole bounds the GPU marks (InpaintingMaskBuilder).
    /// 3. Pose on real frames: detections exist and their keypoints lie in their boxes. With <c>-poseReference</c> (an end-to-end pose
    ///    ONNX in Assets, as exported before Models/Pose/strip_pose_topk.py), the detections equal its top rows.
    /// Frames: uvx --with opencv-python-headless python Models/YOLO/extract_test_frames.py (writes %TEMP%/mirage-detect).
    /// Unity -batchmode -force-d3d12 -projectPath ... -executeMethod Mirage.Validation.DetectionValidation.RunBatch -logFile ...
    /// </summary>
    public static class DetectionValidation
    {
        private const string YoloPrefab = "Assets/Resources/Models/YOLO/YOLO.prefab";
        private const string PosePrefab = "Assets/Resources/Models/Pose/PoseEstimation.prefab";
        private const BindingFlags Any = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.FlattenHierarchy;

        [MenuItem("MIRAGE/Validate/Detection selection (YOLO segmentation and pose, GPU)")]
        public static void Run() => Debug.Log(Execute(null));

        public static void RunBatch()
        {
            int code = 0;
            try
            {
                var args = Environment.GetCommandLineArgs();
                int i = Array.IndexOf(args, "-poseReference");
                Debug.Log(Execute(i >= 0 && i + 1 < args.Length ? args[i + 1] : null));
            }
            catch (Exception exception) { Debug.LogError("FAIL detection selection: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static string Execute(string poseReference)
        {
            maxInstanceDifference = 0f;
            CheckSelector();
            string folder = Path.Combine(Path.GetTempPath(), "mirage-detect");
            var frames = Directory.Exists(folder) ? Directory.GetFiles(folder, "frame_*.png").OrderBy(f => f).ToArray() : Array.Empty<string>();
            if (frames.Length == 0) return "PASS detection selection: synthetic rows. SKIP real frames: run Models/YOLO/extract_test_frames.py first.";
            var created = new List<UnityEngine.Object>();
            try
            {
                // The scenes assign the ONNX files (the prefabs leave them empty)
                // Clipped letterbox and a mask size that is no multiple of the prototype grid, as MirageResolution sets them
                var yolo = Instantiate<YOLOSegmentationRunner>(YoloPrefab, "Assets/Resources/Models/YOLO/yolo26s-seg.onnx", created,
                    runner => { runner.ClipPadding = true; runner.OutputWidth = 960; runner.OutputHeight = 540; });
                var pose = Instantiate<PoseRunner>(PosePrefab, "Assets/Resources/Models/Pose/yolo26n-pose.onnx", created);
                var reference = SegmentationReference(yolo);
                Worker poseReferenceWorker = poseReference != null ? PoseReference(pose, poseReference) : null;
                int detections = 0, persons = 0, poses = 0;
                foreach (var file in frames)
                {
                    var frame = new Texture2D(2, 2);
                    created.Add(frame);
                    frame.LoadImage(File.ReadAllBytes(file));
                    detections += CompareSegmentation(yolo, reference, frame, Path.GetFileName(file), ref persons);
                    poses += CheckPose(pose, poseReferenceWorker, frame, Path.GetFileName(file));
                }
                reference.Dispose();
                poseReferenceWorker?.Dispose();
                Require(persons > 0 && poses > 0, $"the frames show no person ({persons} person detections, {poses} poses)");
                return $"PASS detection selection: synthetic rows; segmentation on {frames.Length} frames equals the Functional.NMS graph " +
                       $"({detections} detections, {persons} persons, instance buffer equals the full-resolution masks on {100f * (1f - maxInstanceDifference):F2}%+ of the pixels, box crop bounds enclose the GPU holes); {poses} poses with keypoints in their boxes" +
                       (poseReference != null ? ", equal to the end-to-end export's top rows" : " (no -poseReference: not compared to the end-to-end export)");
            }
            finally
            {
                foreach (var value in created)
                {
                    if (value is GameObject go)
                        foreach (var runner in go.GetComponents<ModelRunner>()) Call(runner, "OnDestroy");
                    UnityEngine.Object.DestroyImmediate(value);
                }
            }
        }

        private static void CheckSelector()
        {
            var selector = new CandidateSelector();
            var picked = new int[4];
            // x1, y1, x2, y2, score: rows 0 and 1 overlap (IoU 0.68), row 2 is apart, row 3 is below the threshold, row 4 is NaN
            float[] rows =
            {
                0, 0, 10, 10, 0.6f,
                1, 1, 11, 11, 0.9f,
                50, 50, 60, 60, 0.7f,
                20, 20, 30, 30, 0.1f,
                70, 70, 80, 80, float.NaN,
            };
            int n = selector.Select(rows, 5, 5, 0.25f, 0.5f, 4, picked);
            Require(n == 2 && picked[0] == 1 && picked[1] == 2, $"NMS picks rows 1 and 2 in score order (got {n}: {string.Join(",", picked.Take(n))})");
            n = selector.Select(rows, 5, 5, 0.25f, 1f, 4, picked);
            Require(n == 3 && picked[0] == 1 && picked[1] == 2 && picked[2] == 0, "NMS-free mode keeps overlapping rows in score order");
            n = selector.Select(rows, 5, 5, 0.25f, 1f, 1, picked);
            Require(n == 1 && picked[0] == 1, "the maximum count keeps the best row");
            Require(Math.Abs(CandidateSelector.Iou(rows, 0, 5) - 81f / 119f) < 1e-5f, "IoU of two offset boxes");
            Require(selector.Select(rows, 0, 5, 0.25f, 0.5f, 4, picked) == 0, "no rows, no detections");
        }

        // ----- Segmentation -----

        /// <summary>The previous dense graph: decode, Functional.NMS, gather (labels, scores, boxes cx, cy, w, h)</summary>
        private static Worker SegmentationReference(YOLOSegmentationRunner yolo)
        {
            var padding = new[] { 0, Get<int>(yolo, "pad_w"), 0, Get<int>(yolo, "pad_h") };
            var input = Get<Tensor<float>>(yolo, "inputTensor");
            var graph = new FunctionalGraph();
            var x = Functional.Pad(graph.AddInput(DataType.Float, new DynamicTensorShape(input.shape)), padding, Get<float>(yolo, "paddingValue"));
            var boxesScores = Functional.Forward(ModelLoader.Load(yolo.ModelAsset), x)[0];
            var centerToCorners = Functional.Constant(new TensorShape(4, 4), new[] { 1f, 0f, 1f, 0f, 0f, 1f, 0f, 1f, -0.5f, 0f, 0.5f, 0f, 0f, -0.5f, 0f, 0.5f });
            int classUpper = 4 + yolo.YOLOClasses;
            var boxCoords = Functional.Transpose(boxesScores[0, 0..4, ..], 0, 1);
            var allScores = boxesScores[0, 4..classUpper, ..];
            var scores = Functional.ReduceMax(allScores, 0);
            var classIds = Functional.ArgMax(allScores, 0);
            var indices = Functional.NMS(Functional.MatMul(boxCoords, centerToCorners), scores, yolo.iouThreshold, yolo.scoreThreshold);
            var coords = Functional.Gather(boxCoords, 0, Functional.BroadcastTo(Functional.Unsqueeze(indices, -1), new[] { 4 }));
            return new Worker(graph.Compile(Functional.Gather(classIds, 0, indices), Functional.Gather(scores, 0, indices), coords), BackendType.GPUCompute);
        }

        private static int CompareSegmentation(YOLOSegmentationRunner yolo, Worker reference, Texture frame, string name, ref int persons)
        {
            Drain(yolo.RunModel(frame));
            reference.Schedule(Get<Tensor<float>>(yolo, "inputTensor"));
            using var labels = (reference.PeekOutput(0) as Tensor<int>).ReadbackAndClone();
            using var scores = (reference.PeekOutput(1) as Tensor<float>).ReadbackAndClone();
            using var boxes = (reference.PeekOutput(2) as Tensor<float>).ReadbackAndClone();
            int expected = Math.Min(labels.shape[0], yolo.MaxObjects), n = yolo.NumObjDetected;
            Require(n == expected, $"{name}: {n} detections, Functional.NMS graph {expected}");
            if (n == 0) return 0;
            using var runnerBoxes = yolo.BBoxTensor.ReadbackAndClone();
            var order = Enumerable.Range(0, expected).OrderByDescending(i => scores[i]).ToArray();
            for (int i = 0; i < n; i++)
            {
                int r = order[i];
                Require(yolo.LabelIDs[i] == labels[r] && Math.Abs(yolo.Scores[i] - scores[r]) < 1e-4f, $"{name}: detection {i} label/score differ");
                for (int c = 0; c < 4; c++)
                    Require(Math.Abs(runnerBoxes[i, c] - boxes[r, c]) < 0.01f, $"{name}: detection {i} box differs ({runnerBoxes[i, c]} vs {boxes[r, c]})");
                if (yolo.LabelIDs[i] == BodyParts.PersonClassId) persons++;
            }
            CheckInstanceBuffer(yolo, runnerBoxes, name);
            CheckCropBounds(yolo, name);
            if (yolo.LabelIDs.Take(n).Contains(BodyParts.PersonClassId))
            {
                var request = AsyncGPUReadback.Request(yolo.OutputBuffer);
                request.WaitForCompletion();
                var instances = request.GetData<Vector2Int>();
                int personPixels = 0;
                for (int p = 0; p < instances.Length; p++) if (instances[p].y == BodyParts.PersonClassId) personPixels++;
                Require(personPixels > 100, $"{name}: the instance buffer labels only {personPixels} person pixels");
            }
            return n;
        }

        /// <summary>
        /// The instance buffer (bilinear logits in InstanceSegmentationShader) equals the previous path on at least 99.5% of the pixels:
        /// full-resolution masks (Interpolate, Sigmoid, threshold) and per pixel the highest mask value inside the object's box
        /// </summary>
        private static void CheckInstanceBuffer(YOLOSegmentationRunner yolo, Tensor<float> boxes, string name)
        {
            var size = Get<int[]>(yolo, "logitSize"); // prototype width, height; sampled width, height
            int protoCount = Get<Tensor<float>>(yolo, "coefsTensor").shape[1], width = yolo.OutputWidth, height = yolo.OutputHeight;
            var graph = new FunctionalGraph();
            var indices = graph.AddInput(DataType.Int, new DynamicTensorShape(-1));
            var coefs = graph.AddInput(DataType.Float, new DynamicTensorShape(-1, protoCount));
            var prototypes = graph.AddInput(DataType.Float, new DynamicTensorShape(protoCount, -1));
            var picked = Functional.Gather(coefs, 0, Functional.BroadcastTo(Functional.Unsqueeze(indices, -1), new[] { protoCount }));
            var masks = Functional.Reshape(Functional.MatMul(picked, prototypes), new[] { -1, 1, size[1], size[0] })[.., .., 0..size[3], 0..size[2]];
            masks = Functional.Sigmoid(Functional.Interpolate(masks, new[] { height, width }, mode: "linear"));
            masks = Functional.Where(Functional.Greater(masks, Functional.Constant(yolo.maskThreshold)), masks, Functional.Constant(0f));
            using var worker = new Worker(graph.Compile(masks), BackendType.GPUCompute);
            worker.Schedule(Get<Tensor<int>>(yolo, "indicesTensor"), Get<Tensor<float>>(yolo, "coefsTensor"), Get<Tensor<float>>(yolo, "protosTensor"));
            using var reference = (worker.PeekOutput(0) as Tensor<float>).ReadbackAndClone();
            var request = AsyncGPUReadback.Request(yolo.OutputBuffer);
            request.WaitForCompletion();
            var instances = request.GetData<Vector2Int>();
            var scale = Get<Vector2>(yolo, "boxScale");
            int n = yolo.NumObjDetected, differing = 0;
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            {
                float best = 0f;
                int winner = -1;
                for (int o = 0; o < n; o++)
                {
                    float cx = boxes[o, 0] * scale.x, cy = boxes[o, 1] * scale.y, w = boxes[o, 2] * scale.x, h = boxes[o, 3] * scale.y;
                    if (x < Mathf.Floor(cx - 0.5f * w) || x >= Mathf.Ceil(cx + 0.5f * w) || y < Mathf.Floor(cy - 0.5f * h) || y >= Mathf.Ceil(cy + 0.5f * h)) continue;
                    float value = reference[o, 0, y, x];
                    if (value > best) { best = value; winner = o; }
                }
                if (instances[y * width + x].x != winner) differing++;
            }
            float share = (float)differing / (width * height);
            Require(share <= 0.005f, $"{name}: the instance buffer differs from the full-resolution masks on {100f * share:F2}% of the pixels");
            maxInstanceDifference = Mathf.Max(maxInstanceDifference, share);
        }

        private static float maxInstanceDifference;

        /// <summary>The crop bounds from the boxes (InpaintingMaskBuilder.PixelBounds) enclose the hole bounds the GPU marks</summary>
        private static void CheckCropBounds(YOLOSegmentationRunner yolo, string name)
        {
            using var masks = new InpaintingMaskBuilder(yolo.MaxObjects);
            Drain(masks.Build(yolo, null, new[] { new InpaintingSetting(BodyParts.PersonClassId, 0, 100) }, false, 3, 2));
            var request = AsyncGPUReadback.Request(Get<ComputeBuffer>(masks, "boundsBuffer"), yolo.NumObjDetected * 5 * sizeof(uint), 0);
            request.WaitForCompletion();
            var bounds = request.GetData<uint>();
            int holes = 0;
            for (int i = 0; i < yolo.NumObjDetected; i++)
            {
                if (bounds[i * 5 + 4] == 0) continue;
                holes++;
                var hole = Rect.MinMaxRect(bounds[i * 5], bounds[i * 5 + 1], bounds[i * 5 + 2] + 1, bounds[i * 5 + 3] + 1);
                Require(masks.PixelBounds.Any(r => r.xMin <= hole.xMin && r.yMin <= hole.yMin && r.xMax >= hole.xMax && r.yMax >= hole.yMax),
                    $"{name}: hole {hole} of object {i} is outside every box crop bound ({string.Join(", ", masks.PixelBounds)})");
            }
            Require(masks.HasTargets == (yolo.LabelIDs.Take(yolo.NumObjDetected).Contains(BodyParts.PersonClassId)), $"{name}: targets without persons");
            Require(holes <= masks.PixelBounds.Count, $"{name}: {holes} holes but {masks.PixelBounds.Count} box bounds");
        }

        // ----- Pose -----

        private static Worker PoseReference(PoseRunner pose, string path)
        {
            var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(path);
            Require(asset != null, $"-poseReference {path} is not an ONNX model asset");
            var padding = new[] { 0, Get<int>(pose, "pad_w"), 0, Get<int>(pose, "pad_h") };
            var input = Get<Tensor<float>>(pose, "inputTensor");
            var graph = new FunctionalGraph();
            var x = Functional.Pad(graph.AddInput(DataType.Float, new DynamicTensorShape(input.shape)), padding, PoseRunner.LetterboxValue);
            return new Worker(graph.Compile(Functional.Forward(ModelLoader.Load(asset), x)[0][0, .., ..]), BackendType.GPUCompute);
        }

        private static int CheckPose(PoseRunner pose, Worker reference, Texture frame, string name)
        {
            Drain(pose.RunModel(frame));
            var detections = Get<IList>(pose, "detections");
            foreach (var d in detections)
            {
                float x1 = Field(d, "X1"), y1 = Field(d, "Y1"), x2 = Field(d, "X2"), y2 = Field(d, "Y2");
                var keypoints = (float[])d.GetType().GetField("Keypoints").GetValue(d);
                for (int k = 0; k < Skeleton.KeypointCount; k++)
                {
                    if (keypoints[k * 3 + 2] < 0.5f) continue;
                    float kx = keypoints[k * 3], ky = keypoints[k * 3 + 1], marginX = 0.25f * (x2 - x1), marginY = 0.25f * (y2 - y1);
                    Require(kx > x1 - marginX && kx < x2 + marginX && ky > y1 - marginY && ky < y2 + marginY, $"{name}: keypoint {k} far outside its box");
                }
            }
            if (reference != null)
            {
                reference.Schedule(Get<Tensor<float>>(pose, "inputTensor"));
                using var rows = (reference.PeekOutput(0) as Tensor<float>).ReadbackAndClone(); // (300, 57), sorted by score
                float su = 1f / Get<int>(pose, "scaledWidth"), sv = 1f / Get<int>(pose, "scaledHeight");
                int expected = 0;
                for (int r = 0; r < rows.shape[0] && expected < pose.MaxDetections; r++)
                {
                    if (!(rows[r, 4] >= Mathf.Max(pose.MinScore, 1e-5f))) continue;
                    Require(expected < detections.Count, $"{name}: fewer poses than the end-to-end export");
                    var d = detections[expected];
                    Require(Math.Abs(Field(d, "Score") - rows[r, 4]) < 1e-4f && Math.Abs(Field(d, "X1") - rows[r, 0] * su) < 1e-3f &&
                            Math.Abs(Field(d, "Y2") - rows[r, 3] * sv) < 1e-3f, $"{name}: pose {expected} differs from the end-to-end export");
                    var keypoints = (float[])d.GetType().GetField("Keypoints").GetValue(d);
                    for (int k = 0; k < Skeleton.KeypointValues; k++)
                    {
                        float value = rows[r, 6 + k] * (k % 3 == 0 ? su : k % 3 == 1 ? sv : 1f);
                        Require(Math.Abs(keypoints[k] - value) < 1e-3f, $"{name}: pose {expected} keypoint value {k} differs");
                    }
                    expected++;
                }
                Require(expected == detections.Count, $"{name}: {detections.Count} poses, end-to-end export {expected}");
            }
            return detections.Count;
        }

        // ----- Helpers -----

        private static T Instantiate<T>(string prefab, string onnx, List<UnityEngine.Object> created, Action<T> configure = null) where T : ModelRunner
        {
            var go = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(prefab));
            created.Add(go);
            var runner = go.GetComponent<T>();
            if (runner.ModelAsset == null) runner.ModelAsset = AssetDatabase.LoadAssetAtPath<ModelAsset>(onnx);
            configure?.Invoke(runner);
            runner.PublishOutputToUI = false;
            if (runner is PoseRunner) Call(runner, "SyncWithSegmentation");
            Call(runner, "InitializeRunner");
            Require(runner.IsPrepared, $"{typeof(T).Name} did not prepare");
            return runner;
        }

        /// <summary>Runs a runner coroutine to its end, completing GPU readbacks where it waits for them</summary>
        internal static void Drain(IEnumerator routine)
        {
            var stack = new Stack<IEnumerator>();
            stack.Push(routine);
            for (int guard = 0; stack.Count > 0; guard++)
            {
                Require(guard < 100000, "a runner coroutine did not finish");
                var top = stack.Peek();
                if (!top.MoveNext()) { stack.Pop(); continue; }
                if (top.Current is IEnumerator inner) stack.Push(inner);
                else AsyncGPUReadback.WaitAllRequests();
            }
        }

        private static T Get<T>(object target, string name)
        {
            for (var type = target.GetType(); type != null; type = type.BaseType)
            {
                var field = type.GetField(name, Any);
                if (field != null) return (T)field.GetValue(target);
            }
            throw new MissingFieldException(target.GetType().Name, name);
        }

        private static float Field(object target, string name) => Convert.ToSingle(target.GetType().GetField(name).GetValue(target));

        private static void Call(object target, string name)
        {
            for (var type = target.GetType(); type != null; type = type.BaseType)
            {
                var method = type.GetMethod(name, Any, null, Type.EmptyTypes, null);
                if (method != null) { method.Invoke(target, null); return; }
            }
        }

        private static void Require(bool condition, string message)
        {
            if (!condition) throw new InvalidOperationException(message);
        }
    }
}
#endif
