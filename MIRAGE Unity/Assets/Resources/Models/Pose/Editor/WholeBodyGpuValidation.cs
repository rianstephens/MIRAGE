#if UNITY_EDITOR
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Mirage.Validation
{
    /// <summary>
    /// Runs <see cref="WholeBodyRunner"/> (GPU person crop, RTMW-m in Inference Engine, SimCC decoding) on the person in test.jpg, compares
    /// the 48 used keypoints (6 foot, 42 hand) with onnxruntime (rtmw_reference.json from Models/Pose/fetch_rtmw_onnx.py) and checks that
    /// <see cref="WholeBodyRunner.Apply"/> writes the hand and foot ends to a tracked person. Run with a graphics device:
    /// Unity -batchmode -force-d3d12 -projectPath ... -executeMethod Mirage.Validation.WholeBodyGpuValidation.RunBatch [-rtmwReference PATH] -logFile ...
    /// </summary>
    public static class WholeBodyGpuValidation
    {
        private const string ModelPath = "Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx";
        private const string ImagePath = "Assets/Resources/Videos/test.jpg";
        private const float MinScore = 0.3f, MaxError = 3f, MeanError = 1.5f, ScoreTolerance = 0.05f;
        private static readonly string[] LimbNames = { "left hand", "right hand", "left foot", "right foot" };

        [MenuItem("MIRAGE/Validate/Whole-body keypoints (RTMW hands and feet, GPU)")]
        public static void Run() => Debug.Log(Validate(DefaultReference()));

        public static void RunBatch()
        {
            int code = 0;
            try
            {
                string[] args = Environment.GetCommandLineArgs();
                int i = Array.IndexOf(args, "-rtmwReference");
                Debug.Log(Validate(i >= 0 && i + 1 < args.Length ? args[i + 1] : DefaultReference()));
            }
            catch (Exception exception) { Debug.LogError("FAIL whole-body keypoints: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static string DefaultReference() => Path.Combine(Path.GetTempPath(), "mirage-rtmw", "rtmw_reference.json");

        private static void Check(bool condition, string message) { if (!condition) throw new Exception("FAIL: " + message); }

        public static string Validate(string referencePath)
        {
            var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
            Check(model != null, "missing " + ModelPath + " (uv run Models/Pose/fetch_rtmw_onnx.py)");
            Check(File.Exists(referencePath), "missing " + referencePath + " (uv run Models/Pose/fetch_rtmw_onnx.py)");
            string json = File.ReadAllText(referencePath);
            float[] Numbers(string key, string next) => Regex.Matches(Regex.Match(json, "\"" + key + "\": (.*?)" + next, RegexOptions.Singleline).Groups[1].Value,
                    @"-?\d+(\.\d+)?(e-?\d+)?").Select(m => float.Parse(m.Value, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            float[] ends = Numbers("ends", ", \"points\"");
            float[] reference = Numbers("points", "}$");
            Check(reference.Length == WholeBodyRunner.PointCount * 3 && ends.Length == 16,
                  $"reference has {reference.Length} point values and {ends.Length} end values (rerun Models/Pose/fetch_rtmw_onnx.py)");

            var image = new Texture2D(2, 2);
            image.LoadImage(File.ReadAllBytes(ImagePath));
            var go = new GameObject("WholeBodyValidation") { hideFlags = HideFlags.HideAndDontSave };
            WholeBodyRunner runner = null;
            // Edit mode does not call Awake/OnDestroy, so the runner's own lifecycle methods are invoked explicitly
            void Lifecycle(string method) => typeof(WholeBodyRunner).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic)?.Invoke(runner, null);
            try
            {
                runner = go.AddComponent<WholeBodyRunner>();
                runner.ModelAsset = model;
                Lifecycle("Awake");
                Check(runner.IsPrepared, "WholeBodyRunner could not prepare the model");

                // A tracked person whose wrists and ankles are the body joints of the reference (field = image pixels here)
                var detection = new PoseDetection { X1 = 0, Y1 = 0, X2 = image.width, Y2 = image.height, Score = 1f };
                for (int k = 0; k < Skeleton.KeypointCount; k++) detection.Keypoints[k * 3 + 2] = 1f;
                int[] joints = { Skeleton.LeftWrist, Skeleton.RightWrist, Skeleton.LeftAnkle, Skeleton.RightAnkle };
                for (int limb = 0; limb < 4; limb++)
                {
                    detection.Keypoints[joints[limb] * 3] = ends[limb * 4];
                    detection.Keypoints[joints[limb] * 3 + 1] = ends[limb * 4 + 1];
                }
                var track = (PoseTrack)Activator.CreateInstance(typeof(PoseTrack), BindingFlags.Instance | BindingFlags.NonPublic, null,
                    new object[] { detection, 0.0, 1f, 0.02f }, null);
                runner.TemporalSmoothing = false;
                runner.SetInputFrame(1, 0);
                Drive(runner.RunBoxes(image, new[] { new Rect(0, 0, image.width, image.height) }, new[] { track }));
                Check(runner.OutputFrameId == 1 && runner.PendingPersons == 1, "whole-body inference did not finish");
                var points = new float[WholeBodyRunner.PointCount * 3];
                runner.GetPoints(0, points);

                float worst = 0f, sum = 0f, scoreDiff = 0f;
                int compared = 0;
                for (int i = 0; i < WholeBodyRunner.PointCount; i++)
                {
                    scoreDiff = Mathf.Max(scoreDiff, Mathf.Abs(points[i * 3 + 2] - reference[i * 3 + 2]));
                    if (reference[i * 3 + 2] < MinScore) continue;
                    float d = Vector2.Distance(new Vector2(points[i * 3], points[i * 3 + 1]), new Vector2(reference[i * 3], reference[i * 3 + 1]));
                    worst = Mathf.Max(worst, d);
                    sum += d;
                    compared++;
                }
                float mean = compared > 0 ? sum / compared : float.NaN;
                Check(compared >= 36, $"only {compared} reference keypoints reach score {MinScore}");
                Check(worst <= MaxError && mean <= MeanError && scoreDiff <= ScoreTolerance,
                      $"keypoints differ from onnxruntime: max {worst:0.00} px, mean {mean:0.00} px over {compared}, max score difference {scoreDiff:0.000}");

                runner.Apply(new[] { track }, new Vector2(image.width, image.height), 1);
                float endError = 0f;
                for (int limb = 0; limb < 4; limb++)
                {
                    int v = limb * 3;
                    Check(track.LimbEnds[v + 2] > 0.99f, $"{LimbNames[limb]} weight {track.LimbEnds[v + 2]:0.000} (mean score above ScoreHigh)");
                    endError = Mathf.Max(endError, Vector2.Distance(new Vector2(track.LimbEnds[v], track.LimbEnds[v + 1]),
                        new Vector2(ends[limb * 4 + 2], ends[limb * 4 + 3])));
                }
                Check(endError <= 2f * MaxError, $"limb ends differ from onnxruntime by {endError:0.00} px");
                runner.Apply(new[] { track }, new Vector2(image.width, image.height), 2); // no result for frame 2: the ends fade
                Check(Mathf.Abs(track.LimbEnds[2] - runner.MissedDecay) < 1e-4f, $"missed hand weight {track.LimbEnds[2]:0.000}");

                return $"PASS whole-body keypoints: WholeBodyRunner on test.jpg matches onnxruntime on {compared} of {WholeBodyRunner.PointCount} " +
                       $"hand and foot keypoints (max {worst:0.00} px, mean {mean:0.00} px at {Mathf.Max(image.width * WholeBodyRunner.BoxPadding, image.height * WholeBodyRunner.BoxPadding * 0.75f) / WholeBodyRunner.CropWidth:0.00} " +
                       $"image px per crop px; max score difference {scoreDiff:0.000}); hand and foot ends on the track within {endError:0.00} px of " +
                       "onnxruntime with weight 1, fading when not measured.";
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
                if (guard > 10000) throw new Exception("whole-body inference did not complete");
                var top = stack.Peek();
                if (!top.MoveNext()) { stack.Pop(); continue; }
                if (top.Current is IEnumerator nested) stack.Push(nested);
                else AsyncGPUReadback.WaitAllRequests();
            }
        }
    }
}
#endif
