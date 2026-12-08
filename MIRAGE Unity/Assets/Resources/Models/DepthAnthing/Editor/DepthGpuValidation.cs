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
using UnityEngine.UI;
using Object = UnityEngine.Object;

namespace Mirage.Validation
{
    /// <summary>
    /// GPU check of the Depth Anything 3 runner with the settings of the VR scene (DA3-SMALL-504, input 640x360, visualization on):
    ///  1. Inference Engine bug: compiling DA3 inside one FunctionalGraph throws in EinsumToMatMulPass (reported, not asserted;
    ///     when it no longer throws, DepthAnythingRunner may compile one graph again).
    ///  2. DepthAnythingRunner prepares, runs on an image and returns a finite, non-constant depth map of the mask size.
    /// Run with a graphics device (do not use -nographics):
    /// Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.DepthGpuValidation.RunBatch -logFile ...
    /// </summary>
    public static class DepthGpuValidation
    {
        private const string ModelPath = "Assets/Resources/Models/DepthAnthing/DA3-SMALL-504.onnx";
        private const string ImagePath = "Assets/Resources/Videos/test.jpg";
        private const int InputWidth = 640, InputHeight = 360, MaskWidth = 640, MaskHeight = 480;

        [MenuItem("MIRAGE/Validate/Depth Anything GPU check")]
        public static void Run()
        {
            if (!SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("Depth validation requires a compute-capable graphics device.");
            var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
            if (asset == null || !File.Exists(ImagePath)) throw new InvalidOperationException("Missing " + ModelPath + " or " + ImagePath);
            Debug.Log("PASS depth GPU: " + UpstreamBug(asset) + " " + RunRunner(asset));
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL depth GPU: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        /// <summary>The single-graph compile DepthAnythingRunner used before (normalization, padding, model, crop, resize)</summary>
        private static string UpstreamBug(ModelAsset asset)
        {
            var model = ModelLoader.Load(asset);
            int einsum = model.layers.Count(layer => layer.GetType().Name == "Einsum");
            var graph = new FunctionalGraph();
            var input = graph.AddInput(DataType.Float, new DynamicTensorShape(1, 3, 364, 644));
            var depth = Functional.Forward(model, input)[0][.., .., 0..InputHeight, 0..InputWidth];
            try
            {
                graph.Compile(Functional.Interpolate(depth, new[] { MaskHeight, MaskWidth }, mode: "linear"));
                return $"imported model has {einsum} Einsum layer(s); single-graph compile now works (Inference Engine fixed).";
            }
            catch (NullReferenceException exception) when (exception.StackTrace?.Contains("EinsumToMatMulPass") == true)
            {
                return $"imported model has {einsum} Einsum layer(s); single-graph compile still throws in EinsumToMatMulPass (workaround needed).";
            }
        }

        private static string RunRunner(ModelAsset asset)
        {
            var image = new Texture2D(2, 2);
            image.LoadImage(File.ReadAllBytes(ImagePath));
            var go = new GameObject("DepthValidation", typeof(RectTransform)) { hideFlags = HideFlags.HideAndDontSave };
            DepthAnythingRunner runner = null;
            // Edit mode does not call Awake/OnDestroy, so the runner's own lifecycle methods are invoked explicitly
            void Lifecycle(string method) => typeof(DepthAnythingRunner).GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)?.Invoke(runner, null);
            try
            {
                runner = go.AddComponent<DepthAnythingRunner>();
                runner.ModelAsset = asset;
                runner.ImageWidth = image.width;
                runner.ImageHeight = image.height;
                runner.InputWidth = InputWidth;
                runner.InputHeight = InputHeight;
                runner.OutputWidth = MaskWidth;
                runner.OutputHeight = MaskHeight;
                runner.OutputImage = go.AddComponent<RawImage>(); // exercises the visualization output as in the VR scene
                Lifecycle("Awake");
                if (!runner.IsPrepared) throw new Exception("DepthAnythingRunner could not prepare the model.");

                runner.SetInputFrame(1, 0);
                Drive(runner.RunModel(image));
                if (runner.OutputFrameId != 1) throw new Exception("depth inference did not finish.");
                if (runner.OutputTexture == null) throw new Exception("no depth visualization texture.");
                var tensor = typeof(DepthAnythingRunner).GetField("outputTensor", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(runner) as Tensor<float>;
                if (tensor == null) throw new Exception("no depth output tensor.");
                float[] depth;
                using (var cpu = tensor.ReadbackAndClone()) depth = cpu.DownloadToArray();
                if (depth.Length != MaskWidth * MaskHeight)
                    throw new Exception($"depth map has {depth.Length} values ({tensor.shape}), expected {MaskWidth}x{MaskHeight}.");
                int invalid = depth.Count(value => float.IsNaN(value) || float.IsInfinity(value));
                if (invalid > 0) throw new Exception($"depth map has {invalid} non-finite values.");
                float min = depth.Min(), max = depth.Max(), mean = depth.Average();
                if (!(max - min > 1e-4f)) throw new Exception($"depth map is constant ({min}).");
                return $"runner prepared and ran on {Path.GetFileName(ImagePath)} ({image.width}x{image.height}): depth {tensor.shape}, " +
                       $"min {min:0.###}, mean {mean:0.###}, max {max:0.###}.";
            }
            finally
            {
                if (runner != null && runner.IsPrepared) Lifecycle("OnDestroy");
                Object.DestroyImmediate(go);
                Object.DestroyImmediate(image);
            }
        }

        /// <summary>Runs a runner coroutine to completion without the player loop, waiting for GPU readbacks</summary>
        private static void Drive(IEnumerator routine)
        {
            var stack = new Stack<IEnumerator>();
            stack.Push(routine);
            for (int guard = 0; stack.Count > 0; guard++)
            {
                if (guard > 100000) throw new Exception("depth inference did not complete.");
                var top = stack.Peek();
                if (!top.MoveNext()) { stack.Pop(); continue; }
                if (top.Current is IEnumerator nested) stack.Push(nested);
                else AsyncGPUReadback.WaitAllRequests();
            }
        }
    }
}
#endif
