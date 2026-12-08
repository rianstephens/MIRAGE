#if UNITY_EDITOR
using System;
using System.IO;
using System.Text;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

namespace Mirage.Validation
{
    /// <summary>
    /// Runs the MediaPipe Face Landmarker ONNX (Models/Face/fetch_face_onnx.py) in Inference Engine on the GPU and checks it against
    /// onnxruntime and the Inference Engine CPU backend on the face in test.jpg; a black image must score as "no face".
    /// Run with a graphics device (do not use -nographics):
    /// Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.FaceLandmarkerGpuValidation.RunBatch -logFile ...
    /// </summary>
    public static class FaceLandmarkerGpuValidation
    {
        private const string ModelPath = "Assets/Resources/Models/Face/face_landmarker_Nx3x256x256.onnx";
        private const string ImagePath = "Assets/Resources/Videos/test.jpg";
        private const int Size = 256, Landmarks = 478;
        // Face crop in test.jpg (412 x 612), x0, y0, x1, y1 from the top left, as in fetch_face_onnx.py
        private static readonly RectInt Box = new RectInt(88, 22, 104, 104);
        // onnxruntime 1.32 (CPU) on that crop (cv2 INTER_LINEAR): landmark index, x, y in crop pixels; presence logit
        private static readonly (int index, float x, float y)[] Expected =
        {
            (1, 131.76f, 151.26f), (10, 126.02f, 72.84f), (152, 135.74f, 214.96f), (468, 104.15f, 120.38f), (473, 151.36f, 117.33f)
        };
        private const float ExpectedLogit = 5.80f;
        private const float OnnxRuntimeTolerance = 1.0f, CpuTolerance = 0.05f, LogitTolerance = 0.5f;

        [MenuItem("MIRAGE/Validate/Face landmarker GPU check")]
        public static void Run()
        {
            var asset = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
            if (asset == null) throw new InvalidOperationException("Missing " + ModelPath + " (run Models/Face/fetch_face_onnx.py)");
            var model = ModelLoader.Load(asset);
            var face = Crop(ImagePath, Box);
            var black = new float[3 * Size * Size];

            var (gpuFace, gpuLogit) = Infer(model, BackendType.GPUCompute, face);
            var (cpuFace, cpuLogit) = Infer(model, BackendType.CPU, face);
            var (_, blackLogit) = Infer(model, BackendType.GPUCompute, black);

            var report = new StringBuilder();
            bool failed = false;
            void Check(bool ok, string line) { failed |= !ok; report.AppendLine((ok ? "ok   " : "FAIL ") + line); }

            float worst = 0f;
            foreach (var (index, x, y) in Expected)
                worst = Mathf.Max(worst, Vector2.Distance(new Vector2(gpuFace[index * 3], gpuFace[index * 3 + 1]), new Vector2(x, y)));
            Check(worst <= OnnxRuntimeTolerance, $"GPU vs onnxruntime: max landmark distance {worst:0.000} px (landmarks 1, 10, 152, 468, 473)");
            Check(Mathf.Abs(gpuLogit - ExpectedLogit) <= LogitTolerance, $"GPU presence logit {gpuLogit:0.00} (onnxruntime {ExpectedLogit:0.00})");

            float cpuDiff = 0f;
            for (int i = 0; i < gpuFace.Length; i++) cpuDiff = Mathf.Max(cpuDiff, Mathf.Abs(gpuFace[i] - cpuFace[i]));
            Check(cpuDiff <= CpuTolerance, $"GPU vs CPU backend: max difference {cpuDiff:0.0000} over all {Landmarks} x 3 values (logit {cpuLogit:0.00})");
            Check(Sigmoid(gpuLogit) > 0.5f && Sigmoid(blackLogit) < 0.5f,
                  $"presence: face {Sigmoid(gpuLogit):0.000}, black image {Sigmoid(blackLogit):0.000}");

            if (failed) throw new InvalidOperationException("Face landmarker:\n" + report);
            Debug.Log("PASS face landmarker GPU:\n" + report);
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL face landmarker GPU: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static float Sigmoid(float x) => 1f / (1f + Mathf.Exp(-x));

        /// <summary>Landmarks (478 x 3, crop pixels) and presence logit for one (3, 256, 256) RGB [0, 1] input</summary>
        private static (float[] landmarks, float logit) Infer(Model model, BackendType backend, float[] chw)
        {
            using var worker = new Worker(model, backend);
            using var input = new Tensor<float>(new TensorShape(1, 3, Size, Size), chw);
            worker.Schedule(input);
            using var landmarks = (worker.PeekOutput("landmarks") as Tensor<float>).ReadbackAndClone();
            using var score = (worker.PeekOutput("score") as Tensor<float>).ReadbackAndClone();
            var values = landmarks.DownloadToArray();
            if (values.Length != Landmarks * 3) throw new InvalidOperationException($"landmarks output has shape {landmarks.shape}");
            foreach (var value in values)
                if (float.IsNaN(value) || float.IsInfinity(value)) throw new InvalidOperationException("non-finite landmark");
            return (values, score.DownloadToArray()[0]);
        }

        /// <summary>
        /// Crops the box (top-left origin) and resizes it to 256 x 256 like cv2.resize INTER_LINEAR (pixel centres aligned, edge
        /// replicated, rounded to 8 bit); returns CHW RGB in [0, 1]
        /// </summary>
        private static float[] Crop(string path, RectInt box)
        {
            var image = new Texture2D(2, 2);
            try
            {
                image.LoadImage(File.ReadAllBytes(path));
                var pixels = image.GetPixels32();
                int width = image.width, height = image.height;
                Color32 At(int x, int y) => pixels[(height - 1 - (box.y + y)) * width + box.x + x]; // rows are stored bottom-up

                var chw = new float[3 * Size * Size];
                float sx = box.width / (float)Size, sy = box.height / (float)Size;
                for (int v = 0; v < Size; v++)
                {
                    float fy = Mathf.Max(0f, (v + 0.5f) * sy - 0.5f);
                    int y0 = Mathf.Min((int)fy, box.height - 1), y1 = Mathf.Min(y0 + 1, box.height - 1);
                    float wy = fy - (int)fy;
                    for (int u = 0; u < Size; u++)
                    {
                        float fx = Mathf.Max(0f, (u + 0.5f) * sx - 0.5f);
                        int x0 = Mathf.Min((int)fx, box.width - 1), x1 = Mathf.Min(x0 + 1, box.width - 1);
                        float wx = fx - (int)fx;
                        Color32 a = At(x0, y0), b = At(x1, y0), c = At(x0, y1), d = At(x1, y1);
                        for (int ch = 0; ch < 3; ch++)
                        {
                            float top = a[ch] + (b[ch] - a[ch]) * wx, bottom = c[ch] + (d[ch] - c[ch]) * wx;
                            chw[ch * Size * Size + v * Size + u] = Mathf.Round(top + (bottom - top) * wy) / 255f;
                        }
                    }
                }
                return chw;
            }
            finally { UnityEngine.Object.DestroyImmediate(image); }
        }
    }
}
#endif
