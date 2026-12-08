#if UNITY_EDITOR
using System;
using UnityEditor;
using UnityEngine;

namespace Mirage.Validation
{
    /// <summary>
    /// Effect overlays must keep the colour of the frame. The frame and the overlays are sRGB render textures (Pipeline.CreateTexture).
    /// A compute shader reads the frame as linear colour, but a random-write store keeps the value as given, and every later read
    /// decodes it again; without encoding (SegmentationCommon.hlsl, OutputColor) a redrawn pixel showed darker (linear 0.216 became 0.038).
    /// Bone-gradient opacity redraws every person pixel, so the whole person turned darker.
    /// This runs OpacityMaskSegmentationShader with opacity 1 and 0.5 on a frame filled like the Pipeline (Graphics.Blit) and compares the
    /// overlay with the frame as both are sampled for display.
    /// Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.EffectColorValidation.RunBatch -logFile ...
    /// </summary>
    public static class EffectColorValidation
    {
        private const int Size = 8;
        private const float Tolerance = 1.5f / 255f; // one 8-bit step of the stored sRGB value, at the brightest channel

        [MenuItem("MIRAGE/Validate/Effect colour round trip")]
        public static void Run()
        {
            if (!SystemInfo.supportsComputeShaders) throw new InvalidOperationException("Needs a compute-capable graphics device.");
            var source = new Texture2D(Size, Size, TextureFormat.RGBA32, false, false);
            var pixels = new Color32[Size * Size];
            for (int i = 0; i < pixels.Length; i++) pixels[i] = new Color32(128, 64, 200, 255);
            source.SetPixels32(pixels);
            source.Apply();
            var frame = Pipeline.CreateTexture(Size, Size, "Effect colour validation frame");
            var overlay = Pipeline.CreateTexture(Size, Size, "Effect colour validation overlay");
            var shader = UnityEngine.Object.Instantiate(Resources.Load<ComputeShader>("PostProcessing/Shaders/OpacityMaskSegmentationShader"));
            var segmentation = new ComputeBuffer(Size * Size, 2 * sizeof(int));
            var settings = new ComputeBuffer(1, sizeof(int) + 2 * sizeof(float) + 4 * sizeof(float) + sizeof(float)); // as PostProcessor
            var depths = new ComputeBuffer(1, sizeof(float));
            var field = new ComputeBuffer(Size * Size, 4 * sizeof(float));
            try
            {
                Graphics.Blit(source, frame); // as Pipeline fills its processing frame
                var instances = new Vector2Int[Size * Size]; // object 0, class 0 (person) everywhere
                segmentation.SetData(instances);
                depths.SetData(new[] { 1f });
                int kernel = shader.FindKernel("CSMain");
                shader.SetTexture(kernel, "Result", overlay);
                shader.SetTexture(kernel, "InputTexture", frame);
                shader.SetBuffer(kernel, "outputArray", segmentation);
                shader.SetBuffer(kernel, "selectedClasses", settings);
                shader.SetBuffer(kernel, "objectDepths", depths);
                shader.SetBuffer(kernel, "_BoneDrField", field);
                shader.SetInt("selectedClassesCount", 1);
                shader.SetInt("_UseDepthFilter", 0);
                shader.SetInt("_DepthObjectCapacity", 1);
                shader.SetInt("_BoneDrActive", 0);
                shader.SetInt("width", Size);
                shader.SetInt("height", Size);
                shader.SetInt("inputWidth", Size);
                shader.SetInt("inputHeight", Size);
                shader.SetInt("_OutputIsSrgb", overlay.sRGB ? 1 : 0);
                Color expected = Sample(frame);
                string report = $"{SystemInfo.graphicsDeviceType}, {QualitySettings.activeColorSpace}, frame sRGB {frame.sRGB}, overlay sRGB {overlay.sRGB}, " +
                                $"frame {Format(expected)}";
                foreach (float opacity in new[] { 1f, 0.5f })
                {
                    settings.SetData(new[] { new PostProcessorSettingStruct(0, new Color(1f, 1f, 1f, opacity), 0f, 100f) });
                    var previous = RenderTexture.active;
                    RenderTexture.active = overlay;
                    GL.Clear(false, true, Color.clear); // the Pipeline clears the overlays before the effects
                    RenderTexture.active = previous;
                    shader.Dispatch(kernel, 1, 1, 1);
                    Color actual = Sample(overlay);
                    report += $", opacity {opacity}: overlay {Format(actual)}";
                    if (Mathf.Abs(actual.a - opacity) > 0.01f) throw new Exception($"FAIL effect colour: alpha {actual.a} for opacity {opacity}. {report}");
                    if (Mathf.Abs(Mathf.LinearToGammaSpace(actual.r) - Mathf.LinearToGammaSpace(expected.r)) > Tolerance ||
                        Mathf.Abs(Mathf.LinearToGammaSpace(actual.g) - Mathf.LinearToGammaSpace(expected.g)) > Tolerance ||
                        Mathf.Abs(Mathf.LinearToGammaSpace(actual.b) - Mathf.LinearToGammaSpace(expected.b)) > Tolerance)
                        throw new Exception($"FAIL effect colour: the redrawn pixel differs from the frame. {report}");
                }
                Debug.Log("PASS effect colour round trip: " + report);
            }
            finally
            {
                segmentation.Release();
                settings.Release();
                depths.Release();
                field.Release();
                frame.Release();
                overlay.Release();
                UnityEngine.Object.DestroyImmediate(frame);
                UnityEngine.Object.DestroyImmediate(overlay);
                UnityEngine.Object.DestroyImmediate(source);
                UnityEngine.Object.DestroyImmediate(shader);
            }
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError(exception.Message.StartsWith("FAIL") ? exception.Message : "FAIL effect colour: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        /// <summary>Linear colour as a shader samples the texture for display (sRGB textures are decoded)</summary>
        private static Color Sample(Texture texture)
        {
            var target = new RenderTexture(Size, Size, 0, RenderTextureFormat.ARGBFloat, RenderTextureReadWrite.Linear);
            var read = new Texture2D(Size, Size, TextureFormat.RGBAFloat, false, true);
            var previous = RenderTexture.active;
            try
            {
                Graphics.Blit(texture, target);
                RenderTexture.active = target;
                read.ReadPixels(new Rect(0, 0, Size, Size), 0, 0);
                read.Apply();
                return read.GetPixel(Size / 2, Size / 2);
            }
            finally
            {
                RenderTexture.active = previous;
                target.Release();
                UnityEngine.Object.DestroyImmediate(target);
                UnityEngine.Object.DestroyImmediate(read);
            }
        }

        private static string Format(Color c) => $"({c.r:0.000}, {c.g:0.000}, {c.b:0.000}, {c.a:0.000})";
    }
}
#endif
