#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;
using Object = UnityEngine.Object;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of the DR patch view (passthrough with only the DR patches). Run with a graphics device (do not use -nographics):
    ///  1. PatchMaskBuilder (PassthroughPatchMask.compute) against a CPU reference on synthetic layers: changed pixels, layer order
    ///     (a copy of the frame over a change restores it), copies of the frame, a layer with tint alpha 0, a half-resolution
    ///     layer, the round margin and the linear fade (PatchMaskGeometry.Coverage, itself checked by PatchMaskGeometryChecks).
    ///  2. PassthroughPatchMask.CollectLayers on a canvas: only enabled, visible RawImages above the frame with the frame's rectangle.
    ///  3. MIRAGE/FeatheredProjection with the mask: alpha follows the mask in image UV; without the mask the video is opaque.
    ///  4. HeadsetView.Effective: Passthrough and Patches need the passthrough layer.
    /// Batch mode: Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.PatchMaskValidation.RunBatch -logFile ...
    /// </summary>
    public static class PatchMaskValidation
    {
        private const int Width = 96, Height = 64, Block = 4, Margin = 2, Feather = 2;
        private const float Threshold = 0.01f;

        [MenuItem("MIRAGE/Validate/DR patch view checks (mask, layers, projection shader)")]
        public static void Run()
        {
            if (!SystemInfo.supportsComputeShaders)
                throw new InvalidOperationException("DR patch validation requires a compute-capable graphics device.");
            var created = new List<Object>();
            try
            {
                string geometry = PatchMaskGeometryChecks.Run();
                string mask = ValidateMask(created, out PatchMaskBuilder builder);
                try
                {
                    string layers = ValidateLayers(created);
                    string shader = ValidateShader(builder, created);
                    string view = ValidateView();
                    Debug.Log("PASS DR patches: " + mask + " " + layers + " " + shader + " " + view + " " + geometry);
                }
                finally { builder.Dispose(); }
            }
            finally
            {
                foreach (var item in created) if (item != null) Object.DestroyImmediate(item);
            }
        }

        [MenuItem("MIRAGE/Validate/DR patch alignment checks (lens model, depth placement)")]
        public static void RunAlignment() => Debug.Log(PatchAlignmentChecks.Run());

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL DR patches: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception(message);
        }

        private static Texture2D Texture(int width, int height, Func<int, int, Color> pixel, List<Object> created)
        {
            var texture = new Texture2D(width, height, TextureFormat.RGBA32, false, true)
                { wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
            var pixels = new Color[width * height];
            for (int y = 0; y < height; y++)
                for (int x = 0; x < width; x++)
                    pixels[y * width + x] = pixel(x, y);
            texture.SetPixels(pixels);
            texture.Apply(false, false); // stays readable for the CPU reference
            created.Add(texture);
            return texture;
        }

        private static bool Inside(int x, int y, RectInt rect) => rect.Contains(new Vector2Int(x, y));

        private static float[] Read(RenderTexture texture)
        {
            var request = AsyncGPUReadback.Request(texture, 0, TextureFormat.RFloat);
            request.WaitForCompletion();
            Check(!request.hasError, "Readback of " + texture.name + " failed");
            return request.GetData<float>().ToArray();
        }

#region Mask
        private static string ValidateMask(List<Object> created, out PatchMaskBuilder builder)
        {
            Check(PatchMaskBuilder.MaskSize(98, 64, 4) == new Vector2Int(25, 16), "MaskSize rounds up");
            var random = new System.Random(7);
            var frameColors = new Color[Width * Height];
            for (int i = 0; i < frameColors.Length; i++)
                frameColors[i] = new Color((float)random.NextDouble(), (float)random.NextDouble(), (float)random.NextDouble(), 1f);
            Color FrameAt(int x, int y) => frameColors[y * Width + x];
            Color Shifted(Color c) => new Color((c.r + 0.5f) % 1f, (c.g + 0.5f) % 1f, (c.b + 0.5f) % 1f, 1f);

            var changedRect = new RectInt(20, 12, 40, 16);    // layer 0 changes it ...
            var restoredRect = new RectInt(28, 12, 32, 16);   // ... layer 1 restores this part with a copy of the frame
            var copyRect = new RectInt(60, 40, 20, 16);       // layer 1 copies the frame over unchanged pixels
            var overlayRect = new RectInt(40, 4, 5, 4);       // layer 2 (half resolution) draws red here
            var frame = Texture(Width, Height, FrameAt, created);
            var inpainting = Texture(Width, Height, (x, y) => Inside(x, y, changedRect) ? Shifted(FrameAt(x, y)) : Color.clear, created);
            var copy = Texture(Width, Height, (x, y) => Inside(x, y, restoredRect) || Inside(x, y, copyRect) ? FrameAt(x, y) : Color.clear, created);
            var overlay = Texture(Width / 2, Height / 2, (x, y) => Inside(x, y, overlayRect) ? Color.red : Color.clear, created);
            var hidden = Texture(Width, Height, (x, y) => Shifted(FrameAt(x, y)), created); // drawn with tint alpha 0
            var layers = new Texture2D[] { inpainting, copy, overlay, hidden };
            var tints = new[] { Color.white, Color.white, Color.white, new Color(1f, 1f, 1f, 0f) };

            builder = PatchMaskBuilder.Create(Block);
            Check(builder != null, "Resources/" + PatchMaskBuilder.ShaderPath + " is missing");
            var gpu = Read(builder.Build(frame, layers, tints, Threshold, Margin, Feather));
            var size = PatchMaskBuilder.MaskSize(Width, Height, Block);
            Check(builder.UvScale == Vector2.one, "UV scale 1 for a frame of whole blocks");
            var cpu = Reference(frame, layers, tints, size);
            float worst = 0f;
            int worstIndex = 0;
            for (int i = 0; i < cpu.Length; i++)
                if (Mathf.Abs(cpu[i] - gpu[i]) > worst) { worst = Mathf.Abs(cpu[i] - gpu[i]); worstIndex = i; }
            if (worst >= 2e-3f)
            {
                var rows = new System.Text.StringBuilder();
                for (int y = size.y - 1; y >= 0; y--)
                {
                    for (int x = 0; x < size.x; x++) rows.Append(gpu[y * size.x + x] > 0.5f ? '#' : gpu[y * size.x + x] > 0f ? '+' : '.');
                    rows.Append("   ");
                    for (int x = 0; x < size.x; x++) rows.Append(cpu[y * size.x + x] > 0.5f ? '#' : cpu[y * size.x + x] > 0f ? '+' : '.');
                    rows.AppendLine();
                }
                Debug.Log("GPU (left) and CPU (right) mask, top row first:\n" + rows);
            }
            Check(worst < 2e-3f, $"GPU mask differs from the CPU reference by {worst} at texel ({worstIndex % size.x}, {worstIndex / size.x}): " +
                $"GPU {gpu[worstIndex]}, CPU {cpu[worstIndex]}");

            float At(int x, int y) => gpu[y * size.x + x];
            // Changed texels: x 5..6 (pixels 20..27), y 3..6; margin 2 and a fade over 2 texels beyond the last changed texel x = 6
            Check(At(5, 4) > 0.999f && At(8, 5) > 0.999f, "Changed texels and the margin are fully covered");
            Check(Mathf.Abs(At(9, 5) - 0.5f) < 2e-3f && At(10, 5) < 1e-3f,
                $"Fade beyond the margin is 0.5, 0 (got {At(9, 5):0.000}, {At(10, 5):0.000})");
            // (8, 8) is sqrt(8) texels from the corner texel (6, 6): in the fade of a round margin, fully covered by a square one
            float diagonal = 1f - (Mathf.Sqrt(8f) - Margin) / Feather;
            Check(Mathf.Abs(At(8, 8) - diagonal) < 2e-3f, $"Round margin at the corner: {At(8, 8):0.000}, expected {diagonal:0.000}");
            Check(At(12, 5) < 1e-3f, "Restored part (frame copy over the change) is not a patch");
            Check(At(17, 12) < 1e-3f, "Frame copy over unchanged pixels and the layer with tint alpha 0 are not patches");
            Check(At(21, 2) > 0.999f, "Half-resolution overlay is a patch");

            // Stereo frame: rows 0..7 are the left camera's image, 8..15 the right one's; the margin must not cross row 7/8
            Check(At(5, 8) > 0.999f, "Mono: the margin of the change (rows 3..6) covers row 8");
            var stereo = Read(builder.Build(frame, layers, tints, Threshold, Margin, Feather, 2));
            var stereoCpu = Reference(frame, layers, tints, size, 2);
            float stereoWorst = 0f;
            for (int i = 0; i < stereoCpu.Length; i++) stereoWorst = Mathf.Max(stereoWorst, Mathf.Abs(stereoCpu[i] - stereo[i]));
            Check(stereoWorst < 2e-3f, $"Stereo GPU mask differs from the CPU reference by {stereoWorst}");
            for (int x = 0; x < size.x; x++)
                Check(stereo[8 * size.x + x] < 1e-3f && stereo[9 * size.x + x] < 1e-3f, $"Stereo: a change in the left image covers the right image at column {x}");
            Check(stereo[4 * size.x + 5] > 0.999f, "Stereo: the change itself is still covered");
            return $"mask (GPU vs CPU {worst:0.0000}, stereo {stereoWorst:0.0000}),";
        }

        /// <summary>CPU version of PatchMaskBuilder.Build</summary>
        private static float[] Reference(Texture2D frame, Texture2D[] layers, Color[] tints, Vector2Int size, int bands = 1)
        {
            var mask = new float[size.x * size.y];
            for (int my = 0; my < size.y; my++)
                for (int mx = 0; mx < size.x; mx++)
                {
                    float difference = 0f;
                    for (int j = 0; j < Block; j++)
                        for (int i = 0; i < Block; i++)
                        {
                            int x = mx * Block + i, y = my * Block + j;
                            if (x >= Width || y >= Height) continue;
                            float u = (x + 0.5f) / Width, v = (y + 0.5f) / Height;
                            Color pixel = Bilinear(frame, u, v);
                            Color composite = pixel;
                            for (int l = 0; l < layers.Length; l++)
                            {
                                Color c = Bilinear(layers[l], u, v) * tints[l];
                                composite = Color.Lerp(composite, c, Mathf.Clamp01(c.a));
                            }
                            difference = Mathf.Max(difference, Mathf.Abs(composite.r - pixel.r), Mathf.Abs(composite.g - pixel.g), Mathf.Abs(composite.b - pixel.b));
                        }
                    mask[my * size.x + mx] = difference > Threshold ? 1f : 0f;
                }
            var coverage = new float[mask.Length];
            PatchMaskGeometry.Coverage(mask, size.x, size.y, Margin, Feather, coverage, bands);
            return coverage;
        }

        /// <summary>
        /// Bilinear sample with clamping, texel i centred at (i + 0.5) / size as on the GPU. Texture2D.GetPixelBilinear puts texel i
        /// at i / size (it returns a mix of two texels at a texel centre), so it cannot serve as the reference.
        /// </summary>
        private static Color Bilinear(Texture2D texture, float u, float v)
        {
            float x = u * texture.width - 0.5f, y = v * texture.height - 0.5f;
            int x0 = Mathf.FloorToInt(x), y0 = Mathf.FloorToInt(y);
            float fx = x - x0, fy = y - y0;
            Color At(int px, int py) => texture.GetPixel(Mathf.Clamp(px, 0, texture.width - 1), Mathf.Clamp(py, 0, texture.height - 1));
            return Color.Lerp(Color.Lerp(At(x0, y0), At(x0 + 1, y0), fx), Color.Lerp(At(x0, y0 + 1), At(x0 + 1, y0 + 1), fx), fy);
        }
#endregion

#region Layers
        private static string ValidateLayers(List<Object> created)
        {
            var texture = Texture(4, 4, (x, y) => Color.white, created);
            var canvasObject = new GameObject("Patch check canvas", typeof(RectTransform), typeof(Canvas));
            created.Add(canvasObject);
            canvasObject.GetComponent<Canvas>().renderMode = RenderMode.WorldSpace;
            canvasObject.GetComponent<RectTransform>().sizeDelta = new Vector2(160f, 90f);

            RawImage Image(string name, Transform parent, bool stretch = true)
            {
                var go = new GameObject(name, typeof(RectTransform), typeof(RawImage));
                var rect = go.GetComponent<RectTransform>();
                rect.SetParent(parent, false);
                if (stretch) { rect.anchorMin = Vector2.zero; rect.anchorMax = Vector2.one; rect.offsetMin = rect.offsetMax = Vector2.zero; }
                else rect.sizeDelta = new Vector2(10f, 10f);
                var image = go.GetComponent<RawImage>();
                image.texture = texture;
                return image;
            }

            var root = canvasObject.transform;
            Image("Below the frame", root);
            var frame = Image("Frame", root);
            var first = Image("Layer", root);
            Image("Disabled", root).enabled = false;
            Image("Inactive", root).gameObject.SetActive(false);
            Image("Small", root, false);
            Image("No texture", root).texture = null;
            Image("Invisible", root).color = new Color(1f, 1f, 1f, 0f);
            Image("Part of the texture", root).uvRect = new Rect(0f, 0f, 0.5f, 1f);
            var group = new GameObject("Group", typeof(RectTransform)).GetComponent<RectTransform>();
            group.SetParent(root, false);
            group.anchorMin = Vector2.zero; group.anchorMax = Vector2.one; group.offsetMin = group.offsetMax = Vector2.zero;
            var nested = Image("Nested layer", group);

            var result = new List<RawImage>();
            PassthroughPatchMask.CollectLayers(frame, result);
            Check(result.Count == 2 && result[0] == first && result[1] == nested,
                "Layers are the enabled, visible, full images above the frame (got " + string.Join(", ", result.ConvertAll(r => r.name)) + ")");
            for (int i = 0; i < 4; i++) Image("Extra " + i, root);
            PassthroughPatchMask.CollectLayers(frame, result);
            Check(result.Count == PatchMaskBuilder.MaxLayers && result[0] == first, "At most " + PatchMaskBuilder.MaxLayers + " layers, bottom first");
            return "layers,";
        }
#endregion

#region Shader
        private static string ValidateShader(PatchMaskBuilder builder, List<Object> created)
        {
            var shader = Shader.Find("MIRAGE/FeatheredProjection");
            Check(shader != null && !ShaderUtil.ShaderHasError(shader), "MIRAGE/FeatheredProjection compiles");
            var material = new Material(shader);
            created.Add(material);
            foreach (var property in new[] { "_MaskTex", "_UseMask", "_MaskScale" })
                Check(material.HasProperty(property), "Projection material has " + property);
            material.SetFloat("_Feather", 0f);
            // Image: red in the lower half (v < 0.5), green in the upper half, so the readback orientation does not matter
            material.mainTexture = Texture(Width, Height, (x, y) => y < Height / 2 ? Color.red : Color.green, created);

            // Mask from a change in the lower left of the image (pixels 8..23, 8..19)
            var change = new RectInt(8, 8, 16, 12);
            var frame = Texture(Width, Height, (x, y) => Color.gray, created);
            var layer = Texture(Width, Height, (x, y) => Inside(x, y, change) ? Color.white : Color.clear, created);
            builder.Build(frame, new Texture[] { layer }, new[] { Color.white }, Threshold, 1, 1);

            var masked = Render(material, builder, true, created);
            int covered = 0, coveredRight = 0, coveredGreen = 0;
            for (int i = 0; i < masked.Length; i++)
            {
                if (masked[i].a <= 0.5f) continue;
                covered++;
                if (i % Width >= Width / 2) coveredRight++;
                if (masked[i].g > masked[i].r) coveredGreen++;
            }
            Check(covered > 0, "Masked projection shows the patch");
            Check(coveredRight == 0 && coveredGreen == 0, $"Patch is in the lower left of the image (right {coveredRight}, upper {coveredGreen})");
            Check(covered < masked.Length / 4, "Masked projection is transparent outside the patch");

            var full = Render(material, builder, false, created);
            float minimum = 1f;
            foreach (var pixel in full) minimum = Mathf.Min(minimum, pixel.a);
            Check(minimum > 0.99f, "Without the mask the video is opaque (minimum alpha " + minimum + ")");
            return $"projection shader ({covered} of {masked.Length} pixels covered),";
        }

        private static Color[] Render(Material material, PatchMaskBuilder builder, bool useMask, List<Object> created)
        {
            var target = new RenderTexture(Width, Height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear) { name = "Patch check target" };
            target.Create();
            created.Add(target);
            var quad = Resources.GetBuiltinResource<Mesh>("Quad.fbx");
            var block = new MaterialPropertyBlock();
            block.SetFloat("_UseMask", useMask ? 1f : 0f);
            block.SetTexture("_MaskTex", builder.Mask);
            block.SetVector("_MaskScale", builder.UvScale);
            using (var commands = new CommandBuffer { name = "Patch check" })
            {
                commands.SetRenderTarget(target);
                commands.ClearRenderTarget(true, true, Color.clear);
                commands.SetViewProjectionMatrices(Matrix4x4.identity, Matrix4x4.identity);
                commands.DrawMesh(quad, Matrix4x4.Scale(new Vector3(2f, 2f, 1f)), material, 0, 0, block);
                Graphics.ExecuteCommandBuffer(commands);
            }
            var request = AsyncGPUReadback.Request(target, 0, TextureFormat.RGBAFloat);
            request.WaitForCompletion();
            Check(!request.hasError, "Readback of the projection failed");
            var data = request.GetData<Vector4>().ToArray();
            var pixels = new Color[data.Length];
            for (int i = 0; i < data.Length; i++) pixels[i] = data[i];
            return pixels;
        }
#endregion

        private static string ValidateView()
        {
            Check(HeadsetView.Effective(HeadsetViewMode.Patches, true) == HeadsetViewMode.Patches, "Patches with a passthrough layer");
            Check(HeadsetView.Effective(HeadsetViewMode.Patches, false) == HeadsetViewMode.Black, "Patches without a passthrough layer show black");
            Check(HeadsetView.Effective(HeadsetViewMode.Passthrough, false) == HeadsetViewMode.Black, "Passthrough without a layer shows black");
            Check(HeadsetView.Effective((HeadsetViewMode)7, true) == HeadsetViewMode.Black, "Unknown modes show black");
            return "view modes.";
        }
    }
}
#endif
