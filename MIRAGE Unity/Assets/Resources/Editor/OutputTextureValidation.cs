#if UNITY_EDITOR
using System;
using System.Text;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.UI;
using Object = UnityEngine.Object;

namespace Mirage.Validation
{
    /// <summary>
    /// Renders the Output prefab (the canvas that composes the DR video for the projection) into the output texture that
    /// <see cref="MirageResolution"/> creates for each resolution profile and checks that the video fills the whole texture.
    /// The canvas has a fixed 1280x720 container; a texture with another aspect (the camera's 4:3 or 1:1) showed the video in only
    /// part of it. The coverage of a texture with the plain image size is logged for comparison.
    /// Run with a graphics device (do not use -nographics):
    /// Unity -batchmode -projectPath ... -executeMethod Mirage.Validation.OutputTextureValidation.RunBatch -logFile ...
    /// </summary>
    public static class OutputTextureValidation
    {
        private const string PrefabPath = "Assets/Resources/Prefab/Output.prefab";
        private const string AssetPath = "Assets/Resources/Projection/Pipeline Output.renderTexture";
        private const string VideoImageName = "Base";
        private const float MinimumCoverage = 0.99f;

        [MenuItem("MIRAGE/Validate/Output texture coverage")]
        public static void Run()
        {
            var asset = AssetDatabase.LoadAssetAtPath<RenderTexture>(AssetPath);
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
            if (asset == null || prefab == null) throw new InvalidOperationException("Missing " + AssetPath + " or " + PrefabPath);

            var root = (GameObject)PrefabUtility.InstantiatePrefab(prefab);
            var holder = new GameObject("MIRAGE resolution profiles");
            try
            {
                Camera camera = null;
                foreach (var candidate in root.GetComponentsInChildren<Camera>(true))
                    if (candidate.targetTexture == asset) camera = candidate;
                if (camera == null) throw new InvalidOperationException("No camera in " + PrefabPath + " renders into " + AssetPath);
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = Color.black;

                // Only the video layer, drawn plain red; the overlays are empty textures (drawn white) at runtime start
                RawImage video = null;
                foreach (var image in root.GetComponentsInChildren<RawImage>(true))
                {
                    if (image.name == VideoImageName) video = image;
                    else image.enabled = false;
                }
                if (video == null) throw new InvalidOperationException("No RawImage '" + VideoImageName + "' in " + PrefabPath);
                video.texture = Texture2D.whiteTexture;
                video.color = Color.red;
                var scaler = root.GetComponentInChildren<CanvasScaler>(true);

                var profiles = holder.AddComponent<MirageResolution>();
                float aspect = asset.width / (float)asset.height;
                var report = new StringBuilder();
                bool failed = false;
                foreach (var profile in new[] { MirageResolutionProfile.Low, MirageResolutionProfile.Medium, MirageResolutionProfile.High, MirageResolutionProfile.Ultra })
                {
                    var image = profiles.Get(profile).Image;
                    var size = MirageResolution.OutputSize(image, aspect);
                    var coverage = Coverage(camera, scaler, size, asset, out int mipCount, out bool mipFilled);
                    var imageSized = Coverage(camera, scaler, image, asset, out _, out _);
                    bool ok = coverage.x >= MinimumCoverage && coverage.y >= MinimumCoverage && size.x >= image.x && size.y >= image.y
                              && mipCount > 1 && mipFilled;
                    failed |= !ok;
                    report.AppendLine($"{(ok ? "ok  " : "FAIL")} {profile}: image {image.x}x{image.y} -> output {size.x}x{size.y}, " +
                                      $"video covers {coverage.x:P0} x {coverage.y:P0} (image-sized texture: {imageSized.x:P0} x {imageSized.y:P0}), " +
                                      $"{mipCount} mip levels, mip 1 {(mipFilled ? "generated" : "NOT generated")}");
                }
                if (failed) throw new InvalidOperationException("Output texture coverage:\n" + report);
                Debug.Log("PASS output texture coverage:\n" + report);
            }
            finally
            {
                Object.DestroyImmediate(root);
                Object.DestroyImmediate(holder);
            }
        }

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception) { Debug.LogError("FAIL output texture coverage: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }

        /// <summary>
        /// Renders into a runtime output texture (<see cref="MirageResolution.CreateOutputTexture"/>) and returns the covered fraction
        /// of its width (centre row) and height (centre column); also whether mip level 1 holds the video after the render
        /// </summary>
        private static Vector2 Coverage(Camera camera, CanvasScaler scaler, Vector2Int size, RenderTexture asset, out int mipCount, out bool mipFilled)
        {
            var target = MirageResolution.CreateOutputTexture(size, asset);
            mipCount = target.mipmapCount;
            mipFilled = false;
            var previous = RenderTexture.active;
            Texture2D pixels = null;
            RenderTexture mip = null;
            try
            {
                camera.targetTexture = target;
                // The scaler sizes the canvas from the camera target in OnEnable/Update; re-run it for this size
                if (scaler != null) { scaler.enabled = false; scaler.enabled = true; }
                Canvas.ForceUpdateCanvases();
                var request = new RenderPipeline.StandardRequest { destination = target };
                if (GraphicsSettings.currentRenderPipeline != null && RenderPipeline.SupportsRenderRequest(camera, request))
                    RenderPipeline.SubmitRenderRequest(camera, request);
                else camera.Render();

                RenderTexture.active = target;
                pixels = new Texture2D(size.x, size.y, TextureFormat.RGBA32, false);
                pixels.ReadPixels(new Rect(0, 0, size.x, size.y), 0, 0);
                pixels.Apply();
                int row = 0, column = 0;
                for (int x = 0; x < size.x; x++) if (IsVideo(pixels.GetPixel(x, size.y / 2))) row++;
                for (int y = 0; y < size.y; y++) if (IsVideo(pixels.GetPixel(size.x / 2, y))) column++;

                if (mipCount > 1)
                {
                    // Copy mip level 1 into a plain texture of its size and read its centre pixel
                    int mipWidth = Mathf.Max(1, size.x / 2), mipHeight = Mathf.Max(1, size.y / 2);
                    mip = new RenderTexture(mipWidth, mipHeight, 0, target.graphicsFormat, 0) { name = "Output coverage mip 1" };
                    mip.Create();
                    Graphics.CopyTexture(target, 0, 1, mip, 0, 0);
                    RenderTexture.active = mip;
                    var mipPixel = new Texture2D(1, 1, TextureFormat.RGBA32, false);
                    mipPixel.ReadPixels(new Rect(mipWidth / 2, mipHeight / 2, 1, 1), 0, 0);
                    mipPixel.Apply();
                    mipFilled = IsVideo(mipPixel.GetPixel(0, 0));
                    Object.DestroyImmediate(mipPixel);
                }
                return new Vector2(row / (float)size.x, column / (float)size.y);
            }
            finally
            {
                camera.targetTexture = null;
                RenderTexture.active = previous;
                if (pixels != null) Object.DestroyImmediate(pixels);
                if (mip != null) { mip.Release(); Object.DestroyImmediate(mip); }
                target.Release();
                Object.DestroyImmediate(target);
            }
        }

        private static bool IsVideo(Color color) => color.r > 0.5f && color.g < 0.25f && color.b < 0.25f;
    }
}
#endif
