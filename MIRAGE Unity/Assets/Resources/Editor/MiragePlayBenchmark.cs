#if UNITY_EDITOR
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Video;

namespace Mirage.Validation
{
    /// <summary>
    /// Plays a pipeline scene in the Editor on a test video with bone DR (opacity 0.5 on every bone, so pose, whole-body, the bone field and
    /// inpainting run as in the preference study) and logs the rendered frame rate and the pipeline and inpainting update rates
    /// (<see cref="MiragePerfMonitor"/>). Batch mode renders no window, so the rates show the pipeline's own cost without VR rendering.
    /// The camera frame has the size of the scene's resolution profile (MirageResolution; in stereo the video in both eye bands). At the end
    /// it logs the detection and MI-GAN activity and saves the input and the inpainting to %TEMP%/mirage-bench-*.png.
    /// Unity -batchmode -force-d3d12 -projectPath ... -executeMethod Mirage.Validation.MiragePlayBenchmark.RunBatch [-benchScene path]
    /// [-benchSeconds 20] [-benchFps 90: frame rate cap like the headset] [-benchBudget 5: ModelRunner.FrameSchedulingBudgetMilliseconds]
    /// [-benchDisable WholeBodyRunner,...: ablation] [-benchNoRender: cameras off] -logFile ...
    /// </summary>
    [InitializeOnLoad]
    public static class MiragePlayBenchmark
    {
        private const string Flag = "MIRAGE.PlayBenchmark";
        private const string DefaultScene = "Assets/Resources/Scenes/Pipeline/VR Study.unity";
        private const string Video = "Assets/Resources/Videos/taiChi.mp4";

        static MiragePlayBenchmark()
        {
            if (!SessionState.GetBool(Flag, false)) return;
            EditorApplication.playModeStateChanged += state =>
            {
                if (state == PlayModeStateChange.EnteredEditMode) RestoreXr();
                if (state != PlayModeStateChange.EnteredPlayMode) return;
                // Fallback if XR started anyway: stop it so the benchmark neither renders to nor waits for a connected headset
                var xr = UnityEngine.XR.Management.XRGeneralSettings.Instance;
                if (xr != null && xr.Manager != null && xr.Manager.isInitializationComplete)
                {
                    xr.Manager.StopSubsystems();
                    xr.Manager.DeinitializeLoader();
                }
                // The test video replaces the headset camera; the camera API is never called
                foreach (var quest in UnityEngine.Object.FindObjectsByType<QuestPassthroughCameraInput>()) quest.enabled = false;
                var driver = new GameObject("MIRAGE play benchmark").AddComponent<Driver>();
                driver.Seconds = SessionState.GetFloat(Flag + ".seconds", 20f);
            };
        }

        [MenuItem("MIRAGE/Benchmark/Play VR Study on a test video")]
        public static void RunInteractive() => Start(DefaultScene, 20f);

        public static void RunBatch()
        {
            string scene = Argument("-benchScene") ?? DefaultScene;
            float seconds = float.TryParse(Argument("-benchSeconds"), out float s) ? s : 20f;
            Start(scene, seconds);
        }

        private static void Start(string scene, float seconds)
        {
            EditorSceneManager.OpenScene(scene);
            SessionState.SetBool(Flag, true);
            SessionState.SetFloat(Flag + ".seconds", seconds);
            DisableXr();
            EditorApplication.EnterPlaymode();
        }

        /// <summary>
        /// Keeps XR off for the benchmark's play mode. With XR on, play mode opens an OpenXR session on the Link runtime and the scene starts
        /// the headset's passthrough camera; a batch process that exits with the camera running leaves it held in the runtime, and every
        /// later start fails with XR_ERROR_RUNTIME_FAILURE until the Link app restarts. The flag is set in memory only (the asset is not
        /// marked dirty) and restored when play mode ends.
        /// </summary>
        private static void DisableXr()
        {
            var settings = UnityEditor.XR.Management.XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(BuildTargetGroup.Standalone);
            if (settings == null || !settings.InitManagerOnStart) return;
            settings.InitManagerOnStart = false;
            SessionState.SetBool(Flag + ".restoreXr", true);
        }

        private static void RestoreXr()
        {
            if (!SessionState.GetBool(Flag + ".restoreXr", false)) return;
            SessionState.EraseBool(Flag + ".restoreXr");
            var settings = UnityEditor.XR.Management.XRGeneralSettingsPerBuildTarget.XRGeneralSettingsForBuildTarget(BuildTargetGroup.Standalone);
            if (settings != null) settings.InitManagerOnStart = true;
        }

        private static string Argument(string name)
        {
            var args = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(args, name);
            return i >= 0 && i + 1 < args.Length ? args[i + 1] : null;
        }

        private sealed class Driver : MonoBehaviour
        {
            public float Seconds = 20f;

            private IEnumerator Start()
            {
                var monitor = FindAnyObjectByType<MiragePerfMonitor>(); // MiragePerfMonitor.Install creates it on play
                if (monitor == null) monitor = gameObject.AddComponent<MiragePerfMonitor>();
                monitor.ReportSeconds = 5f;
                var video = new RenderTexture(1280, 720, 0, RenderTextureFormat.ARGB32) { name = "MIRAGE benchmark video" };
                video.Create();
                var player = gameObject.AddComponent<VideoPlayer>();
                player.source = VideoSource.Url;
                player.url = new Uri(Path.GetFullPath(Video)).AbsoluteUri;
                player.renderMode = VideoRenderMode.RenderTexture;
                player.targetTexture = video;
                player.audioOutputMode = VideoAudioOutputMode.None;
                player.isLooping = true;
                player.Play();
                while (!player.isPlaying) yield return null;

                // The camera frame has the size of the scene's resolution profile (MirageResolution: in stereo both eyes stacked),
                // so the runners see the image they were prepared for. Each eye shows the centre of the video at the eye's aspect.
                var resolution = FindAnyObjectByType<MirageResolution>();
                Vector2Int size = resolution != null && resolution.isActiveAndEnabled ? resolution.Current.Image : new Vector2Int(1280, 720);
                int eyes = resolution != null && resolution.isActiveAndEnabled && resolution.Stereo ? 2 : 1;
                var target = new RenderTexture(size.x, size.y, 0, RenderTextureFormat.ARGB32) { name = "MIRAGE benchmark camera frame" };
                target.Create();
                frameSource = (video, target, eyes);
                Debug.Log($"[MIRAGE BENCH] camera frame {size.x}x{size.y}, {eyes} eye(s)");

                while (CameraInput.Instance == null) yield return null;
                var input = CameraInput.Instance;
                input.UseExternalTextureInput = true;
                input.AutoPollExternalTexture = true;
                input.StartExternalTexture(target);

                var bones = new MiragePresetBones { fade = Skeleton.DefaultFade, items = new List<MiragePresetBone>() };
                foreach (string bone in Skeleton.BoneNames) bones.items.Add(new MiragePresetBone { bone = bone, opacity = 0.5f });
                PipelineUIHandler handler = null;
                while (handler == null || !handler.ApplyBoneDr("Benchmark", bones, false))
                {
                    handler = FindAnyObjectByType<PipelineUIHandler>();
                    yield return null;
                }

                // -benchDisable WholeBodyRunner,FaceRunner: ablation, the time of a stage is the difference to the full run
                foreach (string name in (Argument("-benchDisable") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries))
                foreach (var runner in FindObjectsByType<ModelRunner>())
                    if (runner.GetType().Name == name.Trim()) { runner.IsEnabled = false; runner.enabled = false; Debug.Log($"[MIRAGE BENCH] disabled {name.Trim()}"); }

                // -benchFps 90: frame rate cap, as the headset paces frames (72, 90 or 120 Hz); the pipeline rate then shows its frame count
                if (int.TryParse(Argument("-benchFps"), out int fps)) { QualitySettings.vSyncCount = 0; Application.targetFrameRate = fps; Debug.Log($"[MIRAGE BENCH] frame rate capped at {fps}"); }

                // -benchBudget 5: ModelRunner.FrameSchedulingBudgetMilliseconds (the headset uses 5 ms while XR is active)
                if (float.TryParse(Argument("-benchBudget"), System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float budget))
                { ModelRunner.FrameSchedulingBudgetMilliseconds = budget; Debug.Log($"[MIRAGE BENCH] scheduling budget {budget} ms per frame"); }

                // -benchNoRender: cameras off, to separate the GPU time of rendering from the pipeline's
                if (Environment.GetCommandLineArgs().Contains("-benchNoRender"))
                    foreach (var cam in FindObjectsByType<Camera>()) { cam.enabled = false; Debug.Log($"[MIRAGE BENCH] camera {cam.name} off"); }

                yield return new WaitForSecondsRealtime(8f); // warm-up: shader compilation, first inference, tracking
                monitor.ResetWindow();
                monitor.LogReports = false;
                monitor.ReportSeconds = 1e6f; // one window over the whole measurement
                var migan = FindAnyObjectByType<MIGANRunner>();
                var yolo = FindAnyObjectByType<YOLOSegmentationRunner>();
                int frames = 0, framesWithCrops = 0, framesWithObjects = 0, maxObjects = 0, gpuFrames = 0;
                double gpuMs = 0;
                var timings = new FrameTiming[1];
                for (float end = Time.realtimeSinceStartup + Seconds; Time.realtimeSinceStartup < end; frames++)
                {
                    FrameTimingManager.CaptureFrameTimings();
                    if (FrameTimingManager.GetLatestTimings(1, timings) == 1 && timings[0].gpuFrameTime > 0) { gpuMs += timings[0].gpuFrameTime; gpuFrames++; }
                    if (migan != null && migan.LastCropCount > 0) framesWithCrops++;
                    if (yolo != null && yolo.NumObjDetected > 0) framesWithObjects++;
                    if (yolo != null) maxObjects = Mathf.Max(maxObjects, yolo.NumObjDetected);
                    var pipe = FindAnyObjectByType<Pipeline>();
                    if (pipe != null && frames % 97 == 0) Debug.Log("[MIRAGE BENCH] stages: " + pipe.LastStageTimes);
                    yield return null;
                }
                Debug.Log($"[MIRAGE BENCH] GPU: {(gpuFrames > 0 ? $"{gpuMs / gpuFrames:F2} ms per frame over {gpuFrames} frames, busy {gpuMs / (Seconds * 10):F0}% of the time" : "no frame timings")}");
                Debug.Log($"[MIRAGE BENCH] detections: objects in {100f * framesWithObjects / Mathf.Max(1, frames):F0}% of frames, at most {maxObjects}; " +
                          $"{FindObjectsByType<YOLOSegmentationRunner>().Length} segmentation runners");
                if (migan != null && yolo != null)
                    Debug.Log($"[MIRAGE BENCH] state: yolo {yolo.NumObjDetected} objects, labels {string.Join(",", yolo.LabelIDs.Take(yolo.NumObjDetected))}; " +
                              $"MI-GAN enabled {migan.IsEnabled}, selected {string.Join(",", (migan.SelectedClasses ?? new InpaintingSetting[0]).Select(s => s?.ClassID))}, " +
                              $"field-only {migan.PersonOnlyForFieldOpacity}, field {(migan.FieldBuffer != null)}, depth filter {migan.UseDepthFilter}, reused {migan.LastRunReusedHistory}, crops {migan.LastCropCount}");
                string crops = migan == null ? "no MI-GAN" : $"MI-GAN crops in {100f * framesWithCrops / Mathf.Max(1, frames):F0}% of frames";
                var pipeline = FindAnyObjectByType<Pipeline>();
                var source = pipeline != null ? pipeline.ActiveSourceInput : null;
                if (source != null && source.CurrentFrame != null) SavePng(source.CurrentFrame, Path.Combine(Path.GetTempPath(), "mirage-bench-input.png"));
                Debug.Log($"[MIRAGE BENCH] input: {(source == null ? "none" : source.name + (source == input ? " (benchmark video)" : " (not the benchmark video)"))}");
                if (migan != null && migan.OutputTexture != null) SavePng(migan.OutputTexture, Path.Combine(Path.GetTempPath(), "mirage-bench-inpainting.png"));
                var schedules = new System.Text.StringBuilder();
                foreach (var runner in FindObjectsByType<ModelRunner>())
                    if (runner.isActiveAndEnabled && runner.IsPrepared)
                        schedules.Append($" {runner.GetType().Name} {runner.LastScheduleMilliseconds:F1} ms;");
                Debug.Log($"[MIRAGE BENCH] {SceneManagerName()} on {SystemInfo.graphicsDeviceName}: {monitor.Summary()}; {crops}\n  last scheduling (main thread):{schedules}");
                SessionState.EraseBool(Flag);
                RestoreXr();
                if (Application.isBatchMode) EditorApplication.Exit(0);
                else EditorApplication.ExitPlaymode();
            }

            private (RenderTexture video, RenderTexture target, int eyes) frameSource;

            /// <summary>Draws the video into each eye band of the camera frame</summary>
            private void Update()
            {
                var (video, target, eyes) = frameSource;
                if (target == null) return;
                float eyeHeight = (float)target.height / eyes;
                float uvWidth = Mathf.Min(1f, target.width / eyeHeight * video.height / video.width);
                var previous = RenderTexture.active;
                RenderTexture.active = target;
                GL.PushMatrix();
                GL.LoadPixelMatrix(0, target.width, target.height, 0);
                for (int eye = 0; eye < eyes; eye++)
                    Graphics.DrawTexture(new Rect(0, eye * eyeHeight, target.width, eyeHeight), video, new Rect(0.5f - 0.5f * uvWidth, 0, uvWidth, 1), 0, 0, 0, 0);
                GL.PopMatrix();
                RenderTexture.active = previous;
            }

            private static void SavePng(Texture texture, string path)
            {
                var copy = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
                Graphics.Blit(texture, copy);
                var previous = RenderTexture.active;
                RenderTexture.active = copy;
                var image = new Texture2D(texture.width, texture.height, TextureFormat.RGBA32, false);
                image.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0);
                RenderTexture.active = previous;
                RenderTexture.ReleaseTemporary(copy);
                File.WriteAllBytes(path, image.EncodeToPNG());
                Destroy(image);
            }

            private static string SceneManagerName() => UnityEngine.SceneManagement.SceneManager.GetActiveScene().name;
        }
    }
}
#endif
