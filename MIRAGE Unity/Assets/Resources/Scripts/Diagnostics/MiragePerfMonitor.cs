using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

/// <summary>
/// Logs the rendered frame rate and the pipeline update rate (each published pipeline iteration carries a new inpainting fill) every
/// <see cref="ReportSeconds"/>, with the camera frame rate and the medians of the stage times from <see cref="Pipeline"/> and
/// <see cref="MIGANRunner"/>. One monitor is created on play in every build and in the editor (<see cref="Install"/>); lines start with
/// [MIRAGE PERF] in the console and in the Player.log of a build. The camera rate is the upper bound of the pipeline rate.
/// </summary>
public class MiragePerfMonitor : MonoBehaviour
{
    [Min(1f)] public float ReportSeconds = 10f;
    public bool LogReports = true;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void Install()
    {
        var go = new GameObject("MIRAGE performance monitor");
        DontDestroyOnLoad(go);
        go.AddComponent<MiragePerfMonitor>();
    }

    public string LastReport { get; private set; } = "";

    private readonly List<double> frameMs = new List<double>();
    private readonly List<double> iterationMs = new List<double>(), modelsMs = new List<double>(), inpaintingMs = new List<double>(), maskMs = new List<double>();
    private readonly List<double> iterationFrames = new List<double>(), maskFrames = new List<double>();
    private Pipeline pipeline;
    private MIGANRunner inpainting;
    private long lastPublished = -1;
    private double windowStart;
    private int inpaintedIterations, cameraFrames;
    private long lastCameraFrame = -1;
    private float nextSearch;

    private void OnEnable() => ResetWindow();

    public void ResetWindow()
    {
        frameMs.Clear();
        iterationMs.Clear(); modelsMs.Clear(); inpaintingMs.Clear(); maskMs.Clear(); iterationFrames.Clear(); maskFrames.Clear();
        inpaintedIterations = 0;
        cameraFrames = 0;
        windowStart = Time.realtimeSinceStartupAsDouble;
        lastPublished = pipeline != null ? pipeline.PublishedFrameCount : -1;
    }

    private void Update()
    {
        if ((pipeline == null || inpainting == null) && Time.unscaledTime >= nextSearch)
        {
            nextSearch = Time.unscaledTime + 1f;
            if (pipeline == null) pipeline = FindAnyObjectByType<Pipeline>();
            if (inpainting == null) inpainting = FindAnyObjectByType<MIGANRunner>();
            if (pipeline != null) ResetWindow();
        }
        if (pipeline == null) return; // scenes without the pipeline log nothing
        frameMs.Add(Time.unscaledDeltaTime * 1000.0);
        var camera = pipeline.ActiveSourceInput;
        if (camera != null && camera.HasFrame && camera.FrameId != lastCameraFrame)
        {
            if (lastCameraFrame >= 0) cameraFrames++;
            lastCameraFrame = camera.FrameId;
        }
        if (pipeline != null && pipeline.PublishedFrameCount != lastPublished)
        {
            if (lastPublished >= 0)
            {
                iterationMs.Add(pipeline.LastIterationMilliseconds);
                iterationFrames.Add(pipeline.LastIterationFrames);
                modelsMs.Add(pipeline.LastModelsMilliseconds);
                // An iteration inpaints when MI-GAN filled crops or reused its motion-compensated fill
                if (inpainting != null && (inpainting.LastCropCount > 0 || inpainting.LastRunReusedHistory))
                {
                    inpaintedIterations++;
                    inpaintingMs.Add(pipeline.LastInpaintingMilliseconds);
                    if (inpainting != null) { maskMs.Add(inpainting.LastMaskMilliseconds); maskFrames.Add(inpainting.LastMaskFrames); }
                }
            }
            lastPublished = pipeline.PublishedFrameCount;
        }
        if (Time.realtimeSinceStartupAsDouble - windowStart < ReportSeconds) return;
        LastReport = Summary();
        if (LogReports) Debug.Log("[MIRAGE PERF] " + LastReport + "\n  last iteration: " + pipeline.LastStageTimes, this);
        ResetWindow();
    }

    /// <summary>Rates over the current window and medians of the stage times</summary>
    public string Summary()
    {
        double seconds = Math.Max(1e-3, Time.realtimeSinceStartupAsDouble - windowStart);
        return $"render {frameMs.Count / seconds:F1} fps (frame p50 {Percentile(frameMs, 0.5):F1} ms, p95 {Percentile(frameMs, 0.95):F1} ms); " +
               $"camera {cameraFrames / seconds:F1} fps; pipeline {iterationMs.Count / seconds:F1} Hz, inpainting {inpaintedIterations / seconds:F1} Hz; " +
               $"iteration p50 {Percentile(iterationMs, 0.5):F1} ms over {Percentile(iterationFrames, 0.5):F0} frames, " +
               $"models {Percentile(modelsMs, 0.5):F1} ms, inpainting {Percentile(inpaintingMs, 0.5):F1} ms " +
               $"(masks {Percentile(maskMs, 0.5):F1} ms over {Percentile(maskFrames, 0.5):F0} frames)";
    }

    private static double Percentile(List<double> values, double p)
    {
        if (values.Count == 0) return double.NaN;
        var sorted = values.OrderBy(v => v).ToList();
        return sorted[Math.Min(sorted.Count - 1, (int)Math.Floor(p * sorted.Count))];
    }
}
