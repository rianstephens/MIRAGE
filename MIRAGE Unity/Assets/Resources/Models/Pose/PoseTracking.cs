using System;
using System.Collections.Generic;

/// <summary>
/// One Euro filter: a low-pass filter whose cutoff frequency rises with the speed of the signal, so slow jitter is removed while fast
/// motion is followed with little lag. Casiez, Roussel and Vogel, "1 € Filter", CHI 2012, https://doi.org/10.1145/2207676.2208639
/// </summary>
public sealed class OneEuroFilter
{
    /// <summary>Cutoff frequency (Hz) at zero speed: lower = smoother, more lag</summary>
    public float MinCutoff;
    /// <summary>Increase of the cutoff per unit of speed: higher = less lag on fast motion</summary>
    public float Beta;
    public float DerivativeCutoff = 1f;

    private bool initialized;
    private float previous, previousDerivative;
    private double previousTime;

    public OneEuroFilter(float minCutoff, float beta)
    {
        MinCutoff = minCutoff;
        Beta = beta;
    }

    public void Reset() { initialized = false; }

    public float Filter(float value, double time)
    {
        if (!initialized)
        {
            initialized = true;
            previous = value;
            previousDerivative = 0f;
            previousTime = time;
            return value;
        }
        double dt = time - previousTime;
        if (dt <= 1e-6) return previous; // the same frame processed again (e.g. paused video after a settings change)
        previousTime = time;
        float derivative = (float)((value - previous) / dt);
        previousDerivative += (derivative - previousDerivative) * Alpha(DerivativeCutoff, dt);
        float cutoff = MinCutoff + Beta * Math.Abs(previousDerivative);
        previous += (value - previous) * Alpha(cutoff, dt);
        return previous;
    }

    private static float Alpha(float cutoff, double dt)
    {
        double tau = 1.0 / (2.0 * Math.PI * Math.Max(1e-3f, cutoff));
        return (float)(1.0 / (1.0 + tau / dt));
    }
}

/// <summary>One person detected by the pose model, coordinates in pixels of the segmentation output</summary>
public sealed class PoseDetection
{
    public float X1, Y1, X2, Y2, Score;
    /// <summary>17 x (x, y, visibility)</summary>
    public readonly float[] Keypoints = new float[Skeleton.KeypointValues];
}

/// <summary>A person followed over frames with smoothed keypoints</summary>
public sealed class PoseTrack
{
    public float X1, Y1, X2, Y2;
    /// <summary>Smoothed 17 x (x, y, visibility)</summary>
    public readonly float[] Keypoints = new float[Skeleton.KeypointValues];
    /// <summary>Measured hand and foot ends (<see cref="Skeleton.EndValues"/>, same pixels as <see cref="Keypoints"/>), set by
    /// <see cref="WholeBodyRunner"/>; weight 0 = not measured (the hand and foot bones follow the forearms and shins)</summary>
    public readonly float[] LimbEnds = new float[Skeleton.EndValues];
    /// <summary>Frames since the pose model last saw this person</summary>
    public int Missed;
    /// <summary>1 while seen, decays while missed; scales the bone DR so it fades out instead of switching off</summary>
    public float Presence = 1f;

    private readonly OneEuroFilter[] filters = new OneEuroFilter[Skeleton.KeypointCount * 2 + 4];

    internal PoseTrack(PoseDetection detection, double time, float minCutoff, float beta)
    {
        for (int i = 0; i < filters.Length; i++) filters[i] = new OneEuroFilter(minCutoff, beta);
        Observe(detection, time, true, 1f);
    }

    internal void Observe(PoseDetection detection, double time, bool smoothing, float visibilityBlend)
    {
        float F(int filter, float value) => smoothing ? filters[filter].Filter(value, time) : value;
        int box = Skeleton.KeypointCount * 2;
        X1 = F(box, detection.X1); Y1 = F(box + 1, detection.Y1); X2 = F(box + 2, detection.X2); Y2 = F(box + 3, detection.Y2);
        for (int k = 0; k < Skeleton.KeypointCount; k++)
        {
            Keypoints[k * 3] = F(k * 2, detection.Keypoints[k * 3]);
            Keypoints[k * 3 + 1] = F(k * 2 + 1, detection.Keypoints[k * 3 + 1]);
            // Visibility is a probability, not a position: exponential average
            float v = detection.Keypoints[k * 3 + 2];
            Keypoints[k * 3 + 2] = smoothing ? Keypoints[k * 3 + 2] + (v - Keypoints[k * 3 + 2]) * visibilityBlend : v;
        }
        Missed = 0;
        Presence = 1f;
    }
}

/// <summary>
/// Follows the persons of the pose model over frames (greedy bounding box IoU matching) and smooths their keypoints, so the bone DR
/// field does not flicker with the keypoint noise of single frames.
/// </summary>
public sealed class PoseTracker
{
    public bool Smoothing = true;
    public float MinCutoff = 1f;
    public float Beta = 0.02f;
    public float MatchIou = 0.3f;
    public int MaxMissed = 5;
    public float PresenceDecay = 0.6f;
    /// <summary>Weight of a new visibility value in its exponential average</summary>
    public float VisibilityBlend = 0.5f;

    public List<PoseTrack> Tracks { get; } = new List<PoseTrack>();

    public void Reset() { Tracks.Clear(); }

    /// <summary>Frame without a pose result: every person keeps its last pose and fades out</summary>
    public void MarkAllMissed()
    {
        for (int i = Tracks.Count - 1; i >= 0; i--) Miss(i);
    }

    public void Update(IReadOnlyList<PoseDetection> detections, double time)
    {
        var pairs = new List<(float iou, int track, int detection)>();
        for (int t = 0; t < Tracks.Count; t++)
            for (int d = 0; d < detections.Count; d++)
            {
                var a = Tracks[t]; var b = detections[d];
                float iou = PoseMatching.Iou(a.X1, a.Y1, a.X2, a.Y2, b.X1, b.Y1, b.X2, b.Y2);
                if (iou >= MatchIou) pairs.Add((iou, t, d));
            }
        pairs.Sort((x, y) => y.iou.CompareTo(x.iou));
        var trackUsed = new bool[Tracks.Count];
        var detectionUsed = new bool[detections.Count];
        foreach (var pair in pairs)
        {
            if (trackUsed[pair.track] || detectionUsed[pair.detection]) continue;
            trackUsed[pair.track] = detectionUsed[pair.detection] = true;
            Tracks[pair.track].Observe(detections[pair.detection], time, Smoothing, VisibilityBlend);
        }
        for (int t = Tracks.Count - 1; t >= 0; t--)
            if (!trackUsed[t]) Miss(t);
        for (int d = 0; d < detections.Count; d++)
            if (!detectionUsed[d]) Tracks.Add(new PoseTrack(detections[d], time, MinCutoff, Beta));
    }

    private void Miss(int index)
    {
        var track = Tracks[index];
        track.Missed++;
        track.Presence *= PresenceDecay;
        if (track.Missed > MaxMissed) Tracks.RemoveAt(index);
    }
}

public static class PoseMatching
{
    public static float Iou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2)
    {
        float w = Math.Min(ax2, bx2) - Math.Max(ax1, bx1);
        float h = Math.Min(ay2, by2) - Math.Max(ay1, by1);
        if (w <= 0f || h <= 0f) return 0f;
        float intersection = w * h;
        float union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection;
        return union > 0f ? intersection / union : 0f;
    }

    /// <summary>
    /// Assigns pose tracks to the person instances of the segmentation by greedy bounding box IoU.
    /// </summary>
    /// <param name="boxes">Segmentation boxes (centre x, centre y, width, height), same pixel space as the tracks</param>
    /// <param name="objectToTrack">Receives the track index per object, -1 if none</param>
    /// <returns>Number of assigned persons (at most <paramref name="maxMatches"/>)</returns>
    public static int AssignToInstances(IReadOnlyList<PoseTrack> tracks, float[] boxes, int[] labels, int count, int personClass,
        float minIou, int maxMatches, int[] objectToTrack)
    {
        count = Math.Min(count, Math.Min(objectToTrack.Length, Math.Min(labels.Length, boxes.Length / 4)));
        for (int i = 0; i < objectToTrack.Length; i++) objectToTrack[i] = -1;
        var pairs = new List<(float iou, int track, int obj)>();
        for (int i = 0; i < count; i++)
        {
            if (labels[i] != personClass) continue;
            float x1 = boxes[i * 4] - boxes[i * 4 + 2] * 0.5f, y1 = boxes[i * 4 + 1] - boxes[i * 4 + 3] * 0.5f;
            float x2 = x1 + boxes[i * 4 + 2], y2 = y1 + boxes[i * 4 + 3];
            for (int t = 0; t < tracks.Count; t++)
            {
                float iou = Iou(tracks[t].X1, tracks[t].Y1, tracks[t].X2, tracks[t].Y2, x1, y1, x2, y2);
                if (iou >= minIou) pairs.Add((iou, t, i));
            }
        }
        pairs.Sort((a, b) => b.iou.CompareTo(a.iou));
        var trackUsed = new bool[tracks.Count];
        int matches = 0;
        foreach (var pair in pairs)
        {
            if (matches >= maxMatches) break;
            if (trackUsed[pair.track] || objectToTrack[pair.obj] >= 0) continue;
            trackUsed[pair.track] = true;
            objectToTrack[pair.obj] = pair.track;
            matches++;
        }
        return matches;
    }
}
