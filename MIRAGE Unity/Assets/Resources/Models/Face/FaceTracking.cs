using System;
using System.Collections.Generic;

/// <summary>The face of one tracked person (<see cref="PoseTrack"/>) with smoothed landmarks in image pixels</summary>
public sealed class FaceTrack
{
    public readonly PoseTrack Owner;
    /// <summary>Smoothed LandmarkCount x (x, y, z) in image pixels (z on the same scale, smaller is closer)</summary>
    public readonly float[] Landmarks = new float[FaceRegions.LandmarkCount * 3];
    /// <summary>Unsmoothed landmarks of the last frame in which the face was found; they define the crop of the next frame</summary>
    public readonly float[] RawLandmarks = new float[FaceRegions.LandmarkCount * 3];
    /// <summary>True once the face was found; false again while it is missed (the crop then comes from the pose)</summary>
    public bool Found;
    /// <summary>True if <see cref="Landmarks"/> hold a face (it was found at least once)</summary>
    public bool HasLandmarks;
    public int Missed;
    /// <summary>1 while found, decays while missed; scales the face DR so it fades out instead of switching off</summary>
    public float Presence;

    private readonly OneEuroFilter[] filters = new OneEuroFilter[FaceRegions.LandmarkCount * 3];

    internal FaceTrack(PoseTrack owner, float minCutoff, float beta)
    {
        Owner = owner;
        for (int i = 0; i < filters.Length; i++) filters[i] = new OneEuroFilter(minCutoff, beta);
    }

    internal void Observe(float[] landmarks, int offset, double time, bool smoothing, float minCutoff, float beta)
    {
        for (int i = 0; i < Landmarks.Length; i++)
        {
            float value = landmarks[offset + i];
            RawLandmarks[i] = value;
            var filter = filters[i];
            filter.MinCutoff = minCutoff;
            filter.Beta = beta;
            Landmarks[i] = smoothing ? filter.Filter(value, time) : value;
        }
        Found = HasLandmarks = true;
        Missed = 0;
        Presence = 1f;
    }

    /// <summary>The smoothed landmarks follow the face again from scratch (after it was lost)</summary>
    internal void ResetFilters()
    {
        foreach (var filter in filters) filter.Reset();
    }
}

/// <summary>A face crop to run the landmark model on</summary>
public struct FaceRequest
{
    public FaceTrack Track;
    public FaceRegions.Crop Crop;
}

/// <summary>
/// Follows the faces of the tracked persons (one per <see cref="PoseTrack"/>): plans the crop of every face for the next model run
/// (from its landmarks, else from the nose and eyes of the pose, as MediaPipe tracks faces) and smooths the landmarks with a One Euro
/// filter, so the face DR does not flicker with the landmark noise of single frames.
/// </summary>
public sealed class FaceTracker
{
    public bool Smoothing = true;
    public float MinCutoff = 1f;
    public float Beta = 0.02f;
    public int MaxMissed = 5;
    public float PresenceDecay = 0.6f;

    public List<FaceTrack> Tracks { get; } = new List<FaceTrack>();

    public void Reset() { Tracks.Clear(); }

    /// <summary>
    /// Crops of up to <paramref name="maxFaces"/> faces. Faces of persons that are no longer tracked are dropped.
    /// </summary>
    /// <param name="poses">Tracked persons, keypoints in pixels of the segmentation output</param>
    /// <param name="toImageX">Scale from segmentation output pixels to image pixels</param>
    /// <param name="minConfidence">Visibility of nose and eyes needed to start a face from a pose</param>
    public void Plan(IReadOnlyList<PoseTrack> poses, float toImageX, float toImageY, float minConfidence, int maxFaces, List<FaceRequest> requests)
    {
        requests.Clear();
        for (int i = Tracks.Count - 1; i >= 0; i--)
        {
            bool alive = false;
            foreach (var pose in poses) alive |= ReferenceEquals(pose, Tracks[i].Owner);
            if (!alive) Tracks.RemoveAt(i);
        }

        var keypoints = new float[Skeleton.KeypointValues];
        foreach (var pose in poses)
        {
            if (pose.Missed > 0) continue; // the person was not seen in the last frame: keep its face, but do not look for it
            var track = Find(pose);
            FaceRegions.Crop crop;
            float x1 = pose.X1 * toImageX, y1 = pose.Y1 * toImageY, x2 = pose.X2 * toImageX, y2 = pose.Y2 * toImageY;
            bool tracked = track != null && track.Found;
            if (tracked)
            {
                crop = FaceRegions.CropFromLandmarks(track.RawLandmarks);
                // A crop that left the person (e.g. it followed another face) starts again from the pose
                tracked = crop.CenterX >= x1 && crop.CenterX <= x2 && crop.CenterY >= y1 && crop.CenterY <= y2;
            }
            else crop = default;
            if (!tracked)
            {
                for (int k = 0; k < Skeleton.KeypointCount; k++)
                {
                    keypoints[k * 3] = pose.Keypoints[k * 3] * toImageX;
                    keypoints[k * 3 + 1] = pose.Keypoints[k * 3 + 1] * toImageY;
                    keypoints[k * 3 + 2] = pose.Keypoints[k * 3 + 2];
                }
                if (!FaceRegions.CropFromPose(keypoints, minConfidence, out crop)) continue;
            }
            if (track == null)
            {
                track = new FaceTrack(pose, MinCutoff, Beta);
                Tracks.Add(track);
            }
            requests.Add(new FaceRequest { Track = track, Crop = crop });
        }
        // Largest (closest) faces first
        requests.Sort((a, b) => b.Crop.Side.CompareTo(a.Crop.Side));
        if (requests.Count > maxFaces) requests.RemoveRange(maxFaces, requests.Count - maxFaces);
    }

    public FaceTrack Find(PoseTrack pose)
    {
        foreach (var track in Tracks) if (ReferenceEquals(track.Owner, pose)) return track;
        return null;
    }

    /// <summary>
    /// Results of the model run for <paramref name="requests"/>: landmarks (LandmarkCount x 3 per request, image pixels) and the
    /// presence probability. Faces below <paramref name="minPresence"/> and faces that were not requested count as missed.
    /// </summary>
    public void Update(List<FaceRequest> requests, float[] landmarks, float[] presence, float minPresence, double time)
    {
        var seen = new HashSet<FaceTrack>();
        for (int i = 0; i < requests.Count; i++)
        {
            var track = requests[i].Track;
            if (!Tracks.Contains(track) || !(presence[i] >= minPresence)) continue;
            if (!track.Found) track.ResetFilters();
            track.Observe(landmarks, i * FaceRegions.LandmarkCount * 3, time, Smoothing, MinCutoff, Beta);
            seen.Add(track);
        }
        for (int i = Tracks.Count - 1; i >= 0; i--)
            if (!seen.Contains(Tracks[i])) Miss(i);
    }

    /// <summary>Frame without a face result: every face keeps its last landmarks and fades out</summary>
    public void MarkAllMissed()
    {
        for (int i = Tracks.Count - 1; i >= 0; i--) Miss(i);
    }

    private void Miss(int index)
    {
        var track = Tracks[index];
        track.Found = false;
        track.Missed++;
        track.Presence *= PresenceDecay;
        if (track.Missed > MaxMissed || !track.HasLandmarks) Tracks.RemoveAt(index);
    }
}
