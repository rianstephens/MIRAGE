using System;

/// <summary>
/// Skeleton of the bone-gradient diminished reality (see <see cref="PoseRunner"/> and <c>BoneDrField.compute</c>).
/// Pure C# (no Unity types) so the geometry can be tested outside of Unity.
///
/// Keypoints: COCO-17 order, as predicted by the Ultralytics YOLO pose models (YOLO26/YOLO11/YOLOv8 -pose).
/// Left/right refer to the depicted PERSON (COCO convention, same as the body parts in <see cref="BodyParts"/>).
///
/// Hands and feet: COCO-17 ends at the wrists and ankles, so each hand bone runs from the wrist and each foot bone from the ankle to a
/// measured end (<see cref="EndValues"/>). The ends come from the hand and foot keypoints of the optional whole-body model
/// (<see cref="WholeBodyRunner"/>, RTMW) with weight h, and otherwise from the limb direction:
/// end = lerp(wrist + <see cref="HandToForearm"/> (wrist - elbow), measured end, h), and the same with <see cref="FootToShin"/> for the feet.
///
/// Bones and the DR field
/// ----------------------
/// Every bone has a DR value v_b (opacity, blur, outline) and runs between two joints. Bones are line segments between keypoints
/// (head, arms, legs); the torso is the shoulder-hip quadrilateral split at half height into chest and belly, with the spine
/// (neck = shoulder midpoint to pelvis = hip midpoint) as their axis. The shoulders count as the neck joint, the hips as the pelvis joint.
///
/// 1. Joint value: confidence-weighted mean of the values of the bones meeting at the joint (free ends: the bone's own value).
/// 2. Along a bone (parameter t from its start to its end joint), the DR ramps from the joint value at the end to v_b at the
///    centre: value_b(t) = lerp(joint, v_b, g(min(1, u / fade))), u = 2 min(t, 1 - t), g(x) = x (2 - x).
///    fade (0.1-1) is the part of each half bone used for the ramp: 1 = the gradient runs from bone centre to bone centre. Each bone
///    has its own fade (by default all bones share the person's fade); the field stays continuous because every bone reaches the
///    joint value at its joints for any fade.
///    g has no crease at the centre (g'(1) = 0) and adjacent bones meet with the same value (and slope for equal lengths) at a joint.
/// 3. A pixel takes the value functions of the bones near it, weighted by w_b = c_b exp(-(D_b - D_min + o_b) / s) with
///    D_b = sqrt(d_b^2 + (s / 2)^2), d_b the distance to the bone (0 inside a torso half), s the boundary softness and o_b how far the
///    pixel lies beyond a shared joint of the bone along its axis (pixels past the elbow belong to the forearm, not the upper arm;
///    free ends such as the hand ends are exempt so fingers beyond them stay with the hand). At joints all value functions agree, so the blend only
///    matters where unrelated bones touch (e.g. an arm in front of the torso), where it blends over ~s.
/// The field is continuous everywhere, reaches v_b at the centre of every bone and has no hard edges. Bones without DR take part with
/// DR 0, so e.g. head 0, belly 1, legs 0 fades in over the chest and out over the hips and thighs.
///
/// <see cref="Evaluate"/> is the CPU reference of BoneDrField.compute and must be kept in sync with it.
/// </summary>
public static class Skeleton
{
    /// <summary>COCO-17 keypoints, each predicted as (x, y, visibility)</summary>
    public const int KeypointCount = 17;
    public const int KeypointValues = KeypointCount * 3;
    public const int Nose = 0, LeftEye = 1, RightEye = 2, LeftEar = 3, RightEar = 4, LeftShoulder = 5, RightShoulder = 6,
                     LeftElbow = 7, RightElbow = 8, LeftWrist = 9, RightWrist = 10, LeftHip = 11, RightHip = 12,
                     LeftKnee = 13, RightKnee = 14, LeftAnkle = 15, RightAnkle = 16;

    /// <summary>Bone indices (order of <see cref="BoneNames"/>, the GPU buffers and the UI)</summary>
    public const int Head = 0, Chest = 1, Belly = 2, LeftUpperArm = 3, RightUpperArm = 4, LeftForearm = 5, RightForearm = 6,
                     LeftThigh = 7, RightThigh = 8, LeftShin = 9, RightShin = 10, LeftHand = 11, RightHand = 12,
                     LeftFoot = 13, RightFoot = 14;
    public const int BoneCount = 15;

    /// <summary>Names used in the UI and in presets (stable identifiers, do not rename)</summary>
    public static readonly string[] BoneNames =
    {
        "Head", "Chest", "Belly", "Left upper arm", "Right upper arm", "Left forearm", "Right forearm",
        "Left thigh", "Right thigh", "Left shin", "Right shin", "Left hand", "Right hand", "Left foot", "Right foot"
    };

    /// <summary>Joints. Shoulders are part of the neck joint, hips of the pelvis joint. Ends of one bone only are free ends.</summary>
    public const int HeadEnd = 0, NeckJoint = 1, SpineJoint = 2, PelvisJoint = 3, LeftElbowJoint = 4, RightElbowJoint = 5,
                     LeftWristJoint = 6, RightWristJoint = 7, LeftKneeJoint = 8, RightKneeJoint = 9, LeftAnkleJoint = 10, RightAnkleJoint = 11,
                     LeftHandEnd = 12, RightHandEnd = 13, LeftFootEnd = 14, RightFootEnd = 15;
    public const int JointCount = 16;

    /// <summary>Joint at the start (t = 0) and end (t = 1) of each bone</summary>
    public static readonly int[] BoneStart = { HeadEnd, NeckJoint, SpineJoint, NeckJoint, NeckJoint, LeftElbowJoint, RightElbowJoint,
                                               PelvisJoint, PelvisJoint, LeftKneeJoint, RightKneeJoint, LeftWristJoint, RightWristJoint,
                                               LeftAnkleJoint, RightAnkleJoint };
    public static readonly int[] BoneEnd = { NeckJoint, SpineJoint, PelvisJoint, LeftElbowJoint, RightElbowJoint, LeftWristJoint, RightWristJoint,
                                             LeftKneeJoint, RightKneeJoint, LeftAnkleJoint, RightAnkleJoint, LeftHandEnd, RightHandEnd,
                                             LeftFootEnd, RightFootEnd };

    /// <summary>Free ends (one bone only): pixels beyond them (hair, fingers, toes) stay with their bone</summary>
    public static bool IsFreeEnd(int joint) => joint == HeadEnd || joint == LeftHandEnd || joint == RightHandEnd ||
                                               joint == LeftFootEnd || joint == RightFootEnd;

    /// <summary>
    /// Floats per person of the measured limb ends: x, y, weight h (0-1) of the left hand, right hand, left foot and right foot end
    /// (offsets <see cref="LeftHandValue"/>, ...)
    /// </summary>
    public const int EndValues = 12;
    public const int LeftHandValue = 0, RightHandValue = 3, LeftFootValue = 6, RightFootValue = 9;

    /// <summary>
    /// Hand length (wrist to the end of the hand bone) as a fraction of the forearm length when the hand is not measured. Hand length is
    /// about 0.74 of the forearm length in adults (hand 0.108 H, forearm 0.146 H; Drillis and Contini 1966, as tabulated by Winter 2009).
    /// </summary>
    public const float HandToForearm = 0.74f;

    /// <summary>
    /// Foot bone length as a fraction of the shin length when the foot is not measured, along the shin. In a frontal view the foot lies
    /// below the ankle: ankle height is 0.039 H and the shin 0.246 H (same source), so 0.25 covers the shoe with a margin for the toes.
    /// </summary>
    public const float FootToShin = 0.25f;

    /// <summary>
    /// Floats per bone primitive: shape corners a, b, c, d (x, y; a segment is the degenerate quad a, b, b, a), axis start and end (x, y)
    /// and the bone confidence
    /// </summary>
    public const int PrimitiveStride = 13;
    public const int ConfidenceOffset = 12;

    /// <summary>DR channels per bone and joint value: opacity DR, blur DR, outline px</summary>
    public const int Channels = 3;

    /// <summary>Part of each half bone used for the gradient into the neighbouring bones (1 = from bone centre to bone centre)</summary>
    public const float DefaultFade = 1f, MinFade = 0.1f, MaxFade = 1f;

    /// <summary>Width (fraction of the person's height) over which unrelated bones that touch blend, e.g. an arm in front of the torso</summary>
    public const float DefaultBoundarySoftness = 0.02f;

    /// <summary>
    /// The torso halves use the predicted hip positions even if the hips are not visible (e.g. cut off by the image border), with at least
    /// this confidence, so the chest does not disappear when only the upper body is in view.
    /// </summary>
    public const float HiddenHipConfidence = 0.5f;

    /// <summary>Class code of the "bones" card in the class list of the UI. It is not an object class and never reaches the effect shaders.</summary>
    public const int CardCode = 100000;

    public static int BoneIndex(string name) => Array.IndexOf(BoneNames, name);

    public static float Smoothstep(float edge0, float edge1, float x)
    {
        if (edge1 <= edge0) return x >= edge1 ? 1f : 0f;
        float t = Math.Min(1f, Math.Max(0f, (x - edge0) / (edge1 - edge0)));
        return t * t * (3f - 2f * t);
    }

    /// <summary>
    /// Builds the <see cref="BoneCount"/> bone primitives of one person.
    /// </summary>
    /// <param name="keypoints">17 x (x, y, visibility), starting at <paramref name="offset"/></param>
    /// <param name="confidenceLow">Visibility at which a keypoint starts to count</param>
    /// <param name="confidenceHigh">Visibility at which a keypoint counts fully</param>
    /// <param name="primitives">Receives BoneCount x PrimitiveStride floats starting at <paramref name="primitiveOffset"/></param>
    /// <param name="ends">Optional measured limb ends (<see cref="EndValues"/> floats at <paramref name="endOffset"/>), null: from the limb directions</param>
    public static void BuildPrimitives(float[] keypoints, int offset, float confidenceLow, float confidenceHigh, float[] primitives, int primitiveOffset,
        float[] ends = null, int endOffset = 0)
    {
        float X(int k) => keypoints[offset + k * 3];
        float Y(int k) => keypoints[offset + k * 3 + 1];
        float C(int k) => Smoothstep(confidenceLow, confidenceHigh, keypoints[offset + k * 3 + 2]);

        void Write(int bone, float ax, float ay, float bx, float by, float cx, float cy, float dx, float dy,
                   float fromX, float fromY, float toX, float toY, float confidence)
        {
            int o = primitiveOffset + bone * PrimitiveStride;
            primitives[o] = ax; primitives[o + 1] = ay; primitives[o + 2] = bx; primitives[o + 3] = by;
            primitives[o + 4] = cx; primitives[o + 5] = cy; primitives[o + 6] = dx; primitives[o + 7] = dy;
            primitives[o + 8] = fromX; primitives[o + 9] = fromY; primitives[o + 10] = toX; primitives[o + 11] = toY;
            primitives[o + ConfidenceOffset] = confidence;
        }
        void Segment(int bone, float ax, float ay, float bx, float by, float confidence) =>
            Write(bone, ax, ay, bx, by, bx, by, ax, ay, ax, ay, bx, by, confidence);
        void Limb(int bone, int a, int b) => Segment(bone, X(a), Y(a), X(b), Y(b), Math.Min(C(a), C(b)));

        float shoulders = Math.Min(C(LeftShoulder), C(RightShoulder));
        float neckX = 0.5f * (X(LeftShoulder) + X(RightShoulder)), neckY = 0.5f * (Y(LeftShoulder) + Y(RightShoulder));
        float pelvisX = 0.5f * (X(LeftHip) + X(RightHip)), pelvisY = 0.5f * (Y(LeftHip) + Y(RightHip));
        float spineX = 0.5f * (neckX + pelvisX), spineY = 0.5f * (neckY + pelvisY);

        // Head: from the confidence-weighted centre of the face keypoints to the neck (midpoint of the shoulders)
        float faceWeight = 0f, faceX = 0f, faceY = 0f, faceConfidence = 0f;
        for (int k = Nose; k <= RightEar; k++)
        {
            float c = C(k);
            faceWeight += c; faceX += c * X(k); faceY += c * Y(k);
            faceConfidence = Math.Max(faceConfidence, c);
        }
        if (faceWeight > 0f) Segment(Head, faceX / faceWeight, faceY / faceWeight, neckX, neckY, Math.Min(faceConfidence, shoulders));
        else Segment(Head, neckX, neckY, neckX, neckY, 0f);

        // Torso: shoulder-hip quadrilateral split at half height into chest and belly, the spine is their axis
        float torso = Math.Min(shoulders, Math.Max(HiddenHipConfidence, Math.Min(C(LeftHip), C(RightHip))));
        float lmx = 0.5f * (X(LeftShoulder) + X(LeftHip)), lmy = 0.5f * (Y(LeftShoulder) + Y(LeftHip));
        float rmx = 0.5f * (X(RightShoulder) + X(RightHip)), rmy = 0.5f * (Y(RightShoulder) + Y(RightHip));
        Write(Chest, X(LeftShoulder), Y(LeftShoulder), X(RightShoulder), Y(RightShoulder), rmx, rmy, lmx, lmy, neckX, neckY, spineX, spineY, torso);
        Write(Belly, lmx, lmy, rmx, rmy, X(RightHip), Y(RightHip), X(LeftHip), Y(LeftHip), spineX, spineY, pelvisX, pelvisY, torso);

        Limb(LeftUpperArm, LeftShoulder, LeftElbow);
        Limb(RightUpperArm, RightShoulder, RightElbow);
        Limb(LeftForearm, LeftElbow, LeftWrist);
        Limb(RightForearm, RightElbow, RightWrist);
        Limb(LeftThigh, LeftHip, LeftKnee);
        Limb(RightThigh, RightHip, RightKnee);
        Limb(LeftShin, LeftKnee, LeftAnkle);
        Limb(RightShin, RightKnee, RightAnkle);

        // Hands and feet: wrist / ankle to the limb end, blended from the limb direction to the measured end by its weight
        void End(int bone, int proximal, int joint, float ratio, int value)
        {
            float jx = X(joint), jy = Y(joint);
            float ex = jx + ratio * (jx - X(proximal)), ey = jy + ratio * (jy - Y(proximal));
            float weight = ends != null ? Math.Min(1f, Math.Max(0f, ends[endOffset + value + 2])) : 0f;
            if (weight > 0f)
            {
                ex += (ends[endOffset + value] - ex) * weight;
                ey += (ends[endOffset + value + 1] - ey) * weight;
            }
            Segment(bone, jx, jy, ex, ey, Math.Min(C(proximal), C(joint)));
        }
        End(LeftHand, LeftElbow, LeftWrist, HandToForearm, LeftHandValue);
        End(RightHand, RightElbow, RightWrist, HandToForearm, RightHandValue);
        End(LeftFoot, LeftKnee, LeftAnkle, FootToShin, LeftFootValue);
        End(RightFoot, RightKnee, RightAnkle, FootToShin, RightFootValue);
    }

    /// <summary>
    /// Measured hand end from the 21 keypoints of one hand (COCO-WholeBody hand order, 0 = wrist): body wrist + 2 (confidence-weighted
    /// centroid of points 1-20 - body wrist), which lies near the fingertips of an open hand and in front of the knuckles of a fist.
    /// </summary>
    /// <param name="points">21 x (x, y, score) starting at <paramref name="offset"/></param>
    /// <param name="minScore">Points below this score are ignored</param>
    /// <returns>False if no point reaches <paramref name="minScore"/></returns>
    public static bool HandEnd(float[] points, int offset, float wristX, float wristY, float minScore, out float endX, out float endY)
    {
        float sum = 0f, cx = 0f, cy = 0f;
        for (int i = 1; i < 21; i++)
        {
            float score = points[offset + i * 3 + 2];
            if (!(score >= minScore)) continue;
            sum += score;
            cx += score * points[offset + i * 3];
            cy += score * points[offset + i * 3 + 1];
        }
        if (sum <= 0f)
        {
            endX = wristX; endY = wristY;
            return false;
        }
        endX = wristX + 2f * (cx / sum - wristX);
        endY = wristY + 2f * (cy / sum - wristY);
        return true;
    }

    /// <summary>Measured foot end from the 3 keypoints of one foot (big toe, small toe, heel): confidence-weighted mean of the toes</summary>
    /// <param name="points">3 x (x, y, score) starting at <paramref name="offset"/></param>
    /// <returns>False if no toe reaches <paramref name="minScore"/></returns>
    public static bool FootEnd(float[] points, int offset, float minScore, out float endX, out float endY)
    {
        float sum = 0f, cx = 0f, cy = 0f;
        for (int i = 0; i < 2; i++)
        {
            float score = points[offset + i * 3 + 2];
            if (!(score >= minScore)) continue;
            sum += score;
            cx += score * points[offset + i * 3];
            cy += score * points[offset + i * 3 + 1];
        }
        endX = sum > 0f ? cx / sum : 0f;
        endY = sum > 0f ? cy / sum : 0f;
        return sum > 0f;
    }

    /// <summary>
    /// DR at the start and end joint of every bone: confidence-weighted mean of the bones meeting at the joint.
    /// </summary>
    /// <param name="boneValues">BoneCount x Channels</param>
    /// <param name="startValues">Receives BoneCount x Channels</param>
    /// <param name="endValues">Receives BoneCount x Channels</param>
    public static void JointValues(float[] primitives, int primitiveOffset, float[] boneValues, float[] startValues, float[] endValues)
    {
        var sum = new float[JointCount * Channels];
        var weight = new float[JointCount];
        for (int b = 0; b < BoneCount; b++)
        {
            float c = primitives[primitiveOffset + b * PrimitiveStride + ConfidenceOffset];
            if (c <= 0f) continue;
            foreach (int joint in new[] { BoneStart[b], BoneEnd[b] })
            {
                weight[joint] += c;
                for (int k = 0; k < Channels; k++) sum[joint * Channels + k] += c * boneValues[b * Channels + k];
            }
        }
        for (int b = 0; b < BoneCount; b++)
            for (int k = 0; k < Channels; k++)
            {
                int s = BoneStart[b], e = BoneEnd[b];
                // A joint without confident bones only occurs for unconfident bones, which are ignored by the field
                startValues[b * Channels + k] = weight[s] > 0f ? sum[s * Channels + k] / weight[s] : boneValues[b * Channels + k];
                endValues[b * Channels + k] = weight[e] > 0f ? sum[e * Channels + k] / weight[e] : boneValues[b * Channels + k];
            }
    }

    private static float SegmentDistanceSq(float px, float py, float ax, float ay, float bx, float by)
    {
        float dx = bx - ax, dy = by - ay;
        float lengthSq = dx * dx + dy * dy;
        float t = lengthSq > 1e-6f ? Math.Min(1f, Math.Max(0f, ((px - ax) * dx + (py - ay) * dy) / lengthSq)) : 0f;
        float ex = ax + t * dx - px, ey = ay + t * dy - py;
        return ex * ex + ey * ey;
    }

    private static float Cross(float ax, float ay, float bx, float by) => ax * by - ay * bx;

    /// <summary>Distance from p to the shape of a bone: 0 inside a (non-degenerate) quad, else the distance to its outline</summary>
    public static float PrimitiveDistance(float px, float py, float[] primitives, int o)
    {
        float ax = primitives[o], ay = primitives[o + 1], bx = primitives[o + 2], by = primitives[o + 3];
        float cx = primitives[o + 4], cy = primitives[o + 5], dx = primitives[o + 6], dy = primitives[o + 7];
        float d2 = Math.Min(Math.Min(SegmentDistanceSq(px, py, ax, ay, bx, by), SegmentDistanceSq(px, py, bx, by, cx, cy)),
                            Math.Min(SegmentDistanceSq(px, py, cx, cy, dx, dy), SegmentDistanceSq(px, py, dx, dy, ax, ay)));
        float c1 = Cross(bx - ax, by - ay, px - ax, py - ay), c2 = Cross(cx - bx, cy - by, px - bx, py - by);
        float c3 = Cross(dx - cx, dy - cy, px - cx, py - cy), c4 = Cross(ax - dx, ay - dy, px - dx, py - dy);
        bool inside = (c1 > 0 && c2 > 0 && c3 > 0 && c4 > 0) || (c1 < 0 && c2 < 0 && c3 < 0 && c4 < 0);
        return inside ? 0f : (float)Math.Sqrt(d2);
    }

    /// <summary>Weight of the bone's own value along the bone: 0 at its joints, 1 in its centre part. g(x) = x (2 - x).</summary>
    public static float RampWeight(float t, float fade)
    {
        float u = 2f * Math.Min(t, 1f - t);
        float x = Math.Min(1f, Math.Max(0f, u / Math.Max(MinFade, fade)));
        return x * (2f - x);
    }

    /// <summary>Unclamped position of p along the axis of a bone (0 at its start joint, 1 at its end joint) and the axis length</summary>
    public static float AxisParameter(float px, float py, float[] primitives, int o, out float length)
    {
        float fx = primitives[o + 8], fy = primitives[o + 9];
        float dx = primitives[o + 10] - fx, dy = primitives[o + 11] - fy;
        float lengthSq = dx * dx + dy * dy;
        length = (float)Math.Sqrt(lengthSq);
        return lengthSq > 1e-6f ? ((px - fx) * dx + (py - fy) * dy) / lengthSq : 0.5f;
    }

    /// <summary>Distance in pixels by which p lies beyond a shared (non-free) joint of the bone along its axis</summary>
    public static float Overshoot(int bone, float axisParameter, float length)
    {
        float before = IsFreeEnd(BoneStart[bone]) ? 0f : Math.Max(0f, -axisParameter);
        float after = IsFreeEnd(BoneEnd[bone]) ? 0f : Math.Max(0f, axisParameter - 1f);
        return (before + after) * length;
    }

    /// <summary>
    /// CPU reference of the field kernel (BoneDrField.compute) for one person pixel.
    /// </summary>
    /// <param name="softness">Boundary softness s in pixels</param>
    /// <param name="fade">Part of each half bone used for the gradient (<see cref="MinFade"/>-1)</param>
    /// <param name="boneFades">Optional fade per bone (BoneCount), replacing <paramref name="fade"/></param>
    /// <param name="boneValues">BoneCount x Channels</param>
    /// <param name="startValues">From <see cref="JointValues"/></param>
    /// <param name="endValues">From <see cref="JointValues"/></param>
    /// <param name="result">Receives Channels values; 0 if no bone is confident</param>
    public static void Evaluate(float px, float py, float[] primitives, int primitiveOffset, float softness, float fade,
        float[] boneValues, float[] startValues, float[] endValues, float[] result, float[] boneFades = null)
    {
        softness = Math.Max(1e-3f, softness);
        float softSq = 0.25f * softness * softness;
        var distances = new float[BoneCount];
        float minimum = float.MaxValue;
        for (int b = 0; b < BoneCount; b++)
        {
            int o = primitiveOffset + b * PrimitiveStride;
            if (primitives[o + ConfidenceOffset] <= 0f) continue;
            float d = PrimitiveDistance(px, py, primitives, o);
            distances[b] = (float)Math.Sqrt(d * d + softSq);
            minimum = Math.Min(minimum, distances[b]);
        }
        float weightSum = 0f;
        var accumulated = new float[Channels];
        for (int b = 0; b < BoneCount; b++)
        {
            int o = primitiveOffset + b * PrimitiveStride;
            float confidence = primitives[o + ConfidenceOffset];
            if (confidence <= 0f) continue;
            float s = AxisParameter(px, py, primitives, o, out float length);
            float w = confidence * (float)Math.Exp(-(distances[b] - minimum + Overshoot(b, s, length)) / softness);
            float t = Math.Min(1f, Math.Max(0f, s));
            float ramp = RampWeight(t, boneFades != null ? boneFades[b] : fade);
            float[] joint = t < 0.5f ? startValues : endValues;
            for (int k = 0; k < Channels; k++)
            {
                float endValue = joint[b * Channels + k];
                accumulated[k] += w * (endValue + (boneValues[b * Channels + k] - endValue) * ramp);
            }
            weightSum += w;
        }
        for (int k = 0; k < Channels; k++) result[k] = weightSum > 0f ? accumulated[k] / weightSum : 0f;
    }
}

/// <summary>DR of one bone: opacity and blur as 0 (none) .. 1 (full), outline thickness in pixels (see <see cref="RegionDr"/>)</summary>
public struct BoneDrValue
{
    public float Opacity;
    public float Blur;
    public float Outline;

    public BoneDrValue(float opacity, float blur, float outline) { Opacity = opacity; Blur = blur; Outline = outline; }

    public bool IsIdentity => Opacity <= 0f && Blur <= 0f && Outline <= 0f;
}
