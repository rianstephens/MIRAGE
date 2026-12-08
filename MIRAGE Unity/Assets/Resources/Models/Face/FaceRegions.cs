using System;
using System.IO;
using System.Text;

/// <summary>
/// Face regions of the face-gradient DR (see <see cref="FaceRunner"/> and <c>FaceDrField.compute</c>), the face counterpart of
/// <see cref="Skeleton"/>. Pure C# (no Unity types) so the geometry can be tested outside of Unity.
///
/// Landmarks: the 478 points of MediaPipe's Face Landmarker (468-point face mesh + 10 iris points). Left/right refer to the depicted
/// PERSON, as for bones and body parts.
///
/// Regions and the DR field
/// ------------------------
/// The regions live in the texture (UV) layout of MediaPipe's canonical face model, a frontal unwrap of the face mesh
/// (Models/Face/build_face_regions.py writes FaceRegions.bytes): eyes, brows, nose and mouth are their contours widened by a margin;
/// the remaining skin is split into forehead (above the brows), chin (below the lower lip) and the cheeks. Every face pixel in the
/// camera image gets its UV from the landmark mesh (barycentric interpolation in the triangle that covers it). Per region r the file
/// stores a signed distance field s_r (negative inside, UV units) and the inradius H_r (depth of its deepest point).
///
/// Every region has a DR value v_r (opacity, blur, outline). For a pixel in region r (r = argmin s):
/// 1. Boundary value J: mean of the regions that meet at the nearest boundary, J = sum(a_q v_q) / sum(a_q) with a_r = 1 and
///    a_q = exp(-(max(0, s_q) - d) / s) for the other regions, d = min over q != r of max(0, s_q) the distance to the nearest other
///    region and s the boundary softness. J is the same on both sides of a boundary (the face counterpart of a joint value), and
///    where the nearest neighbour changes (e.g. near a corner of three regions) it blends over about s.
/// 2. From the boundary into the region the DR ramps from J to v_r: value = lerp(J, v_r, g(min(1, u / fade))), u = min(1, D / H_r),
///    g(x) = x (2 - x), with the depth D = max(0, (s2 - s_r) / 2) and s2 = min over q != r of s_q: the distance to the line where the
///    nearest other region would take over. D is 0 exactly where the owning region changes, also in the small gaps that the
///    interpolated distance fields leave near corners of regions (all s slightly positive), so the field has no seams there.
///    fade (0.1-1) is the part of the region depth used for the ramp: 1 = the gradient runs from region centre to region centre.
///    Boundaries with the outside of the face (hair, background) do not count, so a region keeps its own DR there.
/// The field is continuous everywhere and reaches v_r in the middle of every region, like the bone field.
///
/// <see cref="Evaluate"/> is the CPU reference of FaceDrField.compute and must be kept in sync with it.
/// </summary>
public static class FaceRegions
{
    /// <summary>Region indices (order of <see cref="RegionNames"/>, FaceRegions.bytes, the GPU buffers and the UI)</summary>
    public const int Forehead = 0, LeftBrow = 1, RightBrow = 2, LeftEye = 3, RightEye = 4, Nose = 5, LeftCheek = 6, RightCheek = 7,
                     Mouth = 8, Chin = 9;
    public const int RegionCount = 10;

    /// <summary>Names used in the UI and in presets (stable identifiers, do not rename)</summary>
    public static readonly string[] RegionNames =
    {
        "Forehead", "Left brow", "Right brow", "Left eye", "Right eye", "Nose", "Left cheek", "Right cheek", "Mouth", "Chin"
    };

    /// <summary>Landmarks of the Face Landmarker model: 468 mesh points, 468-472 right iris (centre first), 473-477 left iris</summary>
    public const int LandmarkCount = 478;
    public const int MeshVertexCount = 468;
    /// <summary>Outer eye corners of the person's right and left eye, used for the roll of the face crop (as in MediaPipe)</summary>
    public const int RightEyeOuter = 33, LeftEyeOuter = 263;
    /// <summary>Input size of the Face Landmarker model (square crop)</summary>
    public const int CropSize = 256;
    /// <summary>The crop is a square of this many times the long side of the landmark bounding box (MediaPipe: 1.5)</summary>
    public const float CropScale = 1.5f;

    /// <summary>DR channels per region: opacity DR, blur DR, outline px</summary>
    public const int Channels = 3;

    /// <summary>Part of each region's depth used for the gradient into the neighbouring regions (1 = from region centre to region centre)</summary>
    public const float DefaultFade = 1f, MinFade = 0.1f, MaxFade = 1f;

    /// <summary>Width (UV units, the face is about 1 wide) over which the boundary value follows a change of the nearest neighbour region</summary>
    public const float DefaultBoundarySoftness = 0.02f;

    /// <summary>Class code of the "face" card in the class list of the UI. It is not an object class and never reaches the effect shaders.</summary>
    public const int CardCode = 100001;

    // Face crop from a pose (COCO nose and eyes), derived from MediaPipe's canonical face model (Models/Face/README.md): the crop of
    // a frontal face is 4.19 eye distances wide and centred 0.51 eye distances below the eyes; the nose tip is 0.60 eye distances
    // below the eyes. The landmarks of the first frame then define the crop of the next (as in MediaPipe's tracking).
    public const float PoseCropSide = 4.19f, PoseCropCentreBelowEyes = 0.51f, PoseNoseBelowEyes = 0.60f;

    public static int RegionIndex(string name) => Array.IndexOf(RegionNames, name);

    /// <summary>Region geometry from FaceRegions.bytes</summary>
    public sealed class Data
    {
        /// <summary>Distance field resolution (square)</summary>
        public int AtlasSize;
        /// <summary>Depth of the deepest point of each region (UV units)</summary>
        public float[] Inradius;
        /// <summary>UV of every landmark (u to the right, v downwards, the face looks at the viewer), LandmarkCount x 2</summary>
        public float[] VertexUv;
        /// <summary>Mesh triangles (3 landmark indices each)</summary>
        public int[] Triangles;
        /// <summary>Signed distance per texel and region [y][x][region], UV units</summary>
        public float[] Distances;
        public int TriangleCount => Triangles.Length / 3;
    }

    private const float DistanceScale = 16384f;

    /// <summary>Reads FaceRegions.bytes (format: Models/Face/build_face_regions.py) and checks it against <see cref="RegionNames"/></summary>
    public static Data Parse(byte[] bytes)
    {
        using var reader = new BinaryReader(new MemoryStream(bytes));
        if (Encoding.ASCII.GetString(reader.ReadBytes(4)) != "MFR1") throw new InvalidDataException("FaceRegions: not a face region file");
        int regions = reader.ReadInt32(), vertices = reader.ReadInt32(), triangles = reader.ReadInt32(), atlas = reader.ReadInt32();
        if (regions != RegionCount || vertices != LandmarkCount || triangles <= 0 || atlas <= 1)
            throw new InvalidDataException($"FaceRegions: unexpected sizes ({regions} regions, {vertices} vertices, {triangles} triangles, atlas {atlas})");
        for (int r = 0; r < regions; r++)
        {
            string name = Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadByte()));
            if (name != RegionNames[r]) throw new InvalidDataException($"FaceRegions: region {r} is '{name}', expected '{RegionNames[r]}'");
        }
        var data = new Data
        {
            AtlasSize = atlas,
            Inradius = new float[regions],
            VertexUv = new float[vertices * 2],
            Triangles = new int[triangles * 3],
            Distances = new float[atlas * atlas * regions]
        };
        for (int i = 0; i < data.Inradius.Length; i++) data.Inradius[i] = reader.ReadSingle();
        for (int i = 0; i < data.VertexUv.Length; i++) data.VertexUv[i] = reader.ReadSingle();
        for (int i = 0; i < data.Triangles.Length; i++)
        {
            data.Triangles[i] = reader.ReadUInt16();
            if (data.Triangles[i] >= vertices) throw new InvalidDataException("FaceRegions: triangle index out of range");
        }
        for (int i = 0; i < data.Distances.Length; i++) data.Distances[i] = reader.ReadInt16() / DistanceScale;
        if (reader.BaseStream.Position != bytes.Length) throw new InvalidDataException("FaceRegions: unexpected file length");
        return data;
    }

    /// <summary>Bilinear sample of all region distances at (u, v) (texel centres at (i + 0.5) / AtlasSize, clamped at the border)</summary>
    public static void Sample(Data data, float u, float v, float[] distances)
    {
        int n = data.AtlasSize;
        float x = Math.Min(n - 1f, Math.Max(0f, u * n - 0.5f)), y = Math.Min(n - 1f, Math.Max(0f, v * n - 0.5f));
        int x0 = (int)x, y0 = (int)y, x1 = Math.Min(x0 + 1, n - 1), y1 = Math.Min(y0 + 1, n - 1);
        float fx = x - x0, fy = y - y0;
        for (int r = 0; r < RegionCount; r++)
        {
            float a = data.Distances[(y0 * n + x0) * RegionCount + r], b = data.Distances[(y0 * n + x1) * RegionCount + r];
            float c = data.Distances[(y1 * n + x0) * RegionCount + r], d = data.Distances[(y1 * n + x1) * RegionCount + r];
            float top = a + (b - a) * fx, bottom = c + (d - c) * fx;
            distances[r] = top + (bottom - top) * fy;
        }
    }

    /// <summary>Region at (u, v), -1 outside the face</summary>
    public static int RegionAt(Data data, float u, float v)
    {
        var distances = new float[RegionCount];
        Sample(data, u, v, distances);
        int own = Own(distances);
        return distances[own] <= 0.5f / data.AtlasSize ? own : -1;
    }

    private static int Own(float[] distances)
    {
        int own = 0;
        for (int r = 1; r < RegionCount; r++) if (distances[r] < distances[own]) own = r;
        return own;
    }

    /// <summary>Weight of the region's own value from its boundary inwards: 0 at the boundary, 1 from fade x the region depth. g(x) = x (2 - x).</summary>
    public static float RampWeight(float depth, float inradius, float fade)
    {
        float u = Math.Min(1f, depth / Math.Max(1e-6f, inradius));
        float x = Math.Min(1f, Math.Max(0f, u / Math.Max(MinFade, fade)));
        return x * (2f - x);
    }

    /// <summary>
    /// CPU reference of the field kernel (FaceDrField.compute) for one face pixel.
    /// </summary>
    /// <param name="distances">RegionCount signed distances at the pixel's UV (<see cref="Sample"/>)</param>
    /// <param name="inradius">Per region, <see cref="Data.Inradius"/></param>
    /// <param name="regionValues">RegionCount x Channels</param>
    /// <param name="fade">Part of each region's depth used for the gradient (<see cref="MinFade"/>-1)</param>
    /// <param name="softness">Boundary softness in UV units</param>
    /// <param name="result">Receives Channels values</param>
    public static void Evaluate(float[] distances, float[] inradius, float[] regionValues, float fade, float softness, float[] result)
    {
        softness = Math.Max(1e-4f, softness);
        int own = Own(distances);
        // nearest: distance to the nearest other region (boundary weights); second: its signed distance (ramp depth)
        float nearest = float.MaxValue, second = float.MaxValue;
        for (int r = 0; r < RegionCount; r++)
        {
            if (r == own) continue;
            nearest = Math.Min(nearest, Math.Max(0f, distances[r]));
            second = Math.Min(second, distances[r]);
        }
        float weightSum = 1f;
        for (int k = 0; k < Channels; k++) result[k] = regionValues[own * Channels + k];
        for (int r = 0; r < RegionCount; r++)
        {
            if (r == own) continue;
            float w = (float)Math.Exp(-(Math.Max(0f, distances[r]) - nearest) / softness);
            weightSum += w;
            for (int k = 0; k < Channels; k++) result[k] += w * regionValues[r * Channels + k];
        }
        float ramp = RampWeight(Math.Max(0f, 0.5f * (second - distances[own])), inradius[own], fade);
        for (int k = 0; k < Channels; k++)
        {
            float joint = result[k] / weightSum;
            result[k] = joint + (regionValues[own * Channels + k] - joint) * ramp;
        }
    }

#region Face crop
    /// <summary>
    /// Square, rotated crop of a face in image pixels (y down): centre, side and the angle of the crop's x axis (the line from the
    /// person's right to left eye) in radians. Crop pixel q (0-256, continuous) maps to image point
    /// centre + (q.x - 128) s ex + (q.y - 128) s ey with s = side / 256, ex = (cos a, sin a), ey = (-sin a, cos a).
    /// </summary>
    public struct Crop
    {
        public float CenterX, CenterY, Side, Angle;

        public void ToImage(float qx, float qy, out float x, out float y)
        {
            float s = Side / CropSize, c = (float)Math.Cos(Angle), n = (float)Math.Sin(Angle);
            float ox = (qx - CropSize * 0.5f) * s, oy = (qy - CropSize * 0.5f) * s;
            x = CenterX + ox * c - oy * n;
            y = CenterY + ox * n + oy * c;
        }

        public void ToCrop(float x, float y, out float qx, out float qy)
        {
            float s = CropSize / Math.Max(1e-6f, Side), c = (float)Math.Cos(Angle), n = (float)Math.Sin(Angle);
            float dx = x - CenterX, dy = y - CenterY;
            qx = (dx * c + dy * n) * s + CropSize * 0.5f;
            qy = (-dx * n + dy * c) * s + CropSize * 0.5f;
        }
    }

    /// <summary>
    /// Crop for the next frame from the landmarks of this frame (MediaPipe's face tracking: bounding box of the landmarks, 1.5 x its
    /// long side, rotated by the outer eye corners)
    /// </summary>
    /// <param name="landmarks">LandmarkCount x 3 (x, y, z) in image pixels</param>
    public static Crop CropFromLandmarks(float[] landmarks)
    {
        float minX = float.MaxValue, minY = float.MaxValue, maxX = float.MinValue, maxY = float.MinValue;
        for (int i = 0; i < MeshVertexCount; i++)
        {
            float x = landmarks[i * 3], y = landmarks[i * 3 + 1];
            minX = Math.Min(minX, x); maxX = Math.Max(maxX, x); minY = Math.Min(minY, y); maxY = Math.Max(maxY, y);
        }
        float dx = landmarks[LeftEyeOuter * 3] - landmarks[RightEyeOuter * 3];
        float dy = landmarks[LeftEyeOuter * 3 + 1] - landmarks[RightEyeOuter * 3 + 1];
        return new Crop
        {
            CenterX = 0.5f * (minX + maxX), CenterY = 0.5f * (minY + maxY),
            Side = CropScale * Math.Max(maxX - minX, maxY - minY), Angle = (float)Math.Atan2(dy, dx)
        };
    }

    /// <summary>
    /// Crop of a face that has no landmarks yet, from the nose and eyes of a pose (COCO keypoints, image pixels). The eye distance is
    /// estimated from the eyes and from the nose (whichever is larger, so turned and tilted heads get a large enough crop).
    /// </summary>
    /// <returns>False if the nose or an eye is below the confidence</returns>
    public static bool CropFromPose(float[] keypoints, float minConfidence, out Crop crop)
    {
        crop = default;
        float C(int k) => keypoints[k * 3 + 2];
        if (C(Skeleton.Nose) < minConfidence || C(Skeleton.LeftEye) < minConfidence || C(Skeleton.RightEye) < minConfidence) return false;
        float lx = keypoints[Skeleton.LeftEye * 3], ly = keypoints[Skeleton.LeftEye * 3 + 1];
        float rx = keypoints[Skeleton.RightEye * 3], ry = keypoints[Skeleton.RightEye * 3 + 1];
        float mx = 0.5f * (lx + rx), my = 0.5f * (ly + ry);
        float eyes = (float)Math.Sqrt((lx - rx) * (lx - rx) + (ly - ry) * (ly - ry));
        float nx = keypoints[Skeleton.Nose * 3] - mx, ny = keypoints[Skeleton.Nose * 3 + 1] - my;
        float distance = Math.Max(eyes, (float)Math.Sqrt(nx * nx + ny * ny) / PoseNoseBelowEyes);
        if (!(distance > 1f)) return false;
        float angle = eyes > 1e-3f ? (float)Math.Atan2(ly - ry, lx - rx) : 0f;
        // "Down" of the face is perpendicular to the eye line, on the side of the nose
        float downX = -(float)Math.Sin(angle), downY = (float)Math.Cos(angle);
        if (nx * downX + ny * downY < 0f) { downX = -downX; downY = -downY; }
        crop = new Crop
        {
            CenterX = mx + PoseCropCentreBelowEyes * distance * downX, CenterY = my + PoseCropCentreBelowEyes * distance * downY,
            Side = PoseCropSide * distance, Angle = angle
        };
        return true;
    }
#endregion
}
