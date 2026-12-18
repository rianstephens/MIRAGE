using System;

/// <summary>
/// Parameter space of the preference study (<see cref="PreferenceStudy"/>) mapped to bone DR, without Unity types so it can be checked
/// outside Unity (Tests/Validate-Preference.ps1). The BO service defines the same space (PreferenceBO/mirage_pbo/space.py, opacity12);
/// keep both in sync.
///
/// Six body regions get an opacity DR each (0 = no DR, 1 = the region is removed and the inpainted background shows) and a gradient
/// fade each (0.1-1, <see cref="Skeleton.MinFade"/>): 12 parameters. Every bone of a region uses the region's fade, so the gradient
/// toward the neighbouring regions is set per region. Blur and outlines stay off.
/// </summary>
public static class PreferenceSpace
{
    public const string FadeSuffix = "_fade";
    public static readonly string[] RegionNames = { "head", "torso", "arms", "hands", "legs", "feet" };

    /// <summary>Bones of each region in the order of <see cref="RegionNames"/>. The hand and foot bones run from the wrists and ankles to
    /// the hand and foot ends that the whole-body model measures (<see cref="WholeBodyRunner"/>, see <see cref="Skeleton"/>).</summary>
    public static readonly int[][] RegionBones =
    {
        new[] { Skeleton.Head },
        new[] { Skeleton.Chest, Skeleton.Belly },
        new[] { Skeleton.LeftUpperArm, Skeleton.RightUpperArm, Skeleton.LeftForearm, Skeleton.RightForearm },
        new[] { Skeleton.LeftHand, Skeleton.RightHand },
        new[] { Skeleton.LeftThigh, Skeleton.RightThigh, Skeleton.LeftShin, Skeleton.RightShin },
        new[] { Skeleton.LeftFoot, Skeleton.RightFoot },
    };

    /// <summary>Parameter names: the region opacities, then the region fades ("head_fade", ...)</summary>
    public static readonly string[] ParameterNames = BuildNames();

    /// <summary>Number of parameters: opacity and fade per region</summary>
    public static int Dimensions => ParameterNames.Length;

    private static string[] BuildNames()
    {
        var names = new string[2 * RegionNames.Length];
        for (int r = 0; r < RegionNames.Length; r++)
        {
            names[r] = RegionNames[r];
            names[RegionNames.Length + r] = RegionNames[r] + FadeSuffix;
        }
        return names;
    }

    /// <summary>Opacity DR of a value (clamped to 0..1; NaN counts as 0)</summary>
    public static float Opacity(float value) => float.IsNaN(value) ? 0f : Math.Max(0f, Math.Min(1f, value));

    /// <summary>Fade of a value (clamped to <see cref="Skeleton.MinFade"/>..1; NaN counts as the default fade)</summary>
    public static float Fade(float value) =>
        float.IsNaN(value) ? Skeleton.DefaultFade : Math.Max(Skeleton.MinFade, Math.Min(Skeleton.MaxFade, value));

    /// <summary>Index of each parameter of <paramref name="names"/> in <see cref="ParameterNames"/>, or false if the names do not list
    /// every parameter exactly once</summary>
    public static bool TryOrder(string[] names, out int[] order, out string error)
    {
        order = null;
        error = null;
        if (names == null || names.Length != Dimensions)
        {
            error = $"the service sent {names?.Length ?? 0} parameters, this build expects {Dimensions} ({string.Join(", ", ParameterNames)})";
            return false;
        }
        order = new int[names.Length];
        var seen = new bool[Dimensions];
        for (int i = 0; i < names.Length; i++)
        {
            int index = Array.IndexOf(ParameterNames, names[i]);
            if (index < 0 || seen[index])
            {
                error = $"unknown or repeated parameter '{names[i]}'; check that PreferenceBO/mirage_pbo/space.py and PreferenceSpace.cs agree";
                order = null;
                return false;
            }
            seen[index] = true;
            order[i] = index;
        }
        return true;
    }

    /// <summary>
    /// Bone DR of one option: <paramref name="boneChannels"/> (BoneCount x opacity, blur, outline) and <paramref name="boneFades"/>
    /// (BoneCount), from the <paramref name="values"/> in the service's order (<paramref name="order"/> from <see cref="TryOrder"/>).
    /// </summary>
    public static void ToBones(float[] values, int[] order, float[] boneChannels, float[] boneFades)
    {
        if (values == null || order == null || values.Length != order.Length) throw new ArgumentException("values do not match the parameter order");
        if (boneChannels == null || boneChannels.Length < Skeleton.BoneCount * Skeleton.Channels) throw new ArgumentException("boneChannels too short");
        if (boneFades == null || boneFades.Length < Skeleton.BoneCount) throw new ArgumentException("boneFades too short");
        NoDr(boneChannels, boneFades);
        for (int i = 0; i < values.Length; i++)
        {
            int index = order[i];
            bool fade = index >= RegionNames.Length;
            foreach (int bone in RegionBones[fade ? index - RegionNames.Length : index])
            {
                if (fade) boneFades[bone] = Fade(values[i]);
                else boneChannels[bone * Skeleton.Channels] = Opacity(values[i]);
            }
        }
    }

    /// <summary>No DR on any bone and the default fade (persons that belong to neither option)</summary>
    public static void NoDr(float[] boneChannels, float[] boneFades)
    {
        Array.Clear(boneChannels, 0, Skeleton.BoneCount * Skeleton.Channels);
        for (int b = 0; b < Skeleton.BoneCount; b++) boneFades[b] = Skeleton.DefaultFade;
    }

    /// <summary>
    /// Option of a detected person from the horizontal image position of its bounding box centre (<paramref name="personU"/>, 0 left ..
    /// 1 right) and of the two copies' centres: 0 for the copy on the left of the image, 1 for the right one, -1 for a person further
    /// than half the distance between the copies from both (someone else in view) or when the copies are not apart.
    /// </summary>
    public static int Side(float personU, float copyU0, float copyU1, float minSeparation = 0.02f)
    {
        if (float.IsNaN(personU) || float.IsNaN(copyU0) || float.IsNaN(copyU1)) return -1;
        float left = Math.Min(copyU0, copyU1), right = Math.Max(copyU0, copyU1);
        float half = 0.5f * (right - left);
        if (half < 0.5f * minSeparation) return -1;
        float toLeft = Math.Abs(personU - left), toRight = Math.Abs(personU - right);
        if (Math.Min(toLeft, toRight) > half) return -1;
        return toLeft <= toRight ? 0 : 1;
    }

    /// <summary>"head 0.40, ..., head_fade 0.55, ..." for logs</summary>
    public static string Describe(string[] names, float[] values)
    {
        if (names == null || values == null || names.Length != values.Length) return "(no values)";
        var parts = new string[names.Length];
        for (int i = 0; i < names.Length; i++) parts[i] = $"{names[i]} {values[i]:0.00}";
        return string.Join(", ", parts);
    }
}
