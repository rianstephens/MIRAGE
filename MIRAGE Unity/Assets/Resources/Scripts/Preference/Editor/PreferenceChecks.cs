using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of the preference study's parameter mapping (PreferenceSpace) without Unity: regions to bones, the signed blur/opacity value,
    /// the fade, the parameter order sent by the service, the field (Skeleton.Evaluate, the CPU reference of BoneDrField.compute) of a
    /// mapped option on a synthetic person, and the matching of detected persons to the two splat copies. Run by Tests/Validate-Preference.ps1
    /// (Roslyn, no Unity) and by MIRAGE > Validate > Preference BO checks.
    /// </summary>
    public static class PreferenceChecks
    {
        private static void Check(bool condition, string message) { if (!condition) throw new Exception("FAIL: " + message); }
        private static bool Near(float a, float b, float tolerance = 1e-5f) => Math.Abs(a - b) <= tolerance;

        // A standing person facing the camera in pixels (as BoneDrChecks): person's left on the image right
        internal static readonly float[] Person =
        {
            320, 40, .95f,  326, 35, .95f,  314, 35, .95f,  334, 40, .95f,  306, 40, .95f,
            350, 80, .95f,  290, 80, .95f,
            368, 140, .95f, 272, 140, .95f,
            376, 195, .95f, 264, 195, .95f,
            340, 190, .95f, 300, 190, .95f,
            342, 270, .95f, 298, 270, .95f,
            344, 340, .95f, 296, 340, .95f
        };

        /// <param name="spacePy">PreferenceBO/mirage_pbo/space.py, whose REGIONS must equal <see cref="PreferenceSpace.RegionNames"/></param>
        public static string Run(string spacePy)
        {
            var results = new List<string>();

            // The service and this build agree on the region names
            var match = Regex.Match(File.ReadAllText(spacePy), @"REGIONS\s*=\s*\(([^)]*)\)");
            Check(match.Success, "REGIONS not found in " + spacePy);
            string[] python = match.Groups[1].Value.Split(',').Select(name => name.Trim().Trim('"', '\'')).Where(name => name.Length > 0).ToArray();
            Check(python.SequenceEqual(PreferenceSpace.RegionNames), "regions differ from space.py: " + string.Join(", ", python));
            results.Add("region names match space.py");

            // Every bone belongs to exactly one region
            var count = new int[Skeleton.BoneCount];
            foreach (int[] bones in PreferenceSpace.RegionBones) foreach (int bone in bones) count[bone]++;
            Check(count.All(c => c == 1), "each bone in exactly one region: " + string.Join(",", count));
            Check(PreferenceSpace.RegionBones.Length == PreferenceSpace.RegionNames.Length && PreferenceSpace.Dimensions == 12, "12 parameters");
            results.Add($"{Skeleton.BoneCount} bones in 6 regions");

            // Values clamp to their ranges
            Check(Near(PreferenceSpace.Opacity(-0.5f), 0f) && Near(PreferenceSpace.Opacity(0.3f), 0.3f) && Near(PreferenceSpace.Opacity(2f), 1f) &&
                  PreferenceSpace.Opacity(float.NaN) == 0f, "opacity clamped to 0-1");
            Check(Near(PreferenceSpace.Fade(0.05f), Skeleton.MinFade) && Near(PreferenceSpace.Fade(0.5f), 0.5f) && Near(PreferenceSpace.Fade(3f), 1f) &&
                  PreferenceSpace.Fade(float.NaN) == Skeleton.DefaultFade, "fade clamped to 0.1-1");
            results.Add("values clamped (opacity 0-1, fade 0.1-1)");

            // Parameter order from the service
            string[] shuffled = { "feet_fade", "torso", "head", "feet", "arms", "legs", "hands",
                                  "head_fade", "torso_fade", "arms_fade", "hands_fade", "legs_fade" };
            Check(PreferenceSpace.TryOrder(shuffled, out int[] order, out string error), "shuffled names accepted: " + error);
            Check(!PreferenceSpace.TryOrder(shuffled.Take(11).ToArray(), out _, out _), "missing parameter rejected");
            var repeated = (string[])shuffled.Clone(); repeated[1] = "head";
            Check(!PreferenceSpace.TryOrder(repeated, out _, out _), "repeated parameter rejected");
            var unknown = (string[])shuffled.Clone(); unknown[0] = "fade";
            Check(!PreferenceSpace.TryOrder(unknown, out _, out _), "unknown parameter rejected");

            // Values in the service's order: feet fade 0.4, torso 0.8, head 0.6, feet 1, arms 0, legs 0.2, hands 0.5,
            // head fade 0.3, torso fade 0.9, arms fade 0.5, hands fade 0.2, legs fade 0.7
            float[] values = { 0.4f, 0.8f, 0.6f, 1f, 0f, 0.2f, 0.5f, 0.3f, 0.9f, 0.5f, 0.2f, 0.7f };
            var channels = new float[Skeleton.BoneCount * Skeleton.Channels];
            var fades = new float[Skeleton.BoneCount];
            PreferenceSpace.ToBones(values, order, channels, fades);
            void Bone(int bone, float opacity, float fade, string name) =>
                Check(Near(channels[bone * 3], opacity) && channels[bone * 3 + 1] == 0f && channels[bone * 3 + 2] == 0f && Near(fades[bone], fade),
                      $"{name}: {channels[bone * 3]}, {channels[bone * 3 + 1]}, {channels[bone * 3 + 2]}, fade {fades[bone]}");
            Bone(Skeleton.Head, 0.6f, 0.3f, "head");
            Bone(Skeleton.Chest, 0.8f, 0.9f, "chest");
            Bone(Skeleton.Belly, 0.8f, 0.9f, "belly");
            foreach (int b in new[] { Skeleton.LeftUpperArm, Skeleton.RightUpperArm, Skeleton.LeftForearm, Skeleton.RightForearm }) Bone(b, 0f, 0.5f, "arm");
            Bone(Skeleton.LeftHand, 0.5f, 0.2f, "left hand");
            Bone(Skeleton.RightHand, 0.5f, 0.2f, "right hand");
            foreach (int b in new[] { Skeleton.LeftThigh, Skeleton.RightThigh, Skeleton.LeftShin, Skeleton.RightShin }) Bone(b, 0.2f, 0.7f, "leg");
            Bone(Skeleton.LeftFoot, 1f, 0.4f, "left foot");
            Bone(Skeleton.RightFoot, 1f, 0.4f, "right foot");
            PreferenceSpace.NoDr(channels, fades);
            Check(channels.All(v => v == 0f) && fades.All(f => f == Skeleton.DefaultFade), "no DR");
            results.Add("option to bone opacity and per-bone fades");

            // The field of the mapped option on a synthetic person: each region shows its value at its bone centre. Without measured ends
            // the hand bone extends the forearm by HandToForearm and the foot bone the shin by FootToShin; the fingers and toes beyond the
            // ends (free ends) take the hand and foot values.
            PreferenceSpace.ToBones(values, order, channels, fades);
            var primitives = new float[Skeleton.BoneCount * Skeleton.PrimitiveStride];
            var start = new float[Skeleton.BoneCount * Skeleton.Channels];
            var end = new float[Skeleton.BoneCount * Skeleton.Channels];
            Skeleton.BuildPrimitives(Person, 0, 0.25f, 0.5f, primitives, 0);
            Skeleton.JointValues(primitives, 0, channels, start, end);
            float softness = Skeleton.DefaultBoundarySoftness * 325f;
            var output = new float[Skeleton.Channels];
            float At(float x, float y, float[] boneFades)
            {
                Skeleton.Evaluate(x, y, primitives, 0, softness, 1f, channels, start, end, output, boneFades);
                return output[0];
            }
            void Field(float x, float y, float opacity, string name, float tolerance = 0.05f)
            {
                float o = At(x, y, fades);
                Check(Math.Abs(o - opacity) <= tolerance && output[1] == 0f, $"field at the {name}: opacity {o:0.000}, blur {output[1]:0.000}");
            }
            float P(int k, int c) => Person[k * 3 + c];
            Field(320f, 55f, 0.6f, "head centre");
            Field(320f, 160f, 0.8f, "belly");
            float ex = P(Skeleton.LeftElbow, 0), ey = P(Skeleton.LeftElbow, 1), wx = P(Skeleton.LeftWrist, 0), wy = P(Skeleton.LeftWrist, 1);
            Field(0.5f * (ex + wx), 0.5f * (ey + wy), 0f, "left forearm centre");
            float h = 0.5f * Skeleton.HandToForearm;
            Field(wx + h * (wx - ex), wy + h * (wy - ey), 0.5f, "left hand centre (from the forearm)");
            Field(wx + 0.9f * (wx - ex), wy + 0.9f * (wy - ey), 0.5f, "left fingers (beyond the hand end)");
            float kx = P(Skeleton.LeftKnee, 0), ky = P(Skeleton.LeftKnee, 1), ax = P(Skeleton.LeftAnkle, 0), ay = P(Skeleton.LeftAnkle, 1);
            Field(0.5f * (kx + ax), 0.5f * (ky + ay), 0.2f, "left shin centre");
            Field(ax + 0.5f * Skeleton.FootToShin * (ax - kx), ay + 0.5f * Skeleton.FootToShin * (ay - ky), 1f, "left foot centre (from the shin)");
            Field(ax + 0.4f * (ax - kx), ay + 0.4f * (ay - ky), 1f, "left toes (beyond the foot end)");
            results.Add("field of a mapped option (CPU reference) at the region centres, hands and feet");

            // Per-bone fade: on the forearm a quarter of the way from the wrist (u = 0.5), arms fade 0.5 reaches the forearm value 0 there,
            // while a forearm fade of 1 still blends a quarter of the wrist joint value (0.25 for forearm 0, hand 0.5): g(0.5) = 0.75
            float qx = wx + 0.25f * (ex - wx), qy = wy + 0.25f * (ey - wy);
            float sharp = At(qx, qy, fades);
            var soft = (float[])fades.Clone(); soft[Skeleton.LeftForearm] = 1f;
            float wide = At(qx, qy, soft);
            Check(Math.Abs(sharp) < 0.02f && Math.Abs(wide - 0.0625f) < 0.02f, $"per-bone fade on the forearm: fade 0.5 {sharp:0.000}, fade 1 {wide:0.000}");
            results.Add("per-bone fades");

            // A measured end (weight 1) replaces the limb direction: the left hand points sideways, away from the body
            var ends = new float[Skeleton.EndValues];
            float handX = wx + 40f, handY = wy;
            ends[Skeleton.LeftHandValue] = handX; ends[Skeleton.LeftHandValue + 1] = handY; ends[Skeleton.LeftHandValue + 2] = 1f;
            Skeleton.BuildPrimitives(Person, 0, 0.25f, 0.5f, primitives, 0, ends);
            Skeleton.JointValues(primitives, 0, channels, start, end);
            Field(wx + 20f, wy, 0.5f, "measured left hand centre");
            ends[Skeleton.LeftHandValue + 2] = 0.5f; // half weight: the hand end lies halfway between both
            Skeleton.BuildPrimitives(Person, 0, 0.25f, 0.5f, primitives, 0, ends);
            float midX = 0.5f * (wx + Skeleton.HandToForearm * (wx - ex) + handX), midY = 0.5f * (wy + Skeleton.HandToForearm * (wy - ey) + handY);
            int lh = Skeleton.LeftHand * Skeleton.PrimitiveStride;
            Check(Near(primitives[lh + 10], midX, 1e-3f) && Near(primitives[lh + 11], midY, 1e-3f),
                  $"hand end blends with its weight: {primitives[lh + 10]}, {primitives[lh + 11]} vs {midX}, {midY}");

            // Hand end from 21 keypoints: wrist + 2 (weighted centroid of points 1-20 - wrist); points below the score are ignored
            var points = new float[21 * 3];
            for (int i = 1; i < 21; i++) { points[i * 3] = 110f; points[i * 3 + 1] = 50f; points[i * 3 + 2] = 0.8f; }
            points[5 * 3] = 900f; points[5 * 3 + 2] = 0.1f; // outlier below the score threshold
            Check(Skeleton.HandEnd(points, 0, 100f, 50f, 0.3f, out float hx, out float hy) && Near(hx, 120f, 1e-3f) && Near(hy, 50f, 1e-3f), $"hand end {hx}, {hy}");
            for (int i = 0; i < 21; i++) points[i * 3 + 2] = 0.1f;
            Check(!Skeleton.HandEnd(points, 0, 100f, 50f, 0.3f, out _, out _), "no hand end without confident points");
            // Foot end: weighted mean of the toes, the heel is ignored
            float[] foot = { 10f, 100f, 0.9f, 20f, 100f, 0.3f, 0f, 0f, 0.9f };
            Check(Skeleton.FootEnd(foot, 0, 0.3f, out float fx, out float fy) && Near(fx, 12.5f, 1e-3f) && Near(fy, 100f, 1e-3f), $"foot end {fx}, {fy}");
            foot[2] = foot[5] = 0.1f;
            Check(!Skeleton.FootEnd(foot, 0, 0.3f, out _, out _), "no foot end without confident toes");
            results.Add("limb ends: limb direction, measured end and blend by weight");

            // Persons to copies: the copies' centres at u 0.3 and 0.7 (either order)
            foreach (var (u0, u1) in new[] { (0.3f, 0.7f), (0.7f, 0.3f) })
            {
                Check(PreferenceSpace.Side(0.32f, u0, u1) == 0, "person near the left copy");
                Check(PreferenceSpace.Side(0.68f, u0, u1) == 1, "person near the right copy");
                Check(PreferenceSpace.Side(0.49f, u0, u1) == 0 && PreferenceSpace.Side(0.51f, u0, u1) == 1, "split at the midpoint");
                Check(PreferenceSpace.Side(0.05f, u0, u1) == -1 && PreferenceSpace.Side(0.95f, u0, u1) == -1, "persons far outside get no option");
            }
            Check(PreferenceSpace.Side(0.5f, 0.5f, 0.505f) == -1, "overlapping copies: no option");
            Check(PreferenceSpace.Side(float.NaN, 0.3f, 0.7f) == -1 && PreferenceSpace.Side(0.3f, float.NaN, 0.7f) == -1, "unknown positions: no option");
            results.Add("persons matched to copies by image position");

            string described = PreferenceSpace.Describe(shuffled, values);
            Check(described.Contains("head 0.60") && described.Contains("feet_fade 0.40"), "log text: " + described);

            return "PASS preference study mapping: " + string.Join("; ", results) +
                   ". LIMIT: CPU reference of the field; per-slot GPU values, the splat pair and the controller choice need a Unity run.";
        }
    }
}
