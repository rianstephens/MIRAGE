using System;
using System.Collections.Generic;
using System.Linq;

/// <summary>
/// Random allocation of the person DR space (README "Parameter space") without outlines: opacity and blur of each body region
/// (<see cref="BodyParts.Regions"/> with labels), bone (<see cref="Skeleton.BoneNames"/>) and face region
/// (<see cref="FaceRegions.RegionNames"/>), and the fade of the bone and face gradients. Outlines stay at 0.
/// Each parameter is applied with probability p. An applied parameter gets a level drawn uniformly from its steps: opacity and
/// blur 0.01-1 (step 0.01), fade 0.1-1 (step 0.001). A parameter that is not applied has no DR (fade: default).
/// Every parameter takes two draws (applied, level) in a fixed order over the whole space, whether or not its model is in the scene.
/// A seed therefore gives each parameter the same level in every scene and for every p, and raising p only adds parameters.
/// </summary>
public static class RandomDr
{
    public const float DefaultProbability = 0.5f;

    public sealed class Allocation
    {
        public int Seed;
        public float Probability;
        /// <summary>Body regions with DR as preset classes (opacity and blur effects over the whole distance range)</summary>
        public readonly List<MiragePresetClass> Regions = new List<MiragePresetClass>();
        /// <summary>Null when no bone has DR</summary>
        public MiragePresetBones Bones;
        /// <summary>Null when no face region has DR</summary>
        public MiragePresetFace Face;
        /// <summary>Parameters of the offered regions, bones and face regions, and how many of them are applied</summary>
        public int Parameters, Applied;
    }

    /// <summary>Body regions that the parsing models can predict, in the order of <see cref="BodyParts.Regions"/></summary>
    public static IEnumerable<BodyParts.Region> Regions => BodyParts.Regions.Where(region => region.Parts.Length > 0);

    /// <summary>Class codes of a region, as the UI's region class (PipelineUIHandler.BodyPartClassSettings)</summary>
    public static int[] ClassIds(BodyParts.Region region) => region.Parts.Select(part => BodyParts.Encode(part)).ToArray();

    /// <summary>Parameters drawn: opacity and blur per region, bone and face region, plus the two fades</summary>
    public static int SpaceSize => 2 * (Regions.Count() + Skeleton.BoneNames.Length + FaceRegions.RegionNames.Length) + 2;

    /// <param name="regionOffered">Whether the scene offers a region (by its class codes); null offers all</param>
    /// <param name="bones">Whether the scene offers bone DR (pose model)</param>
    /// <param name="face">Whether the scene offers face DR (pose and face landmark models)</param>
    public static Allocation Draw(int seed, float probability, Func<int[], bool> regionOffered = null, bool bones = true, bool face = true)
    {
        var sampler = new Sampler(new Random(seed), float.IsNaN(probability) ? DefaultProbability : Math.Min(1f, Math.Max(0f, probability)));
        var result = new Allocation { Seed = seed, Probability = sampler.Probability };

        foreach (var region in Regions)
        {
            int[] ids = ClassIds(region);
            sampler.Offered = regionOffered == null || regionOffered(ids);
            var dr = new RegionDr();
            dr.Set(sampler.Strength(), sampler.Strength());
            if (sampler.Offered && !dr.IsIdentity) result.Regions.Add(new MiragePresetClass { classIds = ids, effects = dr.ToEffects() });
        }

        sampler.Offered = bones;
        var boneItems = new List<MiragePresetBone>();
        foreach (string name in Skeleton.BoneNames)
        {
            var item = new MiragePresetBone { bone = name, opacity = sampler.Strength(), blur = sampler.Strength() };
            if (item.opacity > 0f || item.blur > 0f) boneItems.Add(item);
        }
        float boneFade = sampler.Fade(Skeleton.MinFade, Skeleton.MaxFade, Skeleton.DefaultFade);
        if (bones && boneItems.Count > 0) result.Bones = new MiragePresetBones { fade = boneFade, items = boneItems };

        sampler.Offered = face;
        var faceItems = new List<MiragePresetFaceRegion>();
        foreach (string name in FaceRegions.RegionNames)
        {
            var item = new MiragePresetFaceRegion { region = name, opacity = sampler.Strength(), blur = sampler.Strength() };
            if (item.opacity > 0f || item.blur > 0f) faceItems.Add(item);
        }
        float faceFade = sampler.Fade(FaceRegions.MinFade, FaceRegions.MaxFade, FaceRegions.DefaultFade);
        if (face && faceItems.Count > 0) result.Face = new MiragePresetFace { fade = faceFade, items = faceItems };

        result.Parameters = sampler.Parameters;
        result.Applied = sampler.Applied;
        return result;
    }

    /// <summary>Two draws per parameter: applied (u &lt; p) and the level. Counts the parameters of offered items.</summary>
    private sealed class Sampler
    {
        private readonly Random random;
        public readonly float Probability;
        public bool Offered = true;
        public int Parameters, Applied;

        public Sampler(Random random, float probability)
        {
            this.random = random;
            Probability = probability;
        }

        /// <summary>Level index in [first, last], or -1 when the parameter is not applied</summary>
        private int Next(int first, int last)
        {
            bool applied = random.NextDouble() < Probability;
            int level = random.Next(first, last + 1);
            if (Offered)
            {
                Parameters++;
                if (applied) Applied++;
            }
            return applied ? level : -1;
        }

        /// <summary>Opacity or blur strength: 0.01-1 in steps of 0.01 (as RegionDr quantizes), 0 when not applied</summary>
        public float Strength()
        {
            int level = Next(1, 100);
            return level < 0 ? 0f : (float)(level / 100.0);
        }

        /// <summary>Gradient fade: min-max in steps of 0.001 (as GradientDrSet quantizes), the default when not applied</summary>
        public float Fade(float min, float max, float fallback)
        {
            int level = Next((int)Math.Round(min * 1000.0), (int)Math.Round(max * 1000.0));
            return level < 0 ? fallback : (float)(level / 1000.0);
        }
    }
}
