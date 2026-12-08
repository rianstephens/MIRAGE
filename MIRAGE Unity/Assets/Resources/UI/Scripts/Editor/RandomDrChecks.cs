using System;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json;

namespace Mirage.Validation
{
    /// <summary>
    /// Checks of <see cref="RandomDr"/> without Unity (Tests/Validate-PresetsUi.ps1; also MIRAGE > Validate > Random DR checks):
    ///  1. 58 parameters are drawn (opacity, blur, fades) over 7 regions; p = 0 applies none, p = 1 applies all; no outline at any p.
    ///  2. Levels lie on their steps and ranges (opacity, blur 0.01-1 by 0.01; fade 0.1-1 by 0.001) and survive the
    ///     quantization of the UI sets (RegionDr, BoneDrSet, FaceDrSet).
    ///  3. A seed gives one allocation; raising p only adds parameters with the same levels; missing models do not change the levels of
    ///     the offered parameters.
    ///  4. Over 400 seeds at p = 0.5 the applied share is 0.5 and the mean strength 0.505 (uniform on 0.01-1).
    /// </summary>
    public static class RandomDrChecks
    {
        public static string Run()
        {
            Check(RandomDr.SpaceSize == 58 && RandomDr.Regions.Count() == 7, "the random draw must have 58 parameters over 7 regions");
            var none = RandomDr.Draw(7, 0f);
            Check(none.Applied == 0 && none.Parameters == 58 && none.Regions.Count == 0 && none.Bones == null && none.Face == null, "p = 0 must apply nothing");
            var all = RandomDr.Draw(7, 1f);
            Check(all.Applied == 58 && all.Regions.Count == 7 && all.Bones.items.Count == Skeleton.BoneNames.Length &&
                  all.Face.items.Count == FaceRegions.RegionNames.Length, "p = 1 must apply all 58 parameters");

            var strengths = all.Bones.items.SelectMany(b => new[] { b.opacity, b.blur }).Concat(all.Face.items.SelectMany(f => new[] { f.opacity, f.blur })).ToList();
            var outlines = all.Bones.items.Select(b => b.outline).Concat(all.Face.items.Select(f => f.outline)).ToList();
            foreach (var region in all.Regions)
            {
                var dr = new RegionDr();
                dr.Load(region.effects);
                strengths.Add(dr.Opacity);
                strengths.Add(dr.Blur);
                outlines.Add(dr.OutlinePx);
            }
            Check(outlines.All(v => v == 0f) && all.Regions.All(region => region.effects.All(effect => effect.effect != "Outline")),
                  "random DR must not apply outlines");
            Check(strengths.All(v => v >= 0.01f && v <= 1f && OnGrid(v, 100)) &&
                  new[] { all.Bones.fade, all.Face.fade }.All(v => v >= 0.1f && v <= 1f && OnGrid(v, 1000)), "levels outside their range or steps");
            var bones = new BoneDrSet();
            bones.Load(all.Bones);
            var face = new FaceDrSet();
            face.Load(all.Face);
            Check(Json(bones.ToPreset()) == Json(all.Bones) && Json(face.ToPreset()) == Json(all.Face), "drawn levels change in the UI sets (quantization)");

            Check(Json(RandomDr.Draw(42, 0.5f)) == Json(RandomDr.Draw(42, 0.5f)) && Json(RandomDr.Draw(42, 0.5f)) != Json(RandomDr.Draw(43, 0.5f)),
                  "a seed must give one allocation");
            int[] legIds = RandomDr.ClassIds(BodyParts.Regions.Single(r => r.Name == "Legs"));
            for (int seed = 0; seed < 50; seed++)
            {
                var low = Levels(RandomDr.Draw(seed, 0.3f));
                var high = Levels(RandomDr.Draw(seed, 0.7f));
                var full = Levels(RandomDr.Draw(seed, 1f));
                Check(low.All(pair => high.TryGetValue(pair.Key, out float v) && v == pair.Value) && high.All(pair => full[pair.Key] == pair.Value),
                      "raising p must only add parameters, with the same levels");
                var legs = RandomDr.Draw(seed, 0.5f, ids => ids.SequenceEqual(legIds), false, false);
                var everything = Levels(RandomDr.Draw(seed, 0.5f));
                Check(legs.Parameters == 2 && legs.Bones == null && legs.Face == null && Levels(legs).All(pair => everything[pair.Key] == pair.Value),
                      "missing models must not change the levels of the offered parameters");
            }

            int applied = 0, parameters = 0, strengthCount = 0;
            double strengthSum = 0;
            for (int seed = 0; seed < 400; seed++)
            {
                var a = RandomDr.Draw(seed, 0.5f);
                applied += a.Applied;
                parameters += a.Parameters;
                foreach (var pair in Levels(a).Where(pair => pair.Key.EndsWith(" opacity") || pair.Key.EndsWith(" blur")))
                {
                    strengthSum += pair.Value;
                    strengthCount++;
                }
            }
            double rate = applied / (double)parameters, mean = strengthSum / strengthCount;
            Check(Math.Abs(rate - 0.5) < 0.01 && Math.Abs(mean - 0.505) < 0.015,
                  $"p = 0.5 applied {rate:0.000} of the parameters, mean strength {mean:0.000} (expected 0.5, 0.505)");
            return $"PASS random DR: 58 parameters, no outlines, levels on their steps and ranges, one allocation per seed, monotone in p, " +
                   $"missing models keep the other levels, p = 0.5 over 400 seeds: {rate:0.000} applied, mean strength {mean:0.000}";
        }

        /// <summary>
        /// Levels of an allocation by parameter (region, bone or face item and axis). Parameters without DR are left out, and so is a fade
        /// at its default (not applied).
        /// </summary>
        public static Dictionary<string, float> Levels(RandomDr.Allocation a)
        {
            var levels = new Dictionary<string, float>();
            foreach (var region in a.Regions)
            {
                var dr = new RegionDr();
                dr.Load(region.effects);
                string key = "region " + MiragePresetStore.ClassKey(region.classIds);
                levels[key + " opacity"] = dr.Opacity;
                levels[key + " blur"] = dr.Blur;
                levels[key + " outline"] = dr.OutlinePx;
            }
            if (a.Bones != null)
            {
                if (a.Bones.fade != Skeleton.DefaultFade) levels["bone fade"] = a.Bones.fade;
                foreach (var b in a.Bones.items)
                {
                    levels["bone " + b.bone + " opacity"] = b.opacity;
                    levels["bone " + b.bone + " blur"] = b.blur;
                    levels["bone " + b.bone + " outline"] = b.outline;
                }
            }
            if (a.Face != null)
            {
                if (a.Face.fade != FaceRegions.DefaultFade) levels["face fade"] = a.Face.fade;
                foreach (var f in a.Face.items)
                {
                    levels["face " + f.region + " opacity"] = f.opacity;
                    levels["face " + f.region + " blur"] = f.blur;
                    levels["face " + f.region + " outline"] = f.outline;
                }
            }
            return levels.Where(pair => pair.Value != 0f).ToDictionary(pair => pair.Key, pair => pair.Value);
        }

        public static string Json(object value) => JsonConvert.SerializeObject(value);

        private static bool OnGrid(float value, double steps) => Math.Abs(value * steps - Math.Round(value * steps)) < 1e-3;

        private static void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("FAIL random DR: " + message);
        }
    }
}
