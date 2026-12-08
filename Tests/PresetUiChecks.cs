using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEngine;
using UnityEngine.UI;
using UnityEngine.UI.Extensions;

public static class PresetUiChecks
{
    private static void Check(bool condition, string message) { if (!condition) throw new Exception(message); }
    private static object Invoke(object target, string method) => target.GetType().GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic).Invoke(target, null);
    private static List<ClassPanel> Cards(PipelineUIHandler ui) => (List<ClassPanel>)typeof(PipelineUIHandler).GetField("classPanels", BindingFlags.Instance | BindingFlags.NonPublic).GetValue(ui);
    private static T Attach<T>(string label, T component) where T : Component => new GameObject(label).Add(component);
    private static GameObject Asset(string name, Func<GameObject> factory) => new GameObject(name) { IsAsset = true, Factory = factory };
    private static T Child<T>(GameObject parent, string label, T component) where T : Component
    {
        var child = new GameObject(label); child.transform.parent = parent.transform; parent.transform.Children.Add(child); return child.Add(component);
    }
    private static GameObject ClassCard()
    {
        var go = new GameObject("Class card");
        go.Add(new ClassPanel { classNameText = Child(go, "Name", new TMPro.TMP_Text()), container = go.transform, effectPanels = new List<EffectPanel>() });
        return go;
    }
    private static GameObject Checkbox()
    {
        var go = new GameObject("Checkbox");
        var script = go.Add(new ToggleClass { text = Child(go, "Name", new TMPro.TMP_Text()) });
        go.Add(new Toggle { Changed = script.OnToggle });
        return go;
    }
    private static Slider Parameter(GameObject go, string name, float minimum, float maximum)
    {
        return Child(go, name, new Slider { minValue = minimum, maxValue = maximum });
    }
    private static GameObject EffectCard(EffectType type)
    {
        var go = new GameObject("Effect card");
        var panel = go.Add(new EffectPanel
        {
            effectType = type, effectName = Child(go, "Name", new TMPro.TMP_Text()),
            effectIcon = Child(go, "Icon", new Image()), ColorButton = Child(go, "Color", new Image()),
            MinMaxSlider = Child(go, "Range", new MinMaxSlider())
        });
        if (type == EffectType.Opacity)
        {
            var opacity = Parameter(go, "Opacity", 0, 1);
            opacity.gameObject.Add(new OpacitySlider { effectPanel = panel, sliderText = Child(go, "Opacity label", new TMPro.TMP_Text()) });
        }
        if (type == EffectType.GaussianBlur)
            go.Add(new GaussianBlurSlider
            {
                effectPanel = panel, RadiusSlider = Parameter(go, "Radius", 0, 30), SigmaSlider = Parameter(go, "Sigma", 0, 16),
                RadiusText = Child(go, "Radius label", new TMPro.TMP_Text()), SigmaText = Child(go, "Sigma label", new TMPro.TMP_Text())
            });
        if (type == EffectType.Kuwahara)
            go.Add(new KuwaharaSlider
            {
                effectPanel = panel, RadiusSlider = Parameter(go, "Radius", 1, 10), SectorSlider = Parameter(go, "Sectors", 2, 16),
                StrengthSlider = Parameter(go, "Strength", 0, 4), RadiusText = Child(go, "Radius label", new TMPro.TMP_Text()),
                SectorText = Child(go, "Sector label", new TMPro.TMP_Text()), StrengthText = Child(go, "Strength label", new TMPro.TMP_Text())
            });
        return go;
    }
    private sealed class Fixture
    {
        public PipelineUIHandler Ui; public DepthEstimationRunner Depth; public InpaintingRunner Inpainting;
        public EffectSelectorPanel Selector; public PresetProbeHandler Removal;
        public PoseRunner Pose; public FaceRunner Face; public Dictionary<EffectType, PostProcessor> BoneEffects = new Dictionary<EffectType, PostProcessor>();
    }
    private static Fixture Setup(string directory, bool withPose = false, bool withFace = false, bool withParts = false)
    {
        UnityEngine.Object.Registry.Clear();
        Application.persistentDataPath = directory;
        PipelineUIHandler.Instance = null; EffectSelectorPanel.Instance = null; EffectColorHandler.Instance = null; StudyManager.Instance = null;
        var fixture = new Fixture();
        Attach("Segmentation", new YOLOSegmentationRunner());
        fixture.Depth = Attach("Depth", new DepthEstimationRunner { ModelAsset = new UnityEngine.Object { name = "DA3-SMALL" } });
        fixture.Inpainting = Attach("MI-GAN", new InpaintingRunner());
        Attach("Pipeline", new Pipeline { ActiveInpaintingModel = fixture.Inpainting });
        if (withPose)
        {
            fixture.Pose = Attach("Pose", new PoseRunner { ModelAsset = new UnityEngine.Object { name = "yolo26n-pose" } });
            foreach (var type in new[] { EffectType.Opacity, EffectType.GaussianBlur, EffectType.Outline, EffectType.ColorArea })
                fixture.BoneEffects[type] = Attach(type + " processor", new PostProcessor { Type = type });
        }
        if (withFace) fixture.Face = Attach("Face", new FaceRunner { ModelAsset = new UnityEngine.Object { name = "face_landmarker" } });
        if (withParts) Attach("Parts", new PartParsingRunner { ModelAsset = new UnityEngine.Object { name = "schp" } });
        fixture.Selector = Attach("Effect selector", new EffectSelectorPanel
        {
            EffectPanelPrefab = Asset("Effect asset", () => EffectCard(EffectType.Outline)),
            InpaintingEffectPanelPrefab = Asset("Removal asset", () => EffectCard(EffectType.Inpainting)),
            OpacityEffectPanelPrefab = Asset("Opacity asset", () => EffectCard(EffectType.Opacity)),
            GaussianBlurEffectPanelPrefab = Asset("Blur asset", () => EffectCard(EffectType.GaussianBlur)),
            KuwaharaEffectPanelPrefab = Asset("Painterly asset", () => EffectCard(EffectType.Kuwahara))
        });
        EffectSelectorPanel.Instance = fixture.Selector;
        foreach (EffectType type in Enum.GetValues(typeof(EffectType)))
        {
            var handler = Attach(type.ToString(), new PresetProbeHandler { Type = type });
            if (type == EffectType.Inpainting) fixture.Removal = handler;
        }
        fixture.Ui = Attach("Settings", new PipelineUIHandler
        {
            ClassSettings = new List<ClassSetting> { new ClassSetting { ClassName = "Person", ClassID = new[] { 0 } }, new ClassSetting { ClassName = "Car", ClassID = new[] { 2, 7 } } },
            LayerSettings = new List<Toggle> { Attach("Overlay", new Toggle { isOn = true }) },
            CheckBoxContainer = new GameObject("Checkbox container").transform, CheckBoxPrefab = Asset("Checkbox asset", Checkbox),
            ClassContainer = new GameObject("Class container").transform, ClassPanelPrefab = Asset("Class asset", ClassCard),
            depth = Attach("Depth toggle", new Toggle()), inpainting = Attach("Removal toggle", new Toggle())
        });
        Invoke(fixture.Ui, "Awake");
        var start = (IEnumerator)Invoke(fixture.Ui, "Start");
        Check(start.MoveNext() && !fixture.Ui.IsReady, "Readiness did not wait for scene Start barrier");
        Check(!start.MoveNext() && fixture.Ui.IsReady, "Readiness was not reached after the lifecycle barrier");
        return fixture;
    }
    private static EffectPanel Add(Fixture fixture, EffectType type, Color color, float minimum = 0, float maximum = 100)
    {
        var category = fixture.Ui.ClassSettings[1];
        fixture.Ui.ToggleClass(true, category);
        var card = Cards(fixture.Ui).Single();
        var effect = EffectCard(type).GetComponent<EffectPanel>();
        effect.effectType = type;
        card.AddEffectPanel(effect);
        effect.RestorePreset(new MiragePresetEffect { effect = type.ToString(), minimum = minimum, maximum = maximum, rgba = new[] { color.r, color.g, color.b, color.a } });
        return effect;
    }
    private static void CheckRegionDr()
    {
        var dr = new RegionDr();
        Check(dr.IsIdentity && dr.ToEffects().Count == 0, "Untouched region must emit no effects");
        dr.Set(1f, 0f);
        var fullRemoval = dr.ToEffects().Single();
        Check(fullRemoval.effect == "Opacity" && fullRemoval.rgba[3] == 0f, "Opacity DR 1 must store object opacity 0");
        dr.Set(0.4f, 1f);
        var effects = dr.ToEffects();
        Check(effects.Count == 2 && effects[1].effect == "GaussianBlur" &&
              effects[1].rgba[0] <= 30f / 255f + 1e-6f && effects[1].rgba[1] <= 16f / 255f + 1e-6f, "Blur must stay within the preset limits");
        var restored = new RegionDr();
        restored.Load(effects);
        Check(restored.Opacity == 0.4f && restored.Blur == 1f, "Region DR did not survive a preset round trip");
        restored.Set(0.37f, 0.62f);
        var again = new RegionDr();
        again.Load(restored.ToEffects());
        Check(again.Opacity == restored.Opacity && again.Blur == restored.Blur, "Fractional region DR did not round-trip");
        restored.SetOutline(250f);
        Check(restored.OutlinePx == 50, "Outline must be capped at 50 px");
        restored.SetOutline(30f);
        var outlined = restored.ToEffects().Single(e => e.effect == "Outline");
        Check(outlined.width == 30f && outlined.rgba.All(v => v == 1f), "Outline effect must be white and store its width in pixels");
        again.Load(restored.ToEffects());
        Check(again.OutlinePx == 30, "Outline width did not round-trip");
        var none = new RegionDr();
        none.SetOutline(0f);
        Check(none.IsIdentity && none.ToEffects().Count == 0, "Outline 0 must emit no effect");
        var preset = new MiragePreset { schemaVersion = MiragePreset.CurrentVersion, name = "r", depthUnits = "relative", layers = new List<MiragePresetLayer>(), runners = new List<MiragePresetRunner>(),
            classes = new List<MiragePresetClass> { new MiragePresetClass { classIds = BodyParts.Regions.Single(r => r.Name == "Legs").Parts.Select(p => BodyParts.Encode(p)).ToArray(), effects = restored.ToEffects() } } };
        Check(MiragePresetStore.Validate(preset, out string error), "Region preset rejected by validator: " + error);
    }

    /// <summary>Bone-gradient card: UI state -> pose runner, effect processors, inpainting; preset round trip; scene without pose model</summary>
    private static void CheckBoneCard(string directory)
    {
        Fixture fixture = Setup(directory, true);
        var bonesSetting = fixture.Ui.ClassSettings.Single(setting => setting.IsBoneCard);
        Check(!bonesSetting.IsBodyPart, "The bone card must not be treated as a body part");
        fixture.Ui.ToggleClass(true, bonesSetting);
        var card = Cards(fixture.Ui).Single();
        Check(card.BoneDr != null && card.Dr == null, "The bone card must edit bone DR");
        card.BoneDr.Bones[Skeleton.Belly].Set(1f, 0.5f);
        card.BoneDr.Bones[Skeleton.Head].SetOutline(10f);
        card.BoneDr.SetFade(0.5f);
        Check(fixture.Ui.ApplyChanges(), fixture.Ui.LastPresetError);
        Check(fixture.Pose.IsEnabled && fixture.Pose.Fade == 0.5f && fixture.Pose.Values[Skeleton.Belly].Opacity == 1f &&
              Math.Abs(fixture.Pose.Values[Skeleton.Belly].Blur - 0.5f) < 1e-5f && fixture.Pose.Values[Skeleton.Head].Outline == 10f, "Bone DR did not reach the pose model");
        Check(fixture.BoneEffects[EffectType.Opacity].BoneDrRequested && fixture.BoneEffects[EffectType.GaussianBlur].BoneDrRequested &&
              fixture.BoneEffects[EffectType.Outline].BoneDrRequested && fixture.BoneEffects[EffectType.Outline].BoneOutlinePx == 10f &&
              !fixture.BoneEffects[EffectType.ColorArea].BoneDrRequested, "Effects did not get the bone field");
        Check(fixture.Removal.Values.Any(setting => setting.ClassID == BodyParts.PersonClassId) && fixture.Inpainting.IsEnabled, "Bone opacity must inpaint whole persons");
        Check(fixture.Ui.SavePreset("Bones example"), fixture.Ui.LastPresetError);
        fixture.Ui.ToggleClass(false, bonesSetting);
        Check(Cards(fixture.Ui).Count == 0, "Bone card was not removed");
        Check(fixture.Ui.LoadPreset("Bones example"), fixture.Ui.LastPresetError);
        var restored = Cards(fixture.Ui).Single();
        Check(restored.BoneDr != null && restored.BoneDr.Fade == 0.5f && restored.BoneDr.Bones[Skeleton.Belly].Opacity == 1f &&
              restored.BoneDr.Bones[Skeleton.Head].OutlinePx == 10 && restored.BoneDr.Bones[Skeleton.Chest].IsIdentity, "Bone card did not restore");
        Check(fixture.Ui.LoadPreset("Outline people"), fixture.Ui.LastPresetError);
        Check(!fixture.Pose.IsEnabled && !fixture.BoneEffects[EffectType.Opacity].BoneDrRequested &&
              !fixture.Removal.Values.Any(setting => setting.ClassID == BodyParts.PersonClassId), "Bone DR stayed active after loading a preset without bones");
        // Without the pose model the bone preset is rejected and nothing changes
        Fixture noPose = Setup(directory);
        var before = Cards(noPose.Ui).ToList();
        Check(!noPose.Ui.ClassSettings.Any(setting => setting.IsBoneCard), "Bone card offered without the pose model");
        Check(!noPose.Ui.LoadPreset("Bones example") && noPose.Ui.LastPresetError.Contains("pose model") && Cards(noPose.Ui).SequenceEqual(before), "Bone preset not rejected without the pose model");
    }

    /// <summary>Face-gradient card: UI state -> face and pose stages, effect processors, inpainting; preset round trip; scene without face model</summary>
    private static void CheckFaceCard(string directory)
    {
        Fixture fixture = Setup(directory, true, true);
        var faceSetting = fixture.Ui.ClassSettings.Single(setting => setting.IsFaceCard);
        Check(!faceSetting.IsBodyPart && !faceSetting.IsBoneCard, "The face card must not be treated as a body part or as the bone card");
        fixture.Ui.ToggleClass(true, faceSetting);
        var card = Cards(fixture.Ui).Single();
        Check(card.FaceDr != null && card.BoneDr == null && card.Dr == null, "The face card must edit face DR");
        card.FaceDr.Regions[FaceRegions.Mouth].Set(1f, 0.5f);
        card.FaceDr.Regions[FaceRegions.LeftEye].SetOutline(8f);
        card.FaceDr.SetFade(0.4f);
        Check(fixture.Ui.ApplyChanges(), fixture.Ui.LastPresetError);
        Check(fixture.Face.IsEnabled && fixture.Pose.IsEnabled, "Face DR must run the face stage and the pose stage it depends on");
        Check(fixture.Face.Fade == 0.4f && fixture.Face.Values[FaceRegions.Mouth].Opacity == 1f &&
              Math.Abs(fixture.Face.Values[FaceRegions.Mouth].Blur - 0.5f) < 1e-5f && fixture.Face.Values[FaceRegions.LeftEye].Outline == 8f, "Face DR did not reach the face model");
        Check(!fixture.Pose.UsesOpacity && !fixture.Pose.UsesBlur, "Face DR must not set bone DR");
        Check(fixture.BoneEffects[EffectType.Opacity].BoneDrRequested && fixture.BoneEffects[EffectType.GaussianBlur].BoneDrRequested &&
              fixture.BoneEffects[EffectType.Outline].BoneDrRequested && fixture.BoneEffects[EffectType.Outline].BoneOutlinePx == 8f &&
              !fixture.BoneEffects[EffectType.ColorArea].BoneDrRequested, "Effects did not get the face field");
        Check(fixture.Removal.Values.Any(setting => setting.ClassID == BodyParts.PersonClassId) && fixture.Inpainting.IsEnabled, "Face opacity must inpaint whole persons");
        Check(fixture.Ui.SavePreset("Face example"), fixture.Ui.LastPresetError);
        fixture.Ui.ToggleClass(false, faceSetting);
        Check(Cards(fixture.Ui).Count == 0, "Face card was not removed");
        Check(fixture.Ui.LoadPreset("Face example"), fixture.Ui.LastPresetError);
        var restored = Cards(fixture.Ui).Single();
        Check(restored.FaceDr != null && restored.FaceDr.Fade == 0.4f && restored.FaceDr.Regions[FaceRegions.Mouth].Opacity == 1f &&
              restored.FaceDr.Regions[FaceRegions.LeftEye].OutlinePx == 8 && restored.FaceDr.Regions[FaceRegions.Nose].IsIdentity, "Face card did not restore");
        Check(fixture.Ui.LoadPreset("Outline people"), fixture.Ui.LastPresetError);
        Check(!fixture.Face.IsEnabled && !fixture.Pose.IsEnabled && !fixture.BoneEffects[EffectType.Opacity].BoneDrRequested &&
              !fixture.Removal.Values.Any(setting => setting.ClassID == BodyParts.PersonClassId), "Face DR stayed active after loading a preset without face DR");
        // Without the face landmark model the face preset is rejected and nothing changes
        Fixture noFace = Setup(directory, true);
        var before = Cards(noFace.Ui).ToList();
        Check(!noFace.Ui.ClassSettings.Any(setting => setting.IsFaceCard), "Face card offered without the face landmark model");
        Check(!noFace.Ui.LoadPreset("Face example") && noFace.Ui.LastPresetError.Contains("face landmark model") && Cards(noFace.Ui).SequenceEqual(before),
              "Face preset not rejected without the face landmark model");
    }

    /// <summary>Random DR (RandomDrChecks: sampler) and the Random/Reset path of the settings UI</summary>
    private static string CheckRandomDr(string directory)
    {
        string sampler = Mirage.Validation.RandomDrChecks.Run();
        // Settings UI: Random replaces all cards with the drawn regions, bones and face regions; Reset removes them and the models
        Fixture fixture = Setup(directory, true, true, true);
        Check(fixture.Ui.ApplyRandomDr(11, 1f, out RandomDr.Allocation drawn), fixture.Ui.LastPresetError);
        var cards = Cards(fixture.Ui);
        Check(drawn.Applied == 58 && cards.Count == 9 && cards.Count(card => card.Dr != null) == 7 && fixture.Ui.ActivePresetName == "Random DR 11",
              "Random DR must show 7 region cards, the bone card and the face card");
        Check(Mirage.Validation.RandomDrChecks.Json(cards.Single(card => card.BoneDr != null).BoneDr.ToPreset()) == Mirage.Validation.RandomDrChecks.Json(drawn.Bones), "The bone card does not show the drawn levels");
        Check(fixture.Pose.IsEnabled && fixture.Face.IsEnabled && fixture.Inpainting.IsEnabled && fixture.Removal.Values.Any(setting => setting.ClassID == BodyParts.PersonClassId),
              "Random DR did not start the pose, face and inpainting models");
        Check(fixture.Ui.SavePreset("Random kept"), fixture.Ui.LastPresetError);
        Check(fixture.Ui.ResetDr() && Cards(fixture.Ui).Count == 0 && !fixture.Pose.IsEnabled && !fixture.Face.IsEnabled && !fixture.Inpainting.IsEnabled &&
              fixture.Removal.Values.Count == 0 && !fixture.BoneEffects[EffectType.Opacity].BoneDrRequested, "Reset left DR active");
        Check(fixture.Ui.LoadPreset("Random kept") && Cards(fixture.Ui).Count == 9, "A saved random allocation did not load");
        Fixture noFace = Setup(Path.Combine(directory, "no-face"), true, false, true);
        Check(noFace.Ui.ApplyRandomDr(11, 1f, out drawn) && drawn.Parameters == 37 && drawn.Face == null && Cards(noFace.Ui).Count == 8,
              "Random DR without the face model must skip the 21 face parameters");
        Check(!noFace.BoneEffects[EffectType.Outline].BoneDrRequested && !noFace.Ui.GetEffectSettings(EffectType.Outline).Any(), "Random DR applied an outline");
        return sampler.Replace("PASS ", "") + "; Random and Reset in the settings UI";
    }

    public static string Run()
    {
        CheckRegionDr();
        string directory = Path.Combine(Path.GetTempPath(), "mirage-preset-ui-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            Fixture fixture = Setup(directory);
            Check(fixture.Ui.GetPresetNames().SequenceEqual(new[] { "Blur people", "Outline people", "Remove people" }), "Starter presets missing or incorrectly ordered");
            Check(Cards(fixture.Ui).Count == 0, "Startup silently selected a removal preset");
            Add(fixture, EffectType.Opacity, new Color(1, 1, 1, 0.25f), 5, 80);
            Add(fixture, EffectType.Inpainting, Color.white, 5, 80);
            Add(fixture, EffectType.GaussianBlur, new Color(12f / 255f, 4f / 255f, 1, 1));
            Add(fixture, EffectType.Kuwahara, new Color(3f / 255f, 8f / 255f, 2f / 255f, 1));
            Check(fixture.Ui.SavePreset("Car details"), fixture.Ui.LastPresetError);
            Check(fixture.Removal.Values.Count == 2 && fixture.Removal.Values.All(setting => setting is InpaintingSetting), "Opacity dependency was duplicated or lost its concrete type");
            Check(fixture.Depth.IsEnabled && fixture.Inpainting.IsEnabled, "Required models were not enabled directly");
            fixture.Ui.ToggleClass(false, fixture.Ui.ClassSettings[1]);
            Check(fixture.Ui.LoadPreset("Car details"), fixture.Ui.LastPresetError);
            var restored = Cards(fixture.Ui).Single();
            Check(restored.ClassSetting.ClassID.SequenceEqual(new[] { 2, 7 }) && restored.effectPanels.Count == 4, "Cards/category group were not rebuilt");
            var opacity = restored.effectPanels.Single(effect => effect.effectType == EffectType.Opacity);
            var opacitySlider = opacity.GetComponentInChildren<OpacitySlider>(true);
            Check(opacity.MinValue == 5 && opacity.MaxValue == 80 && opacitySlider.GetComponent<Slider>().value == 0.25f, "Range/opacity controls did not restore");
            Invoke(opacitySlider, "Start");
            Check(opacity.color.a == 0.25f, "Opacity Start overwrote the loaded value");
            var blur = restored.effectPanels.Single(effect => effect.effectType == EffectType.GaussianBlur);
            var blurSlider = blur.GetComponentInChildren<GaussianBlurSlider>(true);
            Check(blurSlider.RadiusSlider.value == 12 && blurSlider.SigmaSlider.value == 4, "Blur controls did not restore");
            Invoke(blurSlider, "Start");
            Check(Math.Abs(blur.color.r - 12f / 255f) < 0.00001f && Math.Abs(blur.color.g - 4f / 255f) < 0.00001f, "Blur Start overwrote packed parameters");
            var painterly = restored.effectPanels.Single(effect => effect.effectType == EffectType.Kuwahara);
            var painterlySlider = painterly.GetComponentInChildren<KuwaharaSlider>(true);
            Invoke(painterlySlider, "Start");
            Check(painterlySlider.RadiusSlider.value == 3 && painterlySlider.SectorSlider.value == 8 && painterlySlider.StrengthSlider.value == 2, "Painterly controls did not restore");
            Check(Math.Abs(painterly.color.b - 2f / 255f) < 0.00001f, "Painterly Start overwrote packed strength");
            var before = Cards(fixture.Ui).Single();
            int changes = UnityEngine.Object.FindAnyObjectByType<Pipeline>().SettingsChanges;
            File.WriteAllText(Path.Combine(fixture.Ui.PresetDirectory, "Broken.json"), "{}");
            Check(!fixture.Ui.LoadPreset("Broken") && ReferenceEquals(before, Cards(fixture.Ui).Single()), "Malformed load mutated the active UI");
            Check(UnityEngine.Object.FindAnyObjectByType<Pipeline>().SettingsChanges == changes, "Rejected load notified the pipeline of a settings change");
            fixture.Depth.UsesMetricDepth = true;
            Check(!fixture.Ui.LoadPreset("Car details") && ReferenceEquals(before, Cards(fixture.Ui).Single()), "Depth-unit mismatch mutated the UI");
            fixture.Depth.UsesMetricDepth = false; fixture.Depth.ModelAsset.name = "Another-relative-model";
            Check(!fixture.Ui.LoadPreset("Car details"), "Relative model mismatch was silently accepted");
            fixture.Depth.ModelAsset.name = "DA3-SMALL";
            Check(fixture.Ui.LoadPreset("Outline people"), fixture.Ui.LastPresetError);
            Check(!fixture.Depth.IsEnabled && !fixture.Inpainting.IsEnabled && Cards(fixture.Ui).Single().ClassSetting.ClassID.Single() == 0, "Outline example enabled expensive models or selected wrong category");
            var legacyVisibility = Attach("ESC control", new UIToggleHandler { value = false });
            legacyVisibility.OnToggle.AddPersistentListener(fixture.Ui, fixture.Ui.ToggleUI);
            fixture.Ui.ToggleUI(true);
            Check(legacyVisibility.value, "Opening settings from a button did not synchronize ESC state");
            Mirage.Usability.MirageOperatorPanel.IsVisible = true;
            Input.CancelPressed = true; Invoke(legacyVisibility, "Update");
            Check(fixture.Ui.gameObject.activeSelf && legacyVisibility.value, "ESC changed the effects panel behind modal help");
            Mirage.Usability.MirageOperatorPanel.IsVisible = false;
            Input.CancelPressed = true; Invoke(legacyVisibility, "Update");
            Check(!fixture.Ui.gameObject.activeSelf && !legacyVisibility.value, "First ESC after opening from a button did not apply and close");
            Input.CancelPressed = true; Invoke(legacyVisibility, "Update");
            Check(fixture.Ui.gameObject.activeSelf && legacyVisibility.value, "ESC did not reopen the applied settings");
            var range = Cards(fixture.Ui).Single().effectPanels.Single().MinMaxSlider;
            range.SetValues(90, 80, false);
            Input.CancelPressed = true; Invoke(legacyVisibility, "Update");
            Check(fixture.Ui.gameObject.activeSelf && legacyVisibility.value, "Failed Apply hid settings or desynchronized ESC");
            range.SetValues(0, 100, false);
            Fixture nextSession = Setup(directory);
            Check(Cards(nextSession.Ui).Single().effectPanels.Single().effectType == EffectType.Outline, "Last applied preset did not restore in a fresh UI session");
            string unavailable = Path.Combine(directory, "readonly-profile");
            Directory.CreateDirectory(Path.Combine(unavailable, "MIRAGE"));
            File.WriteAllText(Path.Combine(unavailable, "MIRAGE", "Presets"), "blocked folder");
            Fixture fallback = Setup(unavailable);
            Check(fallback.Ui.GetPresetNames().Length == 3 && fallback.Ui.LoadPreset("Outline people"), "Unwritable storage prevented the built-in first-run example");
            CheckBoneCard(Path.Combine(directory, "bones"));
            CheckFaceCard(Path.Combine(directory, "face"));
            string random = CheckRandomDr(Path.Combine(directory, "random"));
            return "PASS: actual preset UI lifecycle, bone-gradient card (apply, presets, scene without pose model), face-gradient card (apply, presets, scene without face model), " + random + ", starter/read-only fallback, card/control restoration, typed opacity dependency, Start callbacks, last session, ESC visibility, and invalid-load/unit/model rejection.";
        }
        finally { Directory.Delete(directory, true); }
    }
}
