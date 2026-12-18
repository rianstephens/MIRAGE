using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.UI;

/// <summary>Apply effect changes and save/load portable, named operator presets.</summary>
public class PipelineUIHandler : MonoBehaviour
{
    public static PipelineUIHandler Instance;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetStaticState()
    {
        Instance = null;
    }
    public List<ClassSetting> ClassSettings;
    public List<Toggle> LayerSettings;
    public Transform CheckBoxContainer;
    public GameObject CheckBoxPrefab;
    public Transform ClassContainer;
    public GameObject ClassPanelPrefab;
    public List<IEffectHandler> effectHandlers = new List<IEffectHandler>();
    public Toggle depth;
    public Toggle inpainting;
    public bool RestoreLastSession = true;

    public bool IsReady { get; private set; }
    public string LastPresetError { get; private set; }
    public string ActivePresetName { get; private set; }
    public string PresetDirectory => Path.Combine(Application.persistentDataPath, "MIRAGE", "Presets");

    private readonly List<ClassPanel> classPanels = new List<ClassPanel>();
    private readonly List<ToggleClass> classToggles = new List<ToggleClass>();
    private readonly Dictionary<EffectType, List<EffectSetting>> effectSettings = new Dictionary<EffectType, List<EffectSetting>>();
    private readonly Dictionary<string, MiragePreset> starterPresets = new Dictionary<string, MiragePreset>(StringComparer.OrdinalIgnoreCase);
    private MiragePresetStore store;
    private DepthEstimationRunner depthRunner;
    private InpaintingRunner inpaintingRunner;
    private YOLOSegmentationRunner segmentationRunner;
    private EffectSelectorPanel effectSelector;
    private PartParsingRunner partParsingRunner;
    private PoseRunner poseRunner;
    private FaceRunner faceRunner;
    // Body parts (optional SCHP model), the bone card (optional pose model) and the face card (optional face landmark model) are listed
    // on a second page of the class column
    private readonly List<GameObject> objectToggles = new List<GameObject>();
    private readonly List<GameObject> bodyPartToggles = new List<GameObject>();

    private void Awake()
    {
        Instance = this;
        store = new MiragePresetStore(PresetDirectory);
        if (ClassSettings == null) ClassSettings = new List<ClassSetting>();
        if (LayerSettings == null) LayerSettings = new List<Toggle>();
        foreach (EffectType type in Enum.GetValues(typeof(EffectType)))
            effectSettings[type] = new List<EffectSetting>();
        AddBodyPartClasses();
        AddBoneCard();
        AddFaceCard();
        if (CheckBoxPrefab == null || CheckBoxContainer == null) return;
        foreach (var setting in ClassSettings)
        {
            var checkbox = Instantiate(CheckBoxPrefab, CheckBoxContainer).GetComponent<ToggleClass>();
            if (checkbox == null) continue;
            if (checkbox.text != null) checkbox.text.text = setting.ClassName;
            checkbox.ClassSetting = setting;
            classToggles.Add(checkbox);
            if (setting.IsBodyPart || setting.IsBoneCard || setting.IsFaceCard)
            {
                checkbox.gameObject.SetActive(false);
                bodyPartToggles.Add(checkbox.gameObject);
            }
            else objectToggles.Add(checkbox.gameObject);
        }
        BuildBodyPartPageSwitch();
    }

    /// <summary>
    /// Body parts are only offered if the PartParsing model (SCHP) is part of the scene and has an ONNX assigned.
    /// They are regular classes (with body part IDs, see BodyParts.cs), so presets can store them.
    /// </summary>
    private void AddBodyPartClasses()
    {
        var runner = FindAnyObjectByType<PartParsingRunner>(FindObjectsInactive.Include);
        if (runner == null || runner.ModelAsset == null) return;
        var known = new HashSet<string>(ClassSettings.Where(item => item.ClassID != null)
            .Select(item => MiragePresetStore.ClassKey(item.ClassID)), StringComparer.Ordinal);
        foreach (var part in BodyPartClassSettings())
        {
            // Hide parts the assigned model cannot predict (e.g. gloves/socks with the SegFormer ATR model)
            if (!part.ClassID.Any(code => runner.SupportsPart(BodyParts.PartOf(code)))) continue;
            if (known.Add(MiragePresetStore.ClassKey(part.ClassID))) ClassSettings.Add(part);
        }
    }

    /// <summary>
    /// The bone-gradient card is only offered if the pose model is part of the scene and has an ONNX assigned.
    /// It edits DR per bone (<see cref="BoneDrPanel"/>) that is stored in <see cref="MiragePreset.bones"/>, not as object classes.
    /// </summary>
    private void AddBoneCard()
    {
        var runner = FindAnyObjectByType<PoseRunner>(FindObjectsInactive.Include);
        if (runner == null || runner.ModelAsset == null) return;
        if (ClassSettings.Any(item => item.IsBoneCard)) return;
        ClassSettings.Add(new ClassSetting { ClassName = "Bones (gradient)", ClassID = new[] { Skeleton.CardCode } });
    }

    /// <summary>
    /// The face-gradient card is only offered if the pose model and the face landmark model are part of the scene with their ONNX files.
    /// It edits DR per face region (<see cref="FaceDrPanel"/>) that is stored in <see cref="MiragePreset.face"/>, not as object classes.
    /// </summary>
    private void AddFaceCard()
    {
        var pose = FindAnyObjectByType<PoseRunner>(FindObjectsInactive.Include);
        if (pose == null || pose.ModelAsset == null || !FaceRunner.IsAvailable(FindAnyObjectByType<FaceRunner>(FindObjectsInactive.Include))) return;
        if (ClassSettings.Any(item => item.IsFaceCard)) return;
        ClassSettings.Add(new ClassSetting { ClassName = "Face (gradient)", ClassID = new[] { FaceRegions.CardCode } });
    }

    /// <summary>
    /// Selectable body regions (the regions of Rixen et al., see <see cref="BodyParts.Regions"/>). Each region is controlled by one
    /// opacity/blur graph (<see cref="RegionDr"/>) instead of individual effect panels.
    /// </summary>
    private static List<ClassSetting> BodyPartClassSettings()
    {
        ClassSetting Group(string name, params int[] parts) =>
            new ClassSetting { ClassName = name, ClassID = parts.Select(part => BodyParts.Encode(part)).ToArray() };
        // Regions without labels (Neck, Hands, Watch) cannot be predicted and are not offered
        return BodyParts.Regions.Where(region => region.Parts.Length > 0).Select(region => Group(region.Name, region.Parts)).ToList();
    }

    /// <summary>
    /// The class column is narrow, so a switch at its top toggles between the object classes and the body parts of a person.
    /// Selections are kept when switching pages.
    /// </summary>
    private void BuildBodyPartPageSwitch()
    {
        if (bodyPartToggles.Count == 0) return;
        var pageSwitch = Instantiate(CheckBoxPrefab, CheckBoxContainer).GetComponent<ToggleClass>();
        if (pageSwitch == null) return;
        pageSwitch.IsPageSwitch = true;
        string pageName = ClassSettings.Any(setting => setting.IsBodyPart) ? "Body Parts >"
            : ClassSettings.Any(setting => setting.IsFaceCard) ? "Bones, Face >" : "Bones >";
        if (pageSwitch.text != null) pageSwitch.text.text = pageName;
        pageSwitch.OnPageSwitch = showBodyParts =>
        {
            if (pageSwitch.text != null) pageSwitch.text.text = showBodyParts ? "< Objects" : pageName;
            foreach (var toggle in objectToggles) if (toggle != null) toggle.SetActive(!showBodyParts);
            foreach (var toggle in bodyPartToggles) if (toggle != null) toggle.SetActive(showBodyParts);
        };
        pageSwitch.transform.SetSiblingIndex(Mathf.Min(1, CheckBoxContainer.childCount - 1)); // directly below the header
    }

    private IEnumerator Start()
    {
        // A lifecycle barrier, not a timing guess: all scene Start methods run
        // before restoring settings into prepared processors and slider controls.
        yield return null;
        DiscoverControls();
        IsReady = true;
        SeedStarterPresets();
        if (RestoreLastSession && store.HasLastSession)
        {
            if (store.TryLoadLast(out MiragePreset last, out string error))
                TryApplyPreset(last, false);
            else SetError(error);
        }
    }

    private void DiscoverControls()
    {
        effectHandlers = FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include)
            .Where(behaviour => behaviour.gameObject.scene == gameObject.scene && behaviour.gameObject.activeInHierarchy)
            .OfType<IEffectHandler>().ToList();
        segmentationRunner = FindAnyObjectByType<YOLOSegmentationRunner>();
        partParsingRunner = FindAnyObjectByType<PartParsingRunner>();
        poseRunner = FindAnyObjectByType<PoseRunner>();
        faceRunner = FindAnyObjectByType<FaceRunner>();
        depthRunner = FindAnyObjectByType<DepthEstimationRunner>();
        var pipeline = FindAnyObjectByType<Pipeline>();
        inpaintingRunner = pipeline != null ? pipeline.ActiveInpaintingModel :
            FindObjectsByType<InpaintingRunner>().FirstOrDefault(runner => runner.enabled);
        effectSelector = FindObjectsByType<EffectSelectorPanel>(FindObjectsInactive.Include)
            .FirstOrDefault(selector => selector.gameObject.scene == gameObject.scene);
        if (depth == null)
        {
            var toggle = FindObjectsByType<DepthToggle>(FindObjectsInactive.Include).FirstOrDefault();
            if (toggle != null) depth = toggle.GetComponent<Toggle>();
        }
        if (inpainting == null)
        {
            var toggle = FindObjectsByType<InpaintingToggle>(FindObjectsInactive.Include).FirstOrDefault();
            if (toggle != null) inpainting = toggle.GetComponent<Toggle>();
        }
    }

    public void ToggleClass(bool value, ClassSetting setting)
    {
        if (setting.ClassID == null) return;
        string key = MiragePresetStore.ClassKey(setting.ClassID);
        var existing = classPanels.FirstOrDefault(panel => MiragePresetStore.ClassKey(panel.ClassSetting.ClassID) == key);
        if (value)
        {
            if (existing != null || ClassPanelPrefab == null || ClassContainer == null) return;
            var panel = Instantiate(ClassPanelPrefab, ClassContainer).GetComponent<ClassPanel>();
            if (panel == null) return;
            panel.Initialize(setting);
            classPanels.Add(panel);
        }
        else if (existing != null)
        {
            classPanels.Remove(existing);
            existing.gameObject.SetActive(false);
            Destroy(existing.gameObject);
        }
    }

    public void ToggleUI(bool value)
    {
        if (!value) OnSave();
        else gameObject.SetActive(true);
        SyncVisibilityState();
    }

    /// <summary>Legacy scene event: Apply changes, remember them, and close settings.</summary>
    public void OnSave() { ApplyChanges(true); }

    public bool ApplyChanges(bool closeSettings = false)
    {
        if (!Ready()) return false;
        MiragePreset preset = Capture("Last session");
        if (!ValidateForScene(preset, out string error)) return SetError(error);
        if (!ApplyData(preset)) return false;
        if (!store.TrySaveLast(preset, out error))
            return SetError("Changes were applied, but could not be remembered: " + error);
        ActivePresetName = null;
        LastPresetError = null;
        if (closeSettings) gameObject.SetActive(false);
        SyncVisibilityState();
        return true;
    }

    public bool SavePreset(string name)
    {
        if (!Ready()) return false;
        if (!MiragePresetStore.TryNormalizeName(name, out string valid, out string error)) return SetError(error);
        MiragePreset preset = Capture(valid);
        if (!ValidateForScene(preset, out error)) return SetError(error);
        if (!ApplyData(preset)) return false;
        if (!store.TrySave(valid, preset, out error)) return SetError("Changes were applied. " + error);
        ActivePresetName = valid;
        LastPresetError = null;
        if (!store.TrySaveLast(preset, out error))
            Debug.LogWarning("[MIRAGE PRESET_LAST_SESSION] Named preset was saved; the last-session copy could not be updated. " + error, this);
        Debug.Log("[MIRAGE PRESET_SAVED] Preset saved: " + valid, this);
        return true;
    }

    public bool SavePreset(string name, out string error)
    {
        bool result = SavePreset(name);
        error = LastPresetError;
        return result;
    }

    public bool LoadPreset(string name)
    {
        if (!Ready()) return false;
        MiragePreset preset;
        if (!store.Exists(name) && MiragePresetStore.TryNormalizeName(name, out string normalized, out _) && starterPresets.TryGetValue(normalized, out MiragePreset builtIn))
            preset = builtIn;
        else if (!store.TryLoad(name, out preset, out string error)) return SetError(error);
        if (!TryApplyPreset(preset, true)) return false;
        Debug.Log("[MIRAGE PRESET_LOADED] Preset loaded: " + preset.name, this);
        return true;
    }

    public bool LoadPreset(string name, out string error)
    {
        bool result = LoadPreset(name);
        error = LastPresetError;
        return result;
    }

    public string[] GetPresetNames()
    {
        if (store == null) return Array.Empty<string>();
        try { return store.GetNames().Concat(starterPresets.Keys).Distinct(StringComparer.OrdinalIgnoreCase).OrderBy(name => name, StringComparer.OrdinalIgnoreCase).ToArray(); }
        catch (Exception exception) when (exception is IOException || exception is UnauthorizedAccessException || exception is System.Security.SecurityException)
        {
            SetError("The preset folder could not be listed. Check access to your user profile.");
            return starterPresets.Keys.OrderBy(name => name, StringComparer.OrdinalIgnoreCase).ToArray();
        }
    }

    public List<EffectSetting> GetEffectSettings(EffectType effectType)
    {
        return effectSettings.TryGetValue(effectType, out List<EffectSetting> values) ? values : new List<EffectSetting>();
    }

    private bool Ready()
    {
        return IsReady || SetError("Settings are still initializing. Try again when the status panel is ready.");
    }

    private bool SetError(string error)
    {
        bool changed = LastPresetError != error;
        LastPresetError = error;
        if (changed) Debug.LogWarning("[MIRAGE PRESET] " + error, this);
        return false;
    }

    private void SyncVisibilityState()
    {
        foreach (var control in FindObjectsByType<UIToggleHandler>(FindObjectsInactive.Include))
            for (int i = 0; i < control.OnToggle.GetPersistentEventCount(); i++)
                if (control.OnToggle.GetPersistentTarget(i) == this) control.value = gameObject.activeSelf;
    }

    private MiragePreset Capture(string name)
    {
        var preset = EmptyPreset(name);
        foreach (var panel in classPanels.Where(panel => panel != null))
        {
            if (panel.BoneDr != null)
            {
                // Bones are not object classes: stored in their own section
                preset.bones = panel.BoneDr.ToPreset();
                continue;
            }
            if (panel.FaceDr != null)
            {
                // Face regions are not object classes either: stored in their own section
                preset.face = panel.FaceDr.ToPreset();
                continue;
            }
            var category = new MiragePresetClass { classIds = (int[])panel.ClassSetting.ClassID.Clone(), effects = new List<MiragePresetEffect>() };
            if (panel.Dr != null) category.effects.AddRange(panel.Dr.ToEffects());
            foreach (var effect in panel.effectPanels.Where(effect => effect != null))
                category.effects.Add(new MiragePresetEffect
                {
                    effect = effect.effectType.ToString(),
                    minimum = effect.MinValue,
                    maximum = effect.MaxValue,
                    rgba = new[] { effect.color.r, effect.color.g, effect.color.b, effect.color.a }
                });
            preset.classes.Add(category);
        }
        SetModelFlags(preset);
        return preset;
    }

    /// <summary>Inpainting runs for removal and opacity (also on bones and face regions), depth for distance ranges and Info</summary>
    private static void SetModelFlags(MiragePreset preset)
    {
        preset.inpaintingEnabled = (preset.bones?.items != null && preset.bones.items.Any(bone => bone.opacity > 0)) ||
                                   (preset.face?.items != null && preset.face.items.Any(region => region.opacity > 0));
        preset.depthEnabled = false;
        foreach (var effect in preset.classes.SelectMany(category => category.effects))
        {
            if (effect.effect == nameof(EffectType.Inpainting) || effect.effect == nameof(EffectType.Opacity))
                preset.inpaintingEnabled = true;
            if (effect.minimum > 0 || effect.maximum < 100 || effect.effect == nameof(EffectType.Info))
                preset.depthEnabled = true;
        }
    }

    /// <summary>
    /// Replaces the effect setup with a random allocation of the person DR space (<see cref="RandomDr"/>) for the regions, bones and
    /// face regions this scene offers. Other cards are removed; layers and model update rates are kept. Applied and remembered like a
    /// loaded preset, named "Random DR seed", so <see cref="SavePreset(string)"/> can keep it.
    /// </summary>
    public bool ApplyRandomDr(int seed, float probability, out RandomDr.Allocation allocation)
    {
        allocation = null;
        if (!Ready()) return false;
        var offered = new HashSet<string>(ClassSettings.Where(setting => setting.IsBodyPart && setting.ClassID != null)
            .Select(setting => MiragePresetStore.ClassKey(setting.ClassID)), StringComparer.Ordinal);
        var drawn = RandomDr.Draw(seed, probability, ids => offered.Contains(MiragePresetStore.ClassKey(ids)),
            ClassSettings.Any(setting => setting.IsBoneCard), ClassSettings.Any(setting => setting.IsFaceCard));
        var preset = EmptyPreset("Random DR " + seed);
        preset.classes.AddRange(drawn.Regions);
        preset.bones = drawn.Bones;
        preset.face = drawn.Face;
        SetModelFlags(preset);
        if (!TryApplyPreset(preset, true)) return false;
        allocation = drawn;
        Debug.Log($"[MIRAGE RANDOM_DR] Seed {seed}, p {drawn.Probability:0.00}: {drawn.Applied} of {drawn.Parameters} parameters applied " +
                  $"({drawn.Regions.Count} regions, {drawn.Bones?.items.Count ?? 0} bones, {drawn.Face?.items.Count ?? 0} face regions).", this);
        return true;
    }

    /// <summary>
    /// Replaces the effect setup with bone DR only (no class, body part or face DR); layers and model update rates are kept. Applied like a
    /// loaded preset and remembered as the last preset only with <paramref name="remember"/>. Used by the preference study
    /// (<see cref="PreferenceStudy"/>), whose per-person DR replaces these bone values for every person.
    /// </summary>
    public bool ApplyBoneDr(string name, MiragePresetBones bones, bool remember)
    {
        if (!Ready()) return false;
        var preset = EmptyPreset(name);
        preset.bones = bones;
        SetModelFlags(preset);
        return TryApplyPreset(preset, remember);
    }

    /// <summary>Removes every effect card (no DR); layers and model update rates are kept. Applied and remembered like a loaded preset.</summary>
    public bool ResetDr()
    {
        if (!Ready()) return false;
        var preset = EmptyPreset("No DR");
        SetModelFlags(preset);
        if (!TryApplyPreset(preset, true)) return false;
        Debug.Log("[MIRAGE RANDOM_DR] DR reset: all effect cards removed.", this);
        return true;
    }

    private MiragePreset EmptyPreset(string name)
    {
        var preset = new MiragePreset
        {
            schemaVersion = MiragePreset.CurrentVersion, name = name,
            depthUnits = depthRunner != null && depthRunner.UsesMetricDepth ? "metres" : "relative",
            depthModel = CurrentDepthModel(),
            classes = new List<MiragePresetClass>(),
            layers = LayerSettings.Where(layer => layer != null)
                .Select(layer => new MiragePresetLayer { name = layer.gameObject.name, enabled = layer.isOn }).ToList(),
            runners = new List<MiragePresetRunner>()
        };
        AddRunner(preset, "segmentation", segmentationRunner);
        AddRunner(preset, "depth", depthRunner);
        AddRunner(preset, "inpainting", inpaintingRunner);
        return preset;
    }

    private static void AddRunner(MiragePreset preset, string role, ModelRunner runner)
    {
        if (runner != null) preset.runners.Add(new MiragePresetRunner { role = role, updateRate = runner.UpdateRate });
    }

    private bool ValidateForScene(MiragePreset preset, out string error)
    {
        if (!MiragePresetStore.Validate(preset, out error)) return false;
        string units = depthRunner != null && depthRunner.UsesMetricDepth ? "metres" : "relative";
        if (preset.depthEnabled && preset.depthUnits != units)
        {
            error = "This preset's depth ranges use different units from this setup. Ask the maintainer to match the depth model. The current settings were kept.";
            return false;
        }
        if (preset.depthEnabled && units == "relative" && !string.IsNullOrEmpty(preset.depthModel) &&
            !string.IsNullOrEmpty(CurrentDepthModel()) && preset.depthModel != CurrentDepthModel())
        {
            error = "This preset's relative-depth ranges were saved for a different depth model. The current settings were kept.";
            return false;
        }
        var categories = new HashSet<string>(ClassSettings.Where(category => category.ClassID != null)
            .Select(category => MiragePresetStore.ClassKey(category.ClassID)), StringComparer.Ordinal);
        if (preset.classes.Any(category => !categories.Contains(MiragePresetStore.ClassKey(category.classIds))))
        {
            error = "This preset uses an object category that is unavailable in this scene. The current settings were kept.";
            return false;
        }
        if (preset.bones != null && !ClassSettings.Any(category => category.IsBoneCard))
        {
            error = "This preset uses bone gradients, which need the pose model (PoseEstimation prefab with an ONNX). The current settings were kept.";
            return false;
        }
        if (preset.face != null && !ClassSettings.Any(category => category.IsFaceCard))
        {
            error = "This preset uses face gradients, which need the pose model and the face landmark model (see Models/Face/README.md). The current settings were kept.";
            return false;
        }
        var layers = new HashSet<string>(LayerSettings.Where(layer => layer != null).Select(layer => layer.gameObject.name), StringComparer.Ordinal);
        if (preset.layers.Any(layer => !layers.Contains(layer.name)))
        {
            error = "This preset uses display layers that are unavailable in this scene. The current settings were kept.";
            return false;
        }
        foreach (var category in preset.classes)
        {
            // Body regions are restored into the opacity/blur graph, which needs no effect panel prefab
            bool region = category.classIds.Length > 0 && BodyParts.IsPartId(category.classIds[0]);
            if (region && category.effects.Any(effect => effect.effect != nameof(EffectType.Opacity) &&
                effect.effect != nameof(EffectType.GaussianBlur) && effect.effect != nameof(EffectType.Outline)))
            {
                error = "Body regions only support opacity, blur and outline. The current settings were kept.";
                return false;
            }
            foreach (var effect in category.effects)
            {
                if (!Enum.TryParse(effect.effect, out EffectType type) || !Enum.IsDefined(typeof(EffectType), type))
                {
                    error = "This preset uses an unsupported effect. The current settings were kept.";
                    return false;
                }
                if (ClassPanelPrefab == null || ClassContainer == null || (!region && EffectPrefab(type) == null))
                {
                    error = "The scene is missing an effect panel required by this preset. Ask the maintainer to check the UI prefabs.";
                    return false;
                }
            }
        }
        return true;
    }

    private GameObject EffectPrefab(EffectType type)
    {
        if (effectSelector == null) return null;
        switch (type)
        {
            case EffectType.Inpainting: return effectSelector.InpaintingEffectPanelPrefab;
            case EffectType.Opacity: return effectSelector.OpacityEffectPanelPrefab;
            case EffectType.GaussianBlur: return effectSelector.GaussianBlurEffectPanelPrefab;
            case EffectType.Kuwahara: return effectSelector.KuwaharaEffectPanelPrefab;
            default: return effectSelector.EffectPanelPrefab;
        }
    }

    private string CurrentDepthModel()
    {
        if (depthRunner == null) return null;
        string model = depthRunner.ModelAsset != null ? depthRunner.ModelAsset.name : depthRunner.GetType().Name;
        return model != null && model.Length > 128 ? model.Substring(0, 128) : model;
    }

    private bool TryApplyPreset(MiragePreset preset, bool remember)
    {
        if (!ValidateForScene(preset, out string error)) return SetError(error);
        // Construct the complete replacement while the previous cards still exist.
        // This catches missing/malformed prefab components before replacing UI state.
        var replacements = new List<ClassPanel>();
        try
        {
            foreach (var category in preset.classes)
            {
                ClassSetting setting = ClassSettings.First(item => item.ClassID != null &&
                    MiragePresetStore.ClassKey(item.ClassID) == MiragePresetStore.ClassKey(category.classIds));
                var panel = Instantiate(ClassPanelPrefab, ClassContainer).GetComponent<ClassPanel>();
                if (panel == null) throw new InvalidOperationException("Class panel prefab has no ClassPanel component.");
                panel.Initialize(setting);
                replacements.Add(panel);
                if (panel.Dr != null)
                {
                    panel.RestoreDr(category.effects);
                    continue;
                }
                foreach (var saved in category.effects)
                {
                    var type = (EffectType)Enum.Parse(typeof(EffectType), saved.effect);
                    var effect = Instantiate(EffectPrefab(type), panel.container).GetComponent<EffectPanel>();
                    if (effect == null) throw new InvalidOperationException("Effect panel prefab has no EffectPanel component.");
                    effect.effectType = type;
                    var button = FindObjectsByType<EffectButton>(FindObjectsInactive.Include)
                        .FirstOrDefault(candidate => candidate.effectType == type);
                    if (effect.effectName != null) effect.effectName.text = button != null ? button.gameObject.name : type.ToString();
                    if (effect.effectIcon != null && button != null && button.effectIcon != null) effect.effectIcon.sprite = button.effectIcon.sprite;
                    panel.AddEffectPanel(effect);
                    effect.RestorePreset(saved);
                }
            }
            if (preset.bones != null)
            {
                ClassSetting bonesSetting = ClassSettings.First(item => item.IsBoneCard);
                var panel = Instantiate(ClassPanelPrefab, ClassContainer).GetComponent<ClassPanel>();
                if (panel == null) throw new InvalidOperationException("Class panel prefab has no ClassPanel component.");
                panel.Initialize(bonesSetting);
                replacements.Add(panel);
                panel.RestoreBoneDr(preset.bones);
            }
            if (preset.face != null)
            {
                ClassSetting faceSetting = ClassSettings.First(item => item.IsFaceCard);
                var panel = Instantiate(ClassPanelPrefab, ClassContainer).GetComponent<ClassPanel>();
                if (panel == null) throw new InvalidOperationException("Class panel prefab has no ClassPanel component.");
                panel.Initialize(faceSetting);
                replacements.Add(panel);
                panel.RestoreFaceDr(preset.face);
            }
        }
        catch (Exception exception)
        {
            foreach (var panel in replacements) { panel.gameObject.SetActive(false); Destroy(panel.gameObject); }
            return SetError("The preset UI could not be restored. The previous settings were kept. " + exception.Message);
        }
        foreach (var panel in classPanels) { panel.gameObject.SetActive(false); Destroy(panel.gameObject); }
        classPanels.Clear();
        classPanels.AddRange(replacements);
        var selected = new HashSet<string>(preset.classes.Select(category => MiragePresetStore.ClassKey(category.classIds)), StringComparer.Ordinal);
        if (preset.bones != null) selected.Add(MiragePresetStore.ClassKey(new[] { Skeleton.CardCode }));
        if (preset.face != null) selected.Add(MiragePresetStore.ClassKey(new[] { FaceRegions.CardCode }));
        foreach (var checkbox in classToggles)
            checkbox.SetSelectedWithoutNotify(selected.Contains(MiragePresetStore.ClassKey(checkbox.ClassSetting.ClassID)));
        if (!ApplyData(preset)) return false;
        ActivePresetName = preset.name;
        LastPresetError = null;
        if (remember && !store.TrySaveLast(preset, out error))
            Debug.LogWarning("[MIRAGE PRESET_LAST_SESSION] Preset loaded; the last-session copy could not be updated. " + error, this);
        return true;
    }

    private bool ApplyData(MiragePreset preset)
    {
        try
        {
            foreach (var list in effectSettings.Values) list.Clear();
            foreach (var category in preset.classes)
            foreach (var effect in category.effects)
            foreach (int classId in category.classIds)
            {
                var type = (EffectType)Enum.Parse(typeof(EffectType), effect.effect);
                if (type == EffectType.Inpainting)
                    AddInpainting(classId, effect.minimum, effect.maximum);
                else
                {
                    effectSettings[type].Add(new PostProcessorSetting(classId,
                        new Color(effect.rgba[0], effect.rgba[1], effect.rgba[2], effect.rgba[3]), effect.minimum, effect.maximum)
                        { Width = effect.width });
                    if (type == EffectType.Opacity) AddInpainting(classId, effect.minimum, effect.maximum);
                }
            }
            // Bone- and face-gradient DR (pose and face landmark models) share one field. Opacity on bones or face regions inpaints
            // whole persons; the Opacity effect redraws every person pixel with the opacity of the field (1 where nothing has DR).
            // Unless the person class itself is inpainted, the fill is shown only where the field changes the person
            // (InpaintingRunner.PersonOnlyForFieldOpacity), so unchanged regions stay the camera image and outside DR patches.
            bool poseReady = poseRunner != null && poseRunner.enabled && poseRunner.IsPrepared;
            bool bonesActive = BoneDrSet.HasDr(preset.bones) && poseReady;
            bool facesActive = FaceDrSet.HasDr(preset.face) && poseReady && faceRunner != null && faceRunner.enabled && faceRunner.IsPrepared;
            if (BoneDrSet.HasDr(preset.bones) && !bonesActive)
                Debug.LogWarning("[MIRAGE PRESET] Bone gradients were not applied: the pose model is not running. Check the PoseEstimation object.", this);
            if (FaceDrSet.HasDr(preset.face) && !facesActive)
                Debug.LogWarning("[MIRAGE PRESET] Face gradients were not applied: the pose or face landmark model is not running. See Models/Face/README.md.", this);
            if (poseRunner != null)
            {
                poseRunner.SetBoneDr(BoneDrSet.ToValues(preset.bones), preset.bones != null ? preset.bones.fade : Skeleton.DefaultFade);
                poseRunner.IsEnabled = bonesActive || facesActive;
            }
            if (faceRunner != null)
            {
                faceRunner.SetFaceDr(FaceDrSet.ToValues(preset.face), preset.face != null ? preset.face.fade : FaceRegions.DefaultFade);
                faceRunner.IsEnabled = facesActive;
            }
            bool fieldOpacity = (bonesActive && poseRunner.UsesOpacity) || (facesActive && faceRunner.UsesOpacity);
            bool personInpainted = effectSettings[EffectType.Inpainting].Any(setting => setting.ClassID == BodyParts.PersonClassId);
            if (fieldOpacity) AddInpainting(BodyParts.PersonClassId, 0, 100);
            if (inpaintingRunner != null) inpaintingRunner.PersonOnlyForFieldOpacity = fieldOpacity && !personInpainted;
            foreach (var handler in effectHandlers)
                if (handler != null && effectSettings.TryGetValue(handler.EffectType, out List<EffectSetting> settings))
                    handler.UpdateClasses(settings);
            float maxOutlinePx = Mathf.Max(bonesActive ? poseRunner.MaxOutlinePx : 0f, facesActive ? faceRunner.MaxOutlinePx : 0f);
            foreach (var handler in effectHandlers)
                if (handler is PostProcessor processor)
                    processor.SetBoneDr((bonesActive && poseRunner.UsesEffect(processor.EffectType)) ||
                                        (facesActive && faceRunner.UsesEffect(processor.EffectType)), maxOutlinePx);
            foreach (var layer in preset.layers)
            {
                var toggle = LayerSettings.FirstOrDefault(item => item != null && item.gameObject.name == layer.name);
                if (toggle != null) toggle.isOn = layer.enabled;
            }
            foreach (var setting in preset.runners)
            {
                ModelRunner runner = setting.role == "segmentation" ? segmentationRunner :
                    setting.role == "depth" ? depthRunner : inpaintingRunner;
                if (runner == null) continue;
                runner.SetUpdateRate(setting.updateRate);
                foreach (var control in FindObjectsByType<ModelInferenceSpeedSlider>(FindObjectsInactive.Include)
                    .Where(control => control.ModelRunner == runner))
                {
                    var slider = control.GetComponent<Slider>();
                    if (slider != null) slider.SetValueWithoutNotify(setting.updateRate);
                    if (control.SliderText != null) control.SliderText.text = setting.updateRate.ToString("0.00");
                }
            }
            // The (expensive) body part model only runs while a body part is selected
            if (partParsingRunner != null)
                partParsingRunner.IsEnabled = preset.classes.Any(category => category.classIds.Any(BodyParts.IsPartId));
            if (depthRunner != null) depthRunner.IsEnabled = preset.depthEnabled;
            if (inpaintingRunner != null) inpaintingRunner.IsEnabled = preset.inpaintingEnabled;
            // Model state is set directly; Start-order-dependent toggle callbacks are not needed.
            if (depth != null) depth.SetIsOnWithoutNotify(preset.depthEnabled);
            if (inpainting != null) inpainting.SetIsOnWithoutNotify(preset.inpaintingEnabled);
            var pipeline = FindAnyObjectByType<Pipeline>();
            if (pipeline != null) pipeline.NotifySettingsChanged();
            try
            {
                if (StudyManager.Instance != null)
                    StudyManager.Instance.LogSettings(effectSettings, LayerSettings, bonesActive ? preset.bones : null, facesActive ? preset.face : null);
            }
            catch (Exception)
            {
                // Study logging is independent from applying/saving a preset.
                Debug.LogWarning("[MIRAGE STUDY_LOG_WRITE] Effects were applied, but the study settings log could not be written.", this);
            }
            return true;
        }
        catch (Exception exception)
        {
            return SetError("Settings could not be applied. Check the startup report and model setup. " + exception.Message);
        }
    }

    private void AddInpainting(int classId, float minimum, float maximum)
    {
        if (!effectSettings[EffectType.Inpainting].Any(setting => setting.ClassID == classId &&
            setting.MinRange == minimum && setting.MaxRange == maximum))
            effectSettings[EffectType.Inpainting].Add(new InpaintingSetting(classId, minimum, maximum));
    }

    private void SeedStarterPresets()
    {
        ClassSetting person = ClassSettings.FirstOrDefault(category => category.ClassID != null && category.ClassID.Contains(0));
        if (person.ClassID == null) return;
        foreach (var example in new[] {
            new { Name = "Outline people", Type = EffectType.Outline, Color = new[] { 1f, 0.85f, 0f, 1f } },
            new { Name = "Blur people", Type = EffectType.GaussianBlur, Color = new[] { 12f / 255f, 4f / 255f, 1f, 1f } },
            new { Name = "Remove people", Type = EffectType.Inpainting, Color = new[] { 1f, 1f, 1f, 1f } }
        })
        {
            var preset = EmptyPreset(example.Name);
            foreach (var layer in preset.layers) layer.enabled = true;
            foreach (var runner in preset.runners) runner.updateRate = 1f;
            preset.inpaintingEnabled = example.Type == EffectType.Inpainting;
            preset.classes.Add(new MiragePresetClass
            {
                classIds = (int[])person.ClassID.Clone(),
                effects = new List<MiragePresetEffect> { new MiragePresetEffect
                { effect = example.Type.ToString(), minimum = 0, maximum = 100, rgba = example.Color } }
            });
            starterPresets[example.Name] = preset;
            if (store.Exists(example.Name)) continue;
            if (!store.TrySave(example.Name, preset, out string error))
            {
                SetError("Starter presets could not be saved. " + error);
            }
        }
    }

    private void OnDestroy() { if (Instance == this) Instance = null; }
}

[Serializable]
public struct ClassSetting
{
    public string ClassName;
    public int[] ClassID;

    /// <summary>True if this setting selects body parts of a person instead of an object class</summary>
    public bool IsBodyPart => ClassID != null && ClassID.Length > 0 && BodyParts.IsPartId(ClassID[0]) && !IsBoneCard && !IsFaceCard;

    /// <summary>True if this setting is the bone-gradient card (pose model), which is not an object class</summary>
    public bool IsBoneCard => ClassID != null && ClassID.Length == 1 && ClassID[0] == Skeleton.CardCode;

    /// <summary>True if this setting is the face-gradient card (face landmark model), which is not an object class</summary>
    public bool IsFaceCard => ClassID != null && ClassID.Length == 1 && ClassID[0] == FaceRegions.CardCode;
}
