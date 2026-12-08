#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.XR.OpenXR;
using UnityEngine.XR.OpenXR.Features;
using UnityEngine.XR.OpenXR.Features.Interactions;

/// <summary>
/// Repeatable preparation of the VR scene for a Meta Quest 3 / 3S over Meta Horizon Link (README, "Meta Quest 3 / 3S passthrough camera").
/// Headset mode: live passthrough camera as the only input, the DR video visible everywhere in the headset (not only through the
/// windshield placeholder), the same DR UI as the Desktop UI scene incl. body regions and bone gradients, operated with a controller ray.
/// Windshield mode: as before, the DR video is only visible through the "Front Glass Placeholder" (in-vehicle use).
/// Run from the menu, or in batch mode: -executeMethod MirageVrPreparation.PrepareHeadsetBatch
/// </summary>
public static class MirageVrPreparation
{
    private const string VrScene = "Assets/Resources/Scenes/Pipeline/VR.unity";
    private const string PosePrefab = "Assets/Resources/Models/Pose/PoseEstimation.prefab";
    private const string PoseModel = "Assets/Resources/Models/Pose/yolo26n-pose.onnx";
    private const string GlassName = "Front Glass Placeholder";

    private const string FeatheredMaterial = "Assets/Resources/Projection/FeatheredProjection.mat";
    private const string FeatheredShader = "MIRAGE/FeatheredProjection";
    private const string WindshieldMaterial = "Assets/Resources/Projection/CurvedPlane.mat";
    private const float Feather = 0.04f;

    private enum Mode { Headset, Windshield }

    // Black, passthrough around the DR video or DR patches over passthrough are switched at runtime in the headset (HeadsetView, settings panel)
    [MenuItem("MIRAGE/Prepare VR/Quest headset")]
    private static void Headset() => Run(Mode.Headset, true);

    [MenuItem("MIRAGE/Prepare VR/In-vehicle windshield (DR through the glass only)")]
    private static void Windshield() => Run(Mode.Windshield, true);

    public static void PrepareHeadsetBatch()
    {
        int code = 0;
        try { Run(Mode.Headset, false); }
        catch (Exception exception) { Debug.LogError("[MIRAGE VR_SETUP] Failed: " + exception); code = 1; }
        EditorApplication.Exit(code);
    }

    private static void Run(Mode mode, bool interactive)
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) return;
        if (interactive && !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        var scene = EditorSceneManager.OpenScene(VrScene);
        var log = Prepare(mode);
        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new InvalidOperationException("The VR scene could not be saved.");
        AssetDatabase.SaveAssets();
        string summary = "[MIRAGE VR_SETUP] VR scene prepared (" + mode + "):\n- " + string.Join("\n- ", log);
        Debug.Log(summary);
        if (interactive) EditorUtility.DisplayDialog("MIRAGE VR", summary.Replace("[MIRAGE VR_SETUP] ", ""), "OK");
    }

    private static List<string> Prepare(Mode mode)
    {
        bool headset = mode != Mode.Windshield;
        var log = new List<string>();
        var pipeline = One<Pipeline>() ?? throw new InvalidOperationException("No Pipeline in the VR scene.");
        var yolo = One<YOLOSegmentationRunner>() ?? throw new InvalidOperationException("No YOLO segmentation runner in the VR scene.");

        // 1. Pose model (bone-gradient DR), next to the other models
        var pose = One<PoseRunner>();
        if (pose == null)
        {
            var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(PosePrefab) ?? throw new InvalidOperationException("Missing " + PosePrefab);
            var instance = (GameObject)PrefabUtility.InstantiatePrefab(prefab, pipeline.gameObject.scene);
            instance.transform.SetParent(yolo.transform.parent, false);
            pose = instance.GetComponent<PoseRunner>();
            log.Add("Added the PoseEstimation model below " + (yolo.transform.parent != null ? yolo.transform.parent.name : "the scene root"));
        }
        if (pose.ModelAsset == null)
        {
            pose.ModelAsset = AssetDatabase.LoadAssetAtPath<Unity.InferenceEngine.ModelAsset>(PoseModel);
            Changed(pose);
            log.Add(pose.ModelAsset != null ? "Assigned " + PoseModel : "WARNING: " + PoseModel + " missing, assign a pose ONNX to PoseEstimation");
        }
        var parts = One<PartParsingRunner>();
        if (parts == null || parts.ModelAsset == null) log.Add("NOTE: no body part model (PartParsing + ONNX); the body region page is hidden");

        // 2. Live headset camera only: no test video, no webcam
        var input = One<CameraInput>() ?? throw new InvalidOperationException("No CameraInput in the VR scene.");
        if (headset)
        {
            input.UseDebugVideoInput = false;
            input.startOnAwake = false;
            input.UseExternalTextureInput = true;
            log.Add("CameraInput waits for the headset camera (test video and webcam off)");
        }
        Changed(input);

        var quest = One<QuestPassthroughCameraInput>();
        if (quest == null)
        {
            quest = input.gameObject.AddComponent<QuestPassthroughCameraInput>();
            log.Add("Added QuestPassthroughCameraInput");
        }
        var surface = One<VideoProjectionSurface>();
        quest.Target = input;
        quest.CropToPipelineAspect = true;
        if (quest.ProjectionSurface == null) quest.ProjectionSurface = surface;
        if (quest.ProjectionAnchor == null && surface != null)
            quest.ProjectionAnchor = new SerializedObject(surface).FindProperty("viewerTransform").objectReferenceValue as Transform;
        Changed(quest);
        log.Add("Quest camera: " + quest.Camera + " eye, projection anchored to the camera pose of each displayed frame" +
                (headset ? "; size from the resolution profile" : ", " + quest.RequestedResolution.x + "x" + quest.RequestedResolution.y));

        // 3. Where the DR video is visible
        if (surface != null)
        {
            int layer = headset ? 0 : LayerMask.NameToLayer("Portal");
            Undo.RecordObject(surface.gameObject, "MIRAGE VR projection layer");
            surface.gameObject.layer = layer;
            EditorUtility.SetDirty(surface.gameObject);
            log.Add("Projection on layer '" + LayerMask.LayerToName(layer) + "'" + (headset ? " (visible everywhere)" : " (only through the windshield stencil)"));
        }
        var glass = All<Transform>().Select(t => t.gameObject).FirstOrDefault(go => go.name == GlassName);
        if (glass != null)
        {
            Undo.RecordObject(glass, "MIRAGE VR glass");
            glass.SetActive(!headset);
            EditorUtility.SetDirty(glass);
            log.Add(GlassName + (headset ? " disabled" : " enabled"));
        }
        if (surface != null)
        {
            // Headset: edges of the DR video fade into the surroundings. Windshield: the original material.
            var material = headset ? FeatheredProjectionMaterial() : AssetDatabase.LoadAssetAtPath<Material>(WindshieldMaterial);
            var serialized = new SerializedObject(surface);
            serialized.FindProperty("projectionMaterial").objectReferenceValue = material;
            serialized.ApplyModifiedPropertiesWithoutUndo();
            var meshRenderer = surface.GetComponent<MeshRenderer>();
            if (meshRenderer != null) { meshRenderer.sharedMaterial = material; Changed(meshRenderer); }
            log.Add("Projection material: " + (material != null ? material.name : "missing") + (headset ? " (edges fade over " + Feather * 100 + "% of the image)" : ""));
        }
        var xrCamera = All<Camera>().FirstOrDefault(c => c.targetTexture == null && c.stereoTargetEye != StereoTargetEyeMask.None);
        if (headset && xrCamera != null)
        {
            // Black around the DR video by default; HeadsetView makes the background transparent when passthrough is chosen
            xrCamera.clearFlags = CameraClearFlags.SolidColor;
            xrCamera.backgroundColor = Color.black;
            Changed(xrCamera);
            log.Add("Headset camera '" + xrCamera.name + "' clears to black");
        }
        log.Add(SetPassthroughUnderlay(headset));
        var view = One<HeadsetView>();
        if (view == null && headset) view = Undo.AddComponent<HeadsetView>(pipeline.gameObject);
        if (view != null)
        {
            view.enabled = headset;
            view.Mode = HeadsetViewMode.Black;
            Changed(view);
            log.Add(headset ? "Headset view: DR video on black by default; passthrough around it or DR patches over passthrough are chosen in the settings panel" : "HeadsetView off");
        }

        // Resolution profiles (Low/Medium/High/Ultra) for the headset camera chain, switchable in the settings panel
        var resolution = One<MirageResolution>();
        if (resolution == null && headset) resolution = Undo.AddComponent<MirageResolution>(pipeline.gameObject);
        if (resolution != null)
        {
            resolution.enabled = headset; // the 4:3 / 1:1 profiles are for the headset camera, not a 16:9 car camera
            Changed(resolution);
            log.Add(headset ? "Resolution profiles on (default " + resolution.Profile + "); the camera view is used without cropping"
                            : "Resolution profiles off (sizes as set in the scene)");
        }

        // 4. The DR UI in the headset: placed in front of the head, operated with a controller ray
        var settings = All<PipelineUIHandler>().FirstOrDefault() ?? throw new InvalidOperationException("No settings UI (PipelineUIHandler) in the VR scene.");
        var canvas = settings.GetComponentInParent<Canvas>(true)?.rootCanvas ?? throw new InvalidOperationException("The settings UI has no canvas.");
        if (canvas.renderMode != RenderMode.WorldSpace) log.Add("WARNING: the UI canvas is not world space; it cannot be seen in the headset");
        foreach (var cursor in canvas.GetComponentsInChildren<VirtualCursor>(true))
        {
            cursor.UseXRController = true;
            Changed(cursor);
        }
        var placement = canvas.GetComponent<HeadsetUiPlacement>() ?? Undo.AddComponent<HeadsetUiPlacement>(canvas.gameObject);
        placement.Toggle = canvas.GetComponentInChildren<UIToggleHandler>(true);
        placement.Panel = settings.gameObject;
        placement.SettingsOnPcScreen = true; // operator at the computer, only the DR video in the headset; F2 switches
        Changed(placement);
        var resolutionPanel = settings.GetComponent<ResolutionPanel>();
        if (headset && resolutionPanel == null) { Undo.AddComponent<ResolutionPanel>(settings.gameObject); log.Add("Resolution choice + fps below the settings panel"); }
        if (!headset && resolutionPanel != null) { Undo.DestroyObjectImmediate(resolutionPanel); log.Add("Resolution choice removed"); }
        log.Add("UI: on the PC screen (mouse) by default; F2 or the buttons below the settings move it into the headset " +
                "(in front of the head, controller ray + trigger); B (right) or ☰ (left) opens/closes" +
                (placement.Toggle == null ? " - WARNING: no UIToggleHandler found, the buttons cannot open the panel" : ""));

        // 5. Headset runtime settings
        foreach (var type in AppDomain.CurrentDomain.GetAssemblies().Select(a => a.GetType("OVRManager", false)).Where(t => t != null).Take(1))
        {
            var manager = UnityEngine.Object.FindObjectsByType(type, FindObjectsInactive.Include, FindObjectsSortMode.None).FirstOrDefault();
            if (manager == null) { log.Add("WARNING: no OVRManager in the scene (needed for passthrough camera access)"); continue; }
            var serialized = new SerializedObject(manager);
            var passthrough = serialized.FindProperty("isInsightPassthroughEnabled");
            if (passthrough != null && !passthrough.boolValue)
            {
                passthrough.boolValue = true;
                serialized.ApplyModifiedPropertiesWithoutUndo();
                log.Add("OVRManager: Insight passthrough enabled");
            }
        }
        var openXr = OpenXRSettings.GetSettingsForBuildTargetGroup(BuildTargetGroup.Standalone);
        if (openXr == null) log.Add("WARNING: no OpenXR settings for Windows; enable OpenXR in Project Settings > XR Plug-in Management");
        else
        {
            foreach (var feature in new OpenXRFeature[] { openXr.GetFeature<OculusTouchControllerProfile>(), openXr.GetFeature<MetaQuestTouchPlusControllerProfile>() })
            {
                if (feature == null || feature.enabled) continue;
                feature.enabled = true;
                EditorUtility.SetDirty(feature);
                log.Add("OpenXR (Windows): enabled " + feature.GetType().Name);
            }
            var meta = openXr.GetFeatures().FirstOrDefault(f => f.GetType().Name == "MetaXRFeature");
            if (meta == null || !meta.enabled) log.Add("WARNING: OpenXR 'Meta XR' feature is off; run Meta > Tools > Project Setup Tool for Windows");
        }
        return log;
    }

    private static Material FeatheredProjectionMaterial()
    {
        var material = AssetDatabase.LoadAssetAtPath<Material>(FeatheredMaterial);
        if (material == null)
        {
            var shader = Shader.Find(FeatheredShader) ?? throw new InvalidOperationException("Shader " + FeatheredShader + " not found.");
            material = new Material(shader) { name = "FeatheredProjection" };
            AssetDatabase.CreateAsset(material, FeatheredMaterial);
        }
        material.SetFloat("_Feather", Feather);
        EditorUtility.SetDirty(material);
        return material;
    }

    /// <summary>Meta passthrough behind the scene (OVRPassthroughLayer underlay on the OVRManager), resolved by name like the camera input</summary>
    private static string SetPassthroughUnderlay(bool add)
    {
        Type managerType = FindType("OVRManager"), layerType = FindType("OVRPassthroughLayer");
        if (managerType == null || layerType == null) return "WARNING: Meta XR SDK (OVRManager / OVRPassthroughLayer) not found, no passthrough around the DR video";
        var manager = UnityEngine.Object.FindObjectsByType(managerType, FindObjectsInactive.Include, FindObjectsSortMode.None).FirstOrDefault() as Component;
        if (manager == null) return "WARNING: no OVRManager in the scene, no passthrough around the DR video";
        var layer = manager.GetComponent(layerType) as Behaviour;
        if (layer == null)
        {
            if (!add) return "No passthrough layer";
            layer = (Behaviour)Undo.AddComponent(manager.gameObject, layerType);
        }
        // Meta SDK v207 always composites the passthrough layer as an underlay; older SDKs expose the choice as a field
        var field = layerType.GetField("overlayType");
        if (field != null && field.FieldType.IsEnum) field.SetValue(layer, Enum.Parse(field.FieldType, "Underlay"));
        // Off until chosen in the headset: over Link the camera may stop delivering images while passthrough is shown
        layer.enabled = false;
        Changed(layer);
        return "OVRPassthroughLayer (underlay) present, off until 'Around: Passthrough' is chosen";
    }

    private static Type FindType(string name) => AppDomain.CurrentDomain.GetAssemblies().Select(a => a.GetType(name, false)).FirstOrDefault(t => t != null);

    private static T One<T>() where T : UnityEngine.Object => All<T>().FirstOrDefault();

    private static T[] All<T>() where T : UnityEngine.Object =>
        UnityEngine.Object.FindObjectsByType<T>(FindObjectsInactive.Include, FindObjectsSortMode.None);

    private static void Changed(UnityEngine.Object target)
    {
        EditorUtility.SetDirty(target);
        if (PrefabUtility.IsPartOfPrefabInstance(target)) PrefabUtility.RecordPrefabInstancePropertyModifications(target);
    }
}
#endif
