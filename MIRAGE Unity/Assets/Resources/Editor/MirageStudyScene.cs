#if UNITY_EDITOR
using System;
using System.Collections.Generic;
using System.Linq;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>
/// Builds the "VR Study" scene from the VR scene (README, Preference BO): the same headset setup (Quest passthrough camera, XR rig,
/// YOLO segmentation, depth, pose with RTMW whole-body hands and feet, MI-GAN inpainting, output, headset options with resolution, splat
/// placement and Preference BO Start/Stop) without the stages and panels the preference study does not use (body part parsing, face
/// DR, FPS and debug overlays). Rerun after the VR scene changes; the study scene is overwritten.
/// Menu MIRAGE/Prepare VR/VR Study scene, or batch: -executeMethod MirageStudyScene.BuildBatch
/// </summary>
public static class MirageStudyScene
{
    public const string SourceScene = "Assets/Resources/Scenes/Pipeline/VR.unity";
    public const string StudyScene = "Assets/Resources/Scenes/Pipeline/VR Study.unity";
    private const string WholeBodyModel = "Assets/Resources/Models/Pose/rtmw-m_wholebody_256x192.onnx";
    /// <summary>Root objects of the VR scene that the study does not use</summary>
    private static readonly string[] Removed = { "PartParsing", "FPS Container", "DebugCanvas" };

    [MenuItem("MIRAGE/Prepare VR/VR Study scene (preference BO only)")]
    private static void Build()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode || !EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
        string summary = Run();
        Debug.Log(summary);
        EditorUtility.DisplayDialog("MIRAGE VR Study", summary.Replace("[MIRAGE STUDY_SCENE] ", ""), "OK");
    }

    public static void BuildBatch()
    {
        int code = 0;
        try { Debug.Log(Run()); }
        catch (Exception exception) { Debug.LogError("[MIRAGE STUDY_SCENE] Failed: " + exception); code = 1; }
        EditorApplication.Exit(code);
    }

    public static string Run()
    {
        if (!AssetDatabase.CopyAsset(SourceScene, StudyScene)) throw new InvalidOperationException("Could not copy " + SourceScene);
        var scene = EditorSceneManager.OpenScene(StudyScene);
        var log = new List<string>();
        var objects = scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<Transform>(true)).Select(t => t.gameObject).ToList();
        foreach (string name in Removed)
            foreach (var go in objects.Where(o => o != null && o.name == name).ToList())
            {
                UnityEngine.Object.DestroyImmediate(go);
                log.Add("Removed " + name);
            }
        foreach (var face in UnityEngine.Object.FindObjectsByType<FaceRunner>(FindObjectsInactive.Include))
        {
            log.Add("Removed the face DR stage on " + face.gameObject.name);
            UnityEngine.Object.DestroyImmediate(face);
        }

        var pose = UnityEngine.Object.FindAnyObjectByType<PoseRunner>(FindObjectsInactive.Include)
                   ?? throw new InvalidOperationException("No PoseRunner in the VR scene (MIRAGE/Prepare VR/Quest headset first).");
        var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(WholeBodyModel)
                    ?? throw new InvalidOperationException("Missing " + WholeBodyModel + " (uv run Models/Pose/fetch_rtmw_onnx.py)");
        var wholeBody = pose.GetComponent<WholeBodyRunner>() ?? pose.gameObject.AddComponent<WholeBodyRunner>();
        wholeBody.ModelAsset = model;
        log.Add($"RTMW whole-body runner on {pose.gameObject.name} (YOLO pose tracks the persons, RTMW measures hands and feet)");

        var study = UnityEngine.Object.FindAnyObjectByType<PreferenceStudy>(FindObjectsInactive.Include);
        if (study == null)
        {
            study = new GameObject("Preference Study").AddComponent<PreferenceStudy>();
            log.Add("Added the Preference Study object (service " + study.ServiceUrl + ", " + study.Trials + " trials)");
        }

        EditorSceneManager.MarkSceneDirty(scene);
        if (!EditorSceneManager.SaveScene(scene)) throw new InvalidOperationException("Could not save " + StudyScene);
        var scenes = EditorBuildSettings.scenes.ToList();
        if (scenes.All(s => s.path != StudyScene))
        {
            scenes.Add(new EditorBuildSettingsScene(StudyScene, true));
            EditorBuildSettings.scenes = scenes.ToArray();
            log.Add("Added to the build scenes");
        }
        AssetDatabase.SaveAssets();
        return "[MIRAGE STUDY_SCENE] " + StudyScene + " built from the VR scene:\n- " + string.Join("\n- ", log);
    }
}
#endif
