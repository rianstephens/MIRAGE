#if UNITY_EDITOR
using System;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

namespace Mirage.Setup
{
    /// <summary>
    /// Adds the face landmark stage (<see cref="FaceRunner"/>) as a child of the PoseEstimation prefab, so every scene with the pose model
    /// also offers the face-gradient card. Safe to run again: an existing runner is kept and only gets the model assigned.
    /// Batch mode: Unity -batchmode -projectPath ... -executeMethod Mirage.Setup.FaceSetupMenu.AddFaceStageBatch -logFile ...
    /// </summary>
    public static class FaceSetupMenu
    {
        private const string PrefabPath = "Assets/Resources/Models/Pose/PoseEstimation.prefab";
        private const string ModelPath = "Assets/Resources/Models/Face/face_landmarker_Nx3x256x256.onnx";
        private const string ChildName = "FaceLandmarks";

        [MenuItem("MIRAGE/Setup/Add face landmarks to the pose prefab")]
        public static void AddFaceStage()
        {
            var root = PrefabUtility.LoadPrefabContents(PrefabPath);
            try
            {
                var runner = root.GetComponentInChildren<FaceRunner>(true);
                bool added = runner == null;
                if (added)
                {
                    var child = new GameObject(ChildName);
                    child.transform.SetParent(root.transform, false);
                    runner = child.AddComponent<FaceRunner>();
                }
                var model = AssetDatabase.LoadAssetAtPath<ModelAsset>(ModelPath);
                if (model != null) runner.ModelAsset = model;
                PrefabUtility.SaveAsPrefabAsset(root, PrefabPath);
                Debug.Log((added ? "Added " : "Updated ") + ChildName + " (FaceRunner) in " + PrefabPath +
                          (model != null ? "" : ". The ONNX is missing; run Models/Face/fetch_face_onnx.py."));
            }
            finally
            {
                PrefabUtility.UnloadPrefabContents(root);
            }
        }

        public static void AddFaceStageBatch()
        {
            int code = 0;
            try { AddFaceStage(); }
            catch (Exception exception) { Debug.LogError("Face setup failed: " + exception); code = 1; }
            EditorApplication.Exit(code);
        }
    }
}
#endif
