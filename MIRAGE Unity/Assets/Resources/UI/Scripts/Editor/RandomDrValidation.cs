using System;
using UnityEditor;
using UnityEngine;

namespace Mirage.Validation
{
    /// <summary>
    /// Runs <see cref="RandomDrChecks"/> in the Editor.
    /// Batch mode: Unity -batchmode -nographics -projectPath ... -executeMethod Mirage.Validation.RandomDrValidation.RunBatch -logFile ...
    /// </summary>
    public static class RandomDrValidation
    {
        [MenuItem("MIRAGE/Validate/Random DR checks")]
        public static void Run() => Debug.Log(RandomDrChecks.Run());

        public static void RunBatch()
        {
            int code = 0;
            try { Run(); }
            catch (Exception exception)
            {
                Debug.LogError(exception.Message.StartsWith("FAIL") ? exception.Message : "FAIL random DR: " + exception);
                code = 1;
            }
            EditorApplication.Exit(code);
        }
    }
}
