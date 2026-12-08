using System;
using Unity.InferenceEngine;
using UnityEditor;
using UnityEngine;

/// <summary>
/// Inference Engine 2.6.1: FunctionalGraph.Compile throws a NullReferenceException in EinsumToMatMulPass for a two-operand Einsum.
/// Menu: Repro > Compile Einsum graph. Batch: Unity -batchmode -nographics -projectPath . -executeMethod EinsumCompileRepro.RunBatch -logFile -
/// Exit code 1 means the bug reproduced, 0 means it did not.
/// </summary>
public static class EinsumCompileRepro
{
    [MenuItem("Repro/Compile Einsum graph")]
    public static void CompileEinsumGraph() => Run();

    public static void RunBatch() => EditorApplication.Exit(Run() ? 1 : 0);

    /// <summary>Returns true when the bug reproduces</summary>
    private static bool Run()
    {
        Debug.Log($"[EINSUM-REPRO] Unity {Application.unityVersion}");

        // Control: the same product with MatMul compiles and runs.
        Compile("MatMul control", (a, b) => Functional.MatMul(a, b));

        // The example from the Functional.Einsum documentation.
        return !Compile("Einsum ij,jk->ik", (a, b) => Functional.Einsum("ij,jk->ik", a, b));
    }

    /// <summary>Compiles out = f(a, b) for a (2x3) and b (3x4), runs it on the CPU and checks the result; returns false on an exception</summary>
    private static bool Compile(string name, Func<FunctionalTensor, FunctionalTensor, FunctionalTensor> f)
    {
        var graph = new FunctionalGraph();
        var a = graph.AddInput<float>(new TensorShape(2, 3));
        var b = graph.AddInput<float>(new TensorShape(3, 4));
        Model model;
        try { model = graph.Compile(f(a, b)); }
        catch (Exception e)
        {
            Debug.LogError($"[EINSUM-REPRO] {name}: FunctionalGraph.Compile threw {e.GetType().FullName}: {e.Message}\n{e.StackTrace}");
            return false;
        }

        using var worker = new Worker(model, BackendType.CPU);
        using var inputA = new Tensor<float>(new TensorShape(2, 3), new float[] { 1, 2, 3, 4, 5, 6 });
        using var inputB = new Tensor<float>(new TensorShape(3, 4), new float[] { 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1 });
        worker.Schedule(inputA, inputB);
        using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
        string values = string.Join(", ", output.DownloadToArray());
        Debug.Log($"[EINSUM-REPRO] {name}: compiled and ran, output {values} (expected 1, 2, 3, 6, 4, 5, 6, 15)");
        return true;
    }
}
