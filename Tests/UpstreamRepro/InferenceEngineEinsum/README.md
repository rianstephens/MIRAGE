# Inference Engine repro: FunctionalGraph.Compile throws in EinsumToMatMulPass

Minimal Unity project for a bug report to Unity. It needs no model file. MIRAGE works around the bug in `DepthAnythingRunner` (see the README, Known issues), and `MIRAGE > Validate > Depth Anything GPU check` reports when a package update fixes it.

## Run

- Editor: open this folder in Unity 6000.2.2f1, then **Repro > Compile Einsum graph**. The Console shows the exception.
- Batch: `Unity -batchmode -nographics -projectPath <this folder> -executeMethod EinsumCompileRepro.RunBatch -logFile -`. Exit code 1 means the bug reproduced.

## Submit

Open the project in the editor and use **Help > Report a Bug**. The Bug Reporter attaches the project. Paste the text below.

**Status:** submitted through the Unity Bug Reporter (6000.2.2f1) on 2026-12-08. Case number: pending.

## Bug report

**Title:** FunctionalGraph.Compile throws NullReferenceException in EinsumToMatMulPass for a two-operand Einsum

**Package:** com.unity.ai.inference 2.6.1. **Editor:** 6000.2.2f1, Windows 11.

**Description:** `FunctionalGraph.Compile` throws a `NullReferenceException` when the graph contains a two-operand `Functional.Einsum`. The example from the `Functional.Einsum` documentation (`"ij,jk->ik"`) is enough. The same product with `Functional.MatMul` compiles and runs. Models imported from ONNX that contain Einsum layers (for example the ViT encoder of Depth Anything 3) fail the same way when they are embedded in a `FunctionalGraph` with `Functional.Forward`. `ModelLoader.Load` alone works.

**Steps:**

1. Open the attached project.
2. Select **Repro > Compile Einsum graph**.

**Expected:** both graphs compile and output `1, 2, 3, 6, 4, 5, 6, 15`.

**Actual:** the MatMul control outputs `1, 2, 3, 6, 4, 5, 6, 15`. The Einsum graph throws:

```text
System.NullReferenceException: Object reference not set to an instance of an object
  at Unity.InferenceEngine.Compiler.Passes.Optimization.EinsumToMatMulPass.Run (GraphModule gm) in Runtime/Core/Compiler/Passes/EinsumToMatMulPass.cs:238
  at Unity.InferenceEngine.ModelOptimizer.RunPasses (GraphModule gm, GraphPass[] passes) in Runtime/Core/Backends/ModelOptimizer.cs:19
  at Unity.InferenceEngine.ModelOptimizer.OptimizeGraph (GraphModule gm) in Runtime/Core/Backends/ModelOptimizer.cs:47
  at Unity.InferenceEngine.FunctionalGraph.Compile () in Runtime/Core/Functional/FunctionalGraph.cs:269
  at Unity.InferenceEngine.FunctionalGraph.Compile (FunctionalTensor[] outputs) in Runtime/Core/Functional/FunctionalGraph.cs:299
```

**Cause:** `FunctionalGraph.BuildGraphModule` (FunctionalGraph.cs:315) creates layer nodes with `gm.graph.CallFunction` and does not set `Node.partialTensor`. Only input nodes get one (`GraphModuleExtensions.Input`, line 16). `GraphModuleExtensions.Layer` (line 43) infers and sets the partial tensor, but `BuildGraphModule` does not use it. `ModelOptimizer.OptimizeGraph` runs `EinsumToMatMulPass` second, before `FuseConstantsPass` assigns partial tensors. The pass dereferences `einsumNode.partialTensor.shape` (EinsumToMatMulPass.cs:238) and, when an operand is a layer output, `operands[i].partialTensor.shape` (line 138).

**Possible fixes:** infer the partial tensors of layer nodes in `BuildGraphModule`, as `GraphModuleExtensions.Layer` does, or skip Einsum nodes without a partial tensor in `EinsumToMatMulPass`.

**Workaround:** compile pre- and post-processing as separate graphs and run the imported model with its own `Worker`.
