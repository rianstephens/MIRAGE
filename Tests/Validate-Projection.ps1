[CmdletBinding()]
param([string]$RepositoryRoot = '')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-RoslynCheck.ps1')
$RepositoryRoot = Resolve-MirageRepositoryRoot $RepositoryRoot $PSScriptRoot
$projection = Join-Path $RepositoryRoot 'MIRAGE Unity/Assets/Resources/Projection'
$sources = @(
    (Join-Path $projection 'CameraRayGeometry.cs'),
    (Join-Path $projection 'Editor/PatchAlignmentChecks.cs')
)
Invoke-MirageRoslynHarness -SourceFiles $sources -EntryExpression '[Mirage.Validation.PatchAlignmentChecks]::Run()'
$maskSources = @(
    (Join-Path $projection 'PatchMaskGeometry.cs'),
    (Join-Path $projection 'StereoLayout.cs'),
    (Join-Path $projection 'Editor/PatchMaskGeometryChecks.cs')
)
Invoke-MirageRoslynHarness -SourceFiles $maskSources -EntryExpression '[Mirage.Validation.PatchMaskGeometryChecks]::Run()'
$splatSources = @(
    (Join-Path $projection 'SplatPlacement.cs'),
    (Join-Path $projection 'Editor/SplatPlacementChecks.cs')
)
Invoke-MirageRoslynHarness -SourceFiles $splatSources -EntryExpression '[Mirage.Validation.SplatPlacementChecks]::Run()'
$repairSources = @(
    (Join-Path $projection 'SplatPlyPrepare.cs'),
    (Join-Path $projection 'Editor/SplatPlyPrepareChecks.cs')
)
Invoke-MirageRoslynHarness -SourceFiles $repairSources -EntryExpression '[Mirage.Validation.SplatPlyPrepareChecks]::Run()'
Write-Output 'LIMIT: synthetic pinhole camera, scene and eye positions. The Quest lens model (MRUK), environment depth over Link, the XR tracking space and the visible alignment are only checked in the headset, and so is stereo with two camera streams over Link. The GPU mask (PassthroughPatchMask.compute, mono and stereo bands) is compared with PatchMaskGeometry in Unity: MIRAGE > Validate > DR patch view checks.'
