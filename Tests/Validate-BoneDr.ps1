[CmdletBinding()]
param([string]$RepositoryRoot = '')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-RoslynCheck.ps1')
$RepositoryRoot = Resolve-MirageRepositoryRoot $RepositoryRoot $PSScriptRoot
$taskResources = Join-Path $RepositoryRoot 'MIRAGE Unity/Assets/Resources'
$taskSources = @(
    (Join-Path $taskResources 'Models/Pose/Skeleton.cs'),
    (Join-Path $taskResources 'Models/Pose/PoseTracking.cs'),
    (Join-Path $taskResources 'UI/Scripts/RegionDr.cs'),
    (Join-Path $taskResources 'UI/Scripts/GradientDrSet.cs'),
    (Join-Path $taskResources 'UI/Scripts/BoneDrSet.cs'),
    (Join-Path $taskResources 'Models/Face/FaceRegions.cs'),
    (Join-Path $taskResources 'UI/Scripts/Presets/MiragePresetStore.cs'),
    (Join-Path $PSScriptRoot 'BoneDrChecks.cs')
)
Invoke-MirageRoslynHarness -SourceFiles $taskSources -EntryExpression '[BoneDrChecks]::Run()' -CompilerOptions @('/nowarn:1701') -IncludeNewtonsoftJson
Write-Output 'LIMIT: the bone DR field is checked with its CPU reference (Skeleton.Evaluate). Run Unity with the pose model for GPU output and visual quality.'
