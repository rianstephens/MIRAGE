[CmdletBinding()]
param([string]$RepositoryRoot = '')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'Invoke-RoslynCheck.ps1')
$RepositoryRoot = Resolve-MirageRepositoryRoot $RepositoryRoot $PSScriptRoot
$taskResources = Join-Path $RepositoryRoot 'MIRAGE Unity/Assets/Resources'
$taskSources = @(
    (Join-Path $taskResources 'Models/Pose/Skeleton.cs'),
    (Join-Path $taskResources 'Scripts/Preference/PreferenceSpace.cs'),
    (Join-Path $taskResources 'Scripts/Preference/Editor/PreferenceChecks.cs')
)
# The BO service's region names (PreferenceBO/mirage_pbo/space.py) are compared with PreferenceSpace.RegionNames
$spaceFile = (Join-Path $RepositoryRoot 'PreferenceBO/mirage_pbo/space.py') -replace '\\', '/'
Invoke-MirageRoslynHarness -SourceFiles $taskSources -EntryExpression ('[Mirage.Validation.PreferenceChecks]::Run("' + $spaceFile + '")') -CompilerOptions @('/nowarn:1701')
Write-Output 'LIMIT: the mapping and the CPU field reference are checked; the GPU field per person, the splat pair and the controller choice need Unity (MIRAGE > Validate > Preference BO checks).'
