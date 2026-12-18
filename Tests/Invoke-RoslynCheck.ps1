function Resolve-MirageRepositoryRoot([string]$ProvidedRoot, [string]$ScriptDir) {
    if (-not [string]::IsNullOrWhiteSpace($ProvidedRoot)) { return $ProvidedRoot }
    return (Split-Path -Parent $ScriptDir)
}

function Invoke-MirageRoslynHarness {
    param(
        [string[]]$SourceFiles = @(),
        [string]$InlineSource = '',
        [string]$EntryExpression,
        [string[]]$EntryArguments = @(),
        [string[]]$CompilerOptions = @(),
        [switch]$IncludeNewtonsoftJson
    )

    if ($PSVersionTable.PSVersion.Major -ge 6) {
        $refs = @(Get-ChildItem -LiteralPath (Join-Path $PSHOME 'ref') -Filter '*.dll' | ForEach-Object { $_.FullName })
        if ($IncludeNewtonsoftJson) {
            $refs += [Newtonsoft.Json.JsonConvert].Assembly.Location
        }
        $refs = @($refs | Select-Object -Unique)
        if ($InlineSource) {
            Add-Type -TypeDefinition $InlineSource -ReferencedAssemblies $refs -IgnoreWarnings -CompilerOptions $CompilerOptions
        } else {
            Add-Type -Path $SourceFiles -ReferencedAssemblies $refs -IgnoreWarnings -CompilerOptions $CompilerOptions
        }
        $args = $EntryArguments
        return (Invoke-Expression $EntryExpression)
    }

    # Windows PowerShell 5.1 fallback: perform strict Roslyn C# compilation verification
    # (including UNITY_6000_4_OR_NEWER) using the bundled Roslyn compiler of the newest installed Unity Editor.
    # Default Unity Hub location plus the custom install location set in Unity Hub (secondaryInstallPath.json)
    $editorRoots = @('C:\Program Files\Unity\Hub\Editor')
    $hubInstallPath = Join-Path $env:APPDATA 'UnityHub\secondaryInstallPath.json'
    if (Test-Path -LiteralPath $hubInstallPath) {
        $customRoot = [string](Get-Content -LiteralPath $hubInstallPath -Raw | ConvertFrom-Json)
        if (-not [string]::IsNullOrWhiteSpace($customRoot)) { $editorRoots += $customRoot }
    }
    # Numeric sort, so that 6000.10 ranks above 6000.7
    $editorVersion = {
        $parsed = $null
        if ([version]::TryParse(($_.Name -replace '[a-zA-Z].*$', ''), [ref]$parsed)) { $parsed } else { [version]'0.0' }
    }
    $unityEditors = @($editorRoots | ForEach-Object { Get-ChildItem -LiteralPath $_ -Directory -ErrorAction SilentlyContinue } | Sort-Object $editorVersion -Descending)
    $cscDll = $null
    $dotnetExe = $null
    $netCoreDir = $null
    $jsonDll = $null
    $compilerEditor = $null

    foreach ($editor in $unityEditors) {
        $data = Join-Path $editor.FullName 'Editor\Data'
        # Unity 6.6+ ships Roslyn in DotNetSdk\sdk\<version>\Roslyn\bincore; earlier Unity 6 versions use DotNetSdkRoslyn and NetCoreRuntime.
        $sdkCsc = Get-ChildItem -Path (Join-Path $data 'DotNetSdk\sdk\*\Roslyn\bincore\csc.dll') -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1
        $layouts = @(
            @{ Csc = $(if ($sdkCsc) { $sdkCsc.FullName } else { '' }); Runtime = Join-Path $data 'DotNetSdk' },
            @{ Csc = Join-Path $data 'DotNetSdkRoslyn\csc.dll'; Runtime = Join-Path $data 'NetCoreRuntime' }
        )
        foreach ($layout in $layouts) {
            $candidateDotnet = Join-Path $layout.Runtime 'dotnet.exe'
            $sharedRoot = Join-Path $layout.Runtime 'shared\Microsoft.NETCore.App'
            if ($layout.Csc -and (Test-Path $layout.Csc) -and (Test-Path $candidateDotnet) -and (Test-Path $sharedRoot)) {
                $versionDir = Get-ChildItem -LiteralPath $sharedRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
                if ($versionDir) {
                    $cscDll = $layout.Csc
                    $dotnetExe = $candidateDotnet
                    $netCoreDir = $versionDir.FullName
                    $compilerEditor = $editor.Name
                    $candidateJson = Join-Path $data 'Managed\Newtonsoft.Json.dll'
                    if (Test-Path $candidateJson) { $jsonDll = $candidateJson }
                    break
                }
            }
        }
        if ($cscDll) { break }
    }

    if (-not $cscDll) {
        throw 'PowerShell 7 (pwsh) or a Unity 6 Editor with a bundled Roslyn compiler is required to validate C# 9+ MIRAGE sources.'
    }
    if ($IncludeNewtonsoftJson -and -not $jsonDll) {
        # Unity 6.6+ no longer ships Managed\Newtonsoft.Json.dll: use the project's com.unity.nuget.newtonsoft-json package
        # (present after the project was opened in Unity), then the copy in the editor's .NET SDK.
        $packageCache = Join-Path (Resolve-MirageRepositoryRoot '' $PSScriptRoot) 'MIRAGE Unity\Library\PackageCache'
        $sdkDir = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $cscDll))
        $jsonDll = @(
            Get-ChildItem -Path (Join-Path $packageCache 'com.unity.nuget.newtonsoft-json@*\Runtime\Newtonsoft.Json.dll') -ErrorAction SilentlyContinue
            Get-ChildItem -Path (Join-Path $sdkDir 'Newtonsoft.Json.dll') -ErrorAction SilentlyContinue
        ) | Select-Object -First 1 -ExpandProperty FullName
    }

    $workDir = Join-Path ([System.IO.Path]::GetTempPath()) ('mirage-roslyn-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $workDir -Force | Out-Null
    try {
        $allSources = @($SourceFiles)
        if ($InlineSource) {
            $inlinePath = Join-Path $workDir 'InlineCheck.cs'
            [System.IO.File]::WriteAllText($inlinePath, $InlineSource)
            $allSources += $inlinePath
        }

        $csExpr = $EntryExpression -replace '\[([A-Za-z0-9_.]+)\]::', '$1.'
        $csExpr = $csExpr.Replace('$args', 'args')
        $entryPath = Join-Path $workDir 'ProgramEntry.cs'
        $entryCode = @"
public static class MirageRoslynRunnerEntry
{
    public static int Main(string[] args)
    {
        object result = $csExpr;
        if (result != null) System.Console.WriteLine(result);
        return 0;
    }
}
"@
        [System.IO.File]::WriteAllText($entryPath, $entryCode)
        $allSources += $entryPath

        $coreRefs = Get-ChildItem -LiteralPath $netCoreDir -Filter '*.dll' | Where-Object {
            $_.Name -match '^(System\.|mscorlib\.dll$|netstandard\.dll$|Microsoft\.CSharp\.dll$)' -and
            $_.Name -notmatch 'Native'
        }

        foreach ($unityStreamDefines in @('', 'UNITY_6000_4_OR_NEWER')) {
            $outDll = Join-Path $workDir ("MirageCheck_" + $(if ($unityStreamDefines) { 'u66' } else { 'base' }) + ".dll")
            $rspPath = Join-Path $workDir 'compile.rsp'
            $rspLines = @(
                '/nologo',
                '/target:exe',
                '/langversion:latest',
                '/nowarn:0169,0414,0618,0649,1701,1702',
                "/out:`"$outDll`""
            )
            foreach ($opt in $CompilerOptions) {
                if (-not [string]::IsNullOrWhiteSpace($opt)) { $rspLines += $opt }
            }
            if ($unityStreamDefines) {
                $rspLines += "/define:$unityStreamDefines"
            }
            foreach ($ref in $coreRefs) {
                $rspLines += "/r:`"$($ref.FullName)`""
            }
            if ($IncludeNewtonsoftJson) {
                if (-not $jsonDll) { throw 'Newtonsoft.Json.dll was not found (Unity Editor Managed folder, MIRAGE Unity/Library/PackageCache, or the editor .NET SDK). Open the project in Unity once.' }
                $rspLines += "/r:`"$jsonDll`""
            }
            foreach ($src in $allSources) {
                $rspLines += "`"$src`""
            }
            [System.IO.File]::WriteAllLines($rspPath, $rspLines)

            $compileOut = & $dotnetExe $cscDll "@$rspPath" 2>&1
            if ($LASTEXITCODE -ne 0) {
                throw ("Roslyn compilation failed ($unityStreamDefines):`n" + ($compileOut -join "`n"))
            }
        }

        return "PASS (Roslyn C# compile check with the Unity $compilerEditor compiler across baseline + UNITY_6000_4_OR_NEWER): $($SourceFiles.Count) source file(s) compiled cleanly. Install PowerShell 7 (pwsh) to execute managed test assemblies on hosts with Smart App Control."
    } finally {
        Remove-Item -LiteralPath $workDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
