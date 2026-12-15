# Build an isolated native x64 CPU runtime. Use -Offline after first setup.
[CmdletBinding()]
param(
    [switch]$Offline,
    [switch]$Profile,
    [switch]$CheckCpu,
    [switch]$TestAvx2,
    [ValidateRange(1, 128)][int]$Jobs = 12,
    [string]$Python
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root '.venv-win'
$exe = Join-Path $venv 'Scripts\python.exe'
$llama = Join-Path $root '.deps\llama.cpp'
# Same source revision as the optional b13171 Windows CUDA reference.
$revision = '88405c1afe4557e6e90e078650d94d61a3a568aa'
$oldPath = $env:PATH

function Confirm-NativeExit([string]$Task) {
    if ($LASTEXITCODE -ne 0) { throw "$Task failed with exit code $LASTEXITCODE." }
}

Push-Location $root
try {
    $vswhere = Join-Path ([Environment]::GetFolderPath('ProgramFilesX86')) 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) { throw 'Install Visual Studio with Desktop development with C++.' }
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw 'Install the MSVC x64 toolchain and Windows SDK.' }
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    # Keep the probe independent of the AVX2 runtime and its dependencies.
    New-Item -ItemType Directory -Path 'build\desktop\bin' -Force | Out-Null
    & cl.exe /nologo /O2 /EHsc /std:c++17 /Fo:build\desktop\check-cpu.obj /Fe:build\desktop\bin\check-cpu.exe src\desktop\check_cpu.cpp
    Confirm-NativeExit 'Building CPU compatibility check'
    & .\build\desktop\bin\check-cpu.exe
    Confirm-NativeExit 'Checking CPU and operating system support'
    if ($CheckCpu) { return }
    if (-not (Test-Path -LiteralPath $exe)) {
        if ($Offline) { throw 'Missing .venv-win. Run once without -Offline to install the build tools.' }
        if (-not $Python) {
            $Python = (Get-Command python.exe -CommandType Application -All |
                Where-Object { $_.Source -notlike '*\WindowsApps\*' } |
                Select-Object -First 1).Source
        }
        if (-not $Python) { throw 'Install Python 3.11 or newer, or supply -Python PATH.' }
        & $Python -m venv $venv
        Confirm-NativeExit 'Creating Python environment'
    }
    & $exe -c "import sys; assert sys.version_info >= (3,11), 'Python 3.11 or newer required'"
    Confirm-NativeExit 'Checking Python'
    if (-not $Offline) {
        & $exe -m pip install --disable-pip-version-check 'cmake==4.5.1' 'ninja==1.13.2' 'ziglang==0.15.2'
        Confirm-NativeExit 'Installing pinned build tools'
    }
    if (-not (Test-Path -LiteralPath $llama)) {
        if ($Offline) { throw 'Missing .deps\llama.cpp. Run once without -Offline.' }
        & git init $llama
        Confirm-NativeExit 'Creating dependency checkout'
        & git -C $llama remote add origin https://github.com/ggml-org/llama.cpp.git
        Confirm-NativeExit 'Configuring dependency checkout'
        & git -C $llama fetch --depth 1 origin $revision
        Confirm-NativeExit 'Fetching llama.cpp'
        & git -C $llama checkout --detach FETCH_HEAD
        Confirm-NativeExit 'Checking out llama.cpp'
    }
    $head = & git -C $llama rev-parse HEAD
    Confirm-NativeExit 'Reading llama.cpp revision'
    if ($head -ne $revision) {
        throw "Existing $llama must be at $revision. Leaving it untouched."
    }
    $env:PATH = (Join-Path $venv 'Scripts') + ';' + $env:PATH
    $cmake = Join-Path $venv 'Scripts\cmake.exe'
    $profiling = if ($Profile) { 'ON' } else { 'OFF' }
    $build = if ($TestAvx2) { 'build\desktop-avx2' } else { 'build\desktop' }
    $fallback = if ($TestAvx2) { 'ON' } else { 'OFF' }
    & $cmake -S src/desktop -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release "-DLLMCPU_PROFILE=$profiling" "-DLLMCPU_TEST_AVX2_ONLY=$fallback"
    Confirm-NativeExit 'Configuring native CPU runtime'
    & $cmake --build $build --target llama-server llama-bench check-kquants check-desktop-logits pack-palette fit-screen --parallel $Jobs
    Confirm-NativeExit 'Building native CPU runtime'
    # A YMM operand alone does not guarantee AVX2. Some memory forms
    # silently require an EVEX encoding, which would fault on this CPU.
    $disassembly = & dumpbin.exe /disasm "$build\kquants.obj"
    Confirm-NativeExit 'Checking assembly instruction encodings'
    if (-not ($disassembly -match '^\s+[A-F0-9]+:\s+C[45]\s+')) {
        throw 'Could not verify the VEX assembly in kquants.obj.'
    }
    $evex = $disassembly -match '^\s+[A-F0-9]+:\s+62\s+'
    if ($evex) {
        throw "Unexpected EVEX instruction in the AVX2 kernels. $($evex[0])"
    }
    if ($TestAvx2 -and (($disassembly -match '\bvpdp\w+') -or -not ($disassembly -match '\bud2\b'))) {
        throw 'The AVX2 test object must trap every VNNI instruction.'
    }
    if (-not $TestAvx2) {
        $wide = & dumpbin.exe /disasm "$build\kquants_vl.obj"
        Confirm-NativeExit 'Checking AVX-512 assembly encodings'
        if (($wide -match '^\s+[A-F0-9]+:\s+C[45]\s+.*\bvpdp\w+') -or
            -not ($wide -match '\bvpdpbusd\s+zmm')) {
            throw 'Expected 512-bit dot products and no VEX-encoded VNNI in kquants_vl.obj.'
        }
    }
    & "$build\bin\check-kquants.exe"
    Confirm-NativeExit 'Testing assembly kernels'
} finally {
    $env:PATH = $oldPath
    Pop-Location
}
