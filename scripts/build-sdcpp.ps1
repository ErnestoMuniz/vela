$ErrorActionPreference = "Stop"

$VelaDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SdCppDir = if ($env:SDCPP_DIR) { $env:SDCPP_DIR } else { Join-Path $VelaDir "stable-diffusion.cpp" }
$SdCppRepo = if ($env:SDCPP_REPO) { $env:SDCPP_REPO } else { "https://github.com/leejet/stable-diffusion.cpp.git" }
$SdCppRef = if ($env:SDCPP_REF) { $env:SDCPP_REF } else { "400a53052b71177602590abfb33f8a39829d7d0a" }
$BuildDir = if ($env:BUILD_DIR) { $env:BUILD_DIR } else { Join-Path $SdCppDir "build" }

Write-Host "[vela] Vela dir : $VelaDir"
Write-Host "[vela] sd.cpp   : $SdCppDir"

if (-not (Test-Path (Join-Path $SdCppDir ".git"))) {
    Write-Host "[vela] Cloning stable-diffusion.cpp..."
    git clone $SdCppRepo $SdCppDir
    if ($SdCppRef) {
        git -C $SdCppDir checkout $SdCppRef
    }
    git -C $SdCppDir submodule update --init --recursive
}

$patchFile = Join-Path $VelaDir "sdcpp-vela.patch"
git -C $SdCppDir apply --reverse --check $patchFile 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "[vela] sdcpp-vela.patch already applied."
} else {
    Write-Host "[vela] Applying sdcpp-vela.patch..."
    git -C $SdCppDir apply $patchFile
}

Write-Host "[vela] Configuring stable-diffusion.cpp + Vela..."
cmake -S $SdCppDir -B $BuildDir `
    -DCMAKE_BUILD_TYPE=Release `
    -DSD_VULKAN=ON `
    -DSD_SERVER_BUILD_FRONTEND=OFF `
    -DSD_VELA_DIR="$VelaDir"

Write-Host "[vela] Building sd-cli and sd-server..."
cmake --build $BuildDir --config Release --target sd-cli sd-server --parallel

Write-Host "[vela] Building standalone Vela packer tools..."
$ToolsDir = Join-Path $VelaDir "build-tools"
cmake -S $VelaDir -B $ToolsDir -DCMAKE_BUILD_TYPE=Release
cmake --build $ToolsDir --config Release --target vela-pack vela-pack-gguf --parallel

Write-Host ""
Write-Host "[vela] Build complete!"
Write-Host "  sd-cli         : $BuildDir\bin\Release\sd-cli.exe"
Write-Host "  sd-server      : $BuildDir\bin\Release\sd-server.exe"
Write-Host "  vela-pack      : $ToolsDir\Release\vela-pack.exe"
Write-Host "  vela-pack-gguf : $ToolsDir\Release\vela-pack-gguf.exe"
