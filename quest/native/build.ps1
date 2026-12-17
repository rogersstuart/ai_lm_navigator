# Build a sideloadable ARM64 APK using the Android SDK, NDK and JDK 17.
$ErrorActionPreference = 'Stop'
$Sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { "$env:LOCALAPPDATA\Android\Sdk" }
$Tools = "$Sdk\build-tools\35.0.0"
$Platform = "$Sdk\platforms\android-34\android.jar"
$Bin = "$Sdk\ndk\28.2.13676358\toolchains\llvm\prebuilt\windows-x86_64\bin"
function Invoke-BuildTool {
    $Program = $args[0]
    $Arguments = $args[1..($args.Length-1)]
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)" }
}
Push-Location $PSScriptRoot
try {
    $Build = "$PSScriptRoot\build"
    $Loader = "$Build\loader.aar"
    $Lib = "$Build\lib\arm64-v8a"
    $Key = "$Build\navigator.keystore"
    $Apk = "$PSScriptRoot\RobotNavigator.apk"
    New-Item -ItemType Directory -Force -Path $Lib,"$Build\classes","$Build\META-INF" | Out-Null
    if (!(Test-Path $Loader)) {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://repo.maven.apache.org/maven2/org/khronos/openxr/openxr_loader_for_android/1.1.54/openxr_loader_for_android-1.1.54.aar' -OutFile $Loader
    }
    if ((Get-FileHash $Loader).Hash -ne '66702FC24475D7A5362688E77444670124C2FA119745D14C2524BCF3EB584834') {
        throw 'OpenXR loader checksum mismatch'
    }
    Invoke-BuildTool tar.exe -xf $Loader -C $Build
    Copy-Item "$Build\jni\arm64-v8a\libopenxr_loader.so" $Lib -Force
    Copy-Item "$Build\META-INF\LICENSE" "$Build\META-INF\LICENSE-OpenXR.txt" -Force
    Invoke-BuildTool "$Bin\clang++.exe" --target=aarch64-linux-android29 -std=c++17 -Wall -Wextra -Wno-missing-field-initializers -O2 -fPIC -shared -static-libstdc++ "-Wl,-z,max-page-size=16384" "-Wl,--no-undefined" "-I$Build\prefab\modules\headers\include" navigator.cpp "-L$Lib" -lopenxr_loader -lEGL -lGLESv3 -ljnigraphics -landroid -llog -o "$Lib\libnavigator.so"
    Invoke-BuildTool javac -encoding UTF-8 --release 11 -classpath $Platform -d "$Build\classes" Link.java ArmControls.java Film.java Navigator.java
    Invoke-BuildTool jar cf "$Build\app.jar" -C "$Build\classes" .
    Invoke-BuildTool "$Tools\d8.bat" --min-api 29 --lib $Platform --output $Build "$Build\app.jar"
    Invoke-BuildTool "$Tools\aapt2.exe" compile --dir res -o "$Build\res.zip"
    Invoke-BuildTool "$Tools\aapt2.exe" link --manifest AndroidManifest.xml -A assets -I $Platform -o "$Build\base.apk" "$Build\res.zip"
    Push-Location $Build
    try {
        Invoke-BuildTool "$Tools\aapt.exe" add base.apk classes.dex lib/arm64-v8a/libnavigator.so lib/arm64-v8a/libopenxr_loader.so META-INF/LICENSE-OpenXR.txt
        Invoke-BuildTool "$Tools\zipalign.exe" -f -P 16 4 base.apk aligned.apk
        if (!(Test-Path $Key)) {
            Invoke-BuildTool keytool -genkeypair -keystore $Key -storepass android -alias navigator -keypass android -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Robot Navigator Development"
        }
        Invoke-BuildTool "$Tools\apksigner.bat" sign --ks $Key --ks-pass pass:android --ks-key-alias navigator --out $Apk aligned.apk
        Invoke-BuildTool "$Tools\apksigner.bat" verify --verbose $Apk
        Write-Output "Built $Apk"
    } finally { Pop-Location }
} finally { Pop-Location }
