; GPURouter v2.4.2 standalone zero-Python Windows installer (Inno Setup 6)
; License: MITNC-1.0 (LicenseRef-MITNC-1.0)
; Zero hard-coded author paths: pass /DStageDir, /DOutDir, /DAssetsDir, /DAppVersion via build_v3_installer.ps1.

#ifndef StageDir
  #define StageDir "stage"
#endif
#ifndef OutDir
  #define OutDir "out"
#endif
#ifndef AssetsDir
  #define AssetsDir "assets"
#endif
#ifndef AppVersion
  #define AppVersion "2.4.2"
#endif

#define AppName "GPURouter"
#define AppPublisher "GPURouter"
#define AppExeName "gpurouter.exe"
#define AppURL "https://github.com/hehesiyu123456-cyber/GPURouter"

[Setup]
AppId={{8F6C2B54-2A9E-4F13-9C4D-7B1E3D8A5F30}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} v{#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
DefaultDirName={localappdata}\Programs\GPURouter
DefaultGroupName={#AppName}
DisableWelcomePage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=GPURouter-v{#AppVersion}-Setup
SetupIconFile={#AssetsDir}\gpurouter.ico
WizardImageFile={#AssetsDir}\wizard_side.bmp
WizardSmallImageFile={#AssetsDir}\wizard_small.bmp
WizardStyle=modern
UninstallDisplayIcon={app}\assets\gpurouter.ico
UninstallDisplayName={#AppName} v{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=yes
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Messages]
SetupAppTitle=GPURouter 安装程序
SetupWindowTitle=GPURouter v{#AppVersion} 安装向导
ButtonNext=下一步(&N) >
ButtonBack=< 上一步(&B)
ButtonCancel=取消
ButtonInstall=立即安装(&I)
ButtonFinish=完成(&F)
ButtonBrowse=浏览(&R)...
WelcomeLabel1=欢迎使用 GPURouter v{#AppVersion} 安装向导
WelcomeLabel2=本向导将安装原生 Rust 单文件版 GPURouter（NVIDIA GPU PCB 自动布线引擎、桌面伴随侧边栏与内置 EasyEDA Pro 扩展插件）。%n%n无需 Python 或外部编译运行时，安装完成后将自动打开右侧边栏。%n%n许可协议：MITNC-1.0（LicenseRef-MITNC-1.0）
ClickNext=点击「下一步」继续，或点击「取消」退出安装。
WizardSelectDir=选择安装位置
SelectDirDesc=您希望将 GPURouter 安装到哪里？
SelectDirLabel3=安装程序将把 GPURouter 安装到以下文件夹（原生支持中文路径）。
SelectDirBrowseLabel=点击「下一步」继续，或点击「浏览」选择其他文件夹。
DiskSpaceMBLabel=至少需要 [mb] MB 可用磁盘空间。
WizardSelectTasks=选择附加任务
SelectTasksDesc=选择需要创建的快捷方式
WizardReady=准备安装
ReadyLabel1=安装程序已准备好将 GPURouter 安装到您的电脑。
WizardInstalling=正在安装
InstallingLabel=正在安装 GPURouter，请稍候...
FinishedHeadingLabel=GPURouter 安装完成
FinishedLabelNoIcons=GPURouter 已安装到您的电脑。
FinishedLabel=GPURouter 已安装到您的电脑。点击「完成」后将自动启动右侧边栏。
ClickFinish=点击「完成」退出安装向导。
ExitSetupTitle=退出安装
ExitSetupMessage=安装尚未完成，确定要退出吗？

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式 ({#AppName})"; GroupDescription: "快捷方式选项:"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; IconFilename: "{app}\assets\gpurouter.ico"; Comment: "启动 GPURouter 右侧边栏"
Name: "{group}\卸载 {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; IconFilename: "{app}\assets\gpurouter.ico"; Tasks: desktopicon; Comment: "启动 GPURouter 右侧边栏"

[Run]
Filename: "{app}\{#AppExeName}"; Description: "立即启动 GPURouter 侧边栏"; Flags: nowait postinstall skipifsilent
