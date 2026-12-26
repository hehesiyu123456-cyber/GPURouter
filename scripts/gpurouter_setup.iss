; GPURouter v2.0 standalone Windows installer (Inno Setup 6)
; License: MITNC-1.0 (MIT + NO CLAUDE License)
; Zero hard-coded author paths: pass /DRepoDir, /DStageDir, /DOutDir, /DAppVersion via build_installer.ps1.

#ifndef RepoDir
  #define RepoDir ".."
#endif
#ifndef StageDir
  #define StageDir "..\..\scratch\installer_stage"
#endif
#ifndef OutDir
  #define OutDir "..\..\dist"
#endif
#ifndef AppVersion
  #define AppVersion "2.0.0-beta"
#endif

#define AppName "GPURouter"
#define AppPublisher "GPURouter"
#define AppExeName "GPURouter.exe"
#define AppURL "https://github.com/hehesiyu123456-cyber/GPURouter"

[Setup]
AppId={{8F6C2B54-2A9E-4F13-9C4D-7B1E3D8A5F20}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} v{#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
DefaultDirName=C:\GPURouter
DefaultGroupName={#AppName}
DisableWelcomePage=no
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=GPURouter-v{#AppVersion}-Setup
SetupIconFile={#RepoDir}\assets\brand\gpurouter.ico
WizardImageFile={#RepoDir}\assets\brand\wizard_side.bmp
WizardSmallImageFile={#RepoDir}\assets\brand\wizard_small.bmp
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExeName}
UninstallDisplayName={#AppName} v{#AppVersion}
Compression=lzma2/fast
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
WelcomeLabel1=欢迎使用 GPURouter 安装向导
WelcomeLabel2=本向导将在您的电脑上安装 GPURouter（NVIDIA GPU PCB 自动布线引擎与桌面伴随侧边栏，内置嘉立创 EDA 专业版扩展插件）。%n%n安装完成后将自动打开桌面侧边栏，并一步步引导您导入嘉立创 EDA 插件。%n%n许可协议：MITNC-1.0（禁止一切 Claude / Anthropic 接入）
ClickNext=点击「下一步」继续，或点击「取消」退出安装。
WizardSelectDir=选择安装位置
SelectDirDesc=您希望将 GPURouter 安装到哪里？
SelectDirLabel3=安装程序将把 GPURouter 安装到以下文件夹（建议使用纯英文路径，避免 CUDA 编译路径问题）。
SelectDirBrowseLabel=点击「下一步」继续，或点击「浏览」选择其他文件夹。
DiskSpaceMBLabel=至少需要 [mb] MB 可用磁盘空间。
WizardSelectTasks=选择附加任务
SelectTasksDesc=选择需要创建的快捷方式
WizardReady=准备安装
ReadyLabel1=安装程序已准备好将 GPURouter 安装到您的电脑。
WizardInstalling=正在安装
InstallingLabel=正在安装 GPURouter 及内置运行环境，请稍候...
FinishedHeadingLabel=GPURouter 安装完成
FinishedLabelNoIcons=GPURouter 已安装到您的电脑。
FinishedLabel=GPURouter 已安装到您的电脑。点击「完成」后将自动启动右侧边栏，并引导您完成嘉立创 EDA 插件导入。
ClickFinish=点击「完成」退出安装向导。
ExitSetupTitle=退出安装
ExitSetupMessage=安装尚未完成，确定要退出吗？

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式 ({#AppName})"; GroupDescription: "快捷方式选项:"

[Dirs]
Name: "{app}\run"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"; IconFilename: "{app}\{#AppExeName}"; Comment: "启动 GPURouter 右侧边栏 (NVIDIA GPU PCB 布线)"
Name: "{group}\卸载 {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; IconFilename: "{app}\{#AppExeName}"; Tasks: desktopicon; Comment: "启动 GPURouter 右侧边栏"

[Run]
Filename: "{app}\{#AppExeName}"; Description: "立即启动 GPURouter 侧边栏（进入嘉立创插件安装指引）"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\run"
