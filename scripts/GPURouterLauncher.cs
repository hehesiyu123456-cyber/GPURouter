using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("GPURouter")]
[assembly: AssemblyDescription("GPURouter v2.0 Desktop Companion Launcher (MITNC-1.0)")]
[assembly: AssemblyProduct("GPURouter")]
[assembly: AssemblyVersion("2.0.0.0")]
[assembly: AssemblyFileVersion("2.0.0.0")]

namespace GPURouterLauncher
{
    static class Program
    {
        private static bool IsAscii(string s)
        {
            if (string.IsNullOrEmpty(s)) return false;
            foreach (char c in s)
            {
                if (c >= 128) return false;
            }
            return true;
        }

        private static bool TryEnsureWritable(string dir)
        {
            try
            {
                Directory.CreateDirectory(dir);
                string probe = Path.Combine(dir, ".write_probe");
                File.WriteAllText(probe, "ok");
                File.Delete(probe);
                return true;
            }
            catch
            {
                return false;
            }
        }

        private static string PickAsciiRunRoot(string installDir)
        {
            List<string> candidates = new List<string>();
            string envRoot = Environment.GetEnvironmentVariable("GPUROUTER_ASCII_ROOT");
            if (IsAscii(envRoot)) candidates.Add(envRoot);

            string progData = Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData);
            if (IsAscii(progData)) candidates.Add(Path.Combine(progData, "GPURouter", "run"));

            string pubDir = Environment.GetEnvironmentVariable("PUBLIC");
            if (IsAscii(pubDir)) candidates.Add(Path.Combine(pubDir, "GPURouter", "run"));

            string localRun = Path.Combine(installDir, "run");
            if (IsAscii(localRun)) candidates.Add(localRun);

            string sysDrive = Environment.GetEnvironmentVariable("SystemDrive");
            if (IsAscii(sysDrive)) candidates.Add(Path.Combine(sysDrive.TrimEnd('\\', '/') + "\\", "GPURouter", "run"));

            foreach (string c in candidates)
            {
                if (TryEnsureWritable(c)) return c;
            }
            return localRun;
        }

        private static string EnsureAsciiJunction(string targetDir, string linkPath)
        {
            if (IsAscii(targetDir) || string.IsNullOrEmpty(linkPath)) return targetDir;
            try
            {
                if (Directory.Exists(linkPath))
                {
                    // Re-create junction cleanly if needed
                    ProcessStartInfo rmPsi = new ProcessStartInfo("cmd.exe", "/c rmdir " + QuoteArg(linkPath));
                    rmPsi.CreateNoWindow = true;
                    rmPsi.UseShellExecute = false;
                    Process rmP = Process.Start(rmPsi);
                    if (rmP != null) rmP.WaitForExit(3000);
                }
                ProcessStartInfo mkPsi = new ProcessStartInfo("cmd.exe", "/c mklink /J " + QuoteArg(linkPath) + " " + QuoteArg(targetDir));
                mkPsi.CreateNoWindow = true;
                mkPsi.UseShellExecute = false;
                Process mkP = Process.Start(mkPsi);
                if (mkP != null) mkP.WaitForExit(3000);
                if (Directory.Exists(linkPath)) return linkPath;
            }
            catch { }
            return targetDir;
        }

        private static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg)) return "\"\"";
            if (arg.IndexOfAny(new char[] { ' ', '\t', '"', '\n', '\r' }) < 0) return arg;
            StringBuilder sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            foreach (char ch in arg)
            {
                if (ch == '\\')
                {
                    backslashes++;
                }
                else if (ch == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    sb.Append('\\', backslashes);
                    sb.Append(ch);
                    backslashes = 0;
                }
            }
            sb.Append('\\', backslashes * 2);
            sb.Append('"');
            return sb.ToString();
        }

        [STAThread]
        static int Main(string[] args)
        {
            try
            {
                string exePath = Assembly.GetExecutingAssembly().Location;
                string installDir = Path.GetDirectoryName(exePath);
                if (string.IsNullOrEmpty(installDir)) installDir = AppDomain.CurrentDomain.BaseDirectory;

                string runtimeDir = Path.Combine(installDir, "runtime");
                string pythonw = Path.Combine(runtimeDir, "pythonw.exe");
                string appDir = Path.Combine(installDir, "app");
                string sitePackages = Path.Combine(runtimeDir, "Lib", "site-packages");
                string eextPath = Path.Combine(installDir, "plugin", "gpurouter-lceda-plugin.eext");

                if (!File.Exists(pythonw))
                {
                    MessageBox.Show(
                        "未找到内置 Python 运行时：\n" + pythonw + "\n\n请重新运行安装程序。",
                        "GPURouter 启动失败",
                        MessageBoxButtons.OK,
                        MessageBoxIcon.Error);
                    return 2;
                }

                string runRoot = PickAsciiRunRoot(installDir);
                string tmpDir = Path.Combine(runRoot, "tmp");
                string cupyCache = Path.Combine(runRoot, "cupy_cache");
                Directory.CreateDirectory(tmpDir);
                Directory.CreateDirectory(cupyCache);

                StringBuilder argBuilder = new StringBuilder("-m gpurouter.sidebar_app");
                if (args == null || args.Length == 0)
                {
                    argBuilder.Append(" --port 8765");
                }
                else
                {
                    foreach (string a in args)
                    {
                        argBuilder.Append(' ');
                        argBuilder.Append(QuoteArg(a));
                    }
                }

                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = pythonw;
                psi.Arguments = argBuilder.ToString();
                psi.WorkingDirectory = appDir;
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;

                // Pure-ASCII runtime & CuPy JIT immunity
                psi.EnvironmentVariables["TEMP"] = tmpDir;
                psi.EnvironmentVariables["TMP"] = tmpDir;
                psi.EnvironmentVariables["TMPDIR"] = tmpDir;
                psi.EnvironmentVariables["CUPY_CACHE_DIR"] = cupyCache;
                psi.EnvironmentVariables["GPUROUTER_ASCII_ROOT"] = runRoot;
                psi.EnvironmentVariables["PYTHONUTF8"] = "1";
                psi.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
                psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
                psi.EnvironmentVariables["GPUROUTER_CONSOLE_LOG"] = "1";
                string asciiSp = EnsureAsciiJunction(sitePackages, Path.Combine(runRoot, "site-packages"));
                string asciiApp = EnsureAsciiJunction(appDir, Path.Combine(runRoot, "app"));

                psi.EnvironmentVariables["PYTHONPATH"] = asciiApp + ";" + asciiSp;

                if (File.Exists(eextPath))
                {
                    psi.EnvironmentVariables["GPUROUTER_EEXT_PATH"] = eextPath;
                }

                string nvrtcBin = Path.Combine(asciiSp, "nvidia", "cuda_nvrtc", "bin");
                string cudartBin = Path.Combine(asciiSp, "nvidia", "cuda_runtime", "bin");
                string nvjitBin = Path.Combine(asciiSp, "nvidia", "nvjitlink", "bin");
                string oldPath = Environment.GetEnvironmentVariable("PATH") ?? "";
                string newPath = string.Join(";", new string[] { nvrtcBin, cudartBin, nvjitBin, runtimeDir, oldPath });
                psi.EnvironmentVariables["PATH"] = newPath;

                Process.Start(psi);
                return 0;
            }
            catch (Exception ex)
            {
                MessageBox.Show(
                    "GPURouter 启动异常：\n" + ex.Message,
                    "GPURouter 启动失败",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error);
                return 1;
            }
        }
    }
}
