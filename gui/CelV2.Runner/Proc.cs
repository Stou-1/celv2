using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using CelV2.Settings;
using Microsoft.Win32.SafeHandles;

[assembly: InternalsVisibleTo("CelV2.Tests")]

namespace CelV2.Runner
{
    // Process plumbing shared by the runner classes.
    internal static class Proc
    {
        public sealed class Output { public int ExitCode; public string Out, Err; }

        // Where this thread's tool command lines and messages go (EncodeJob.Log while a job runs); null drops them.
        [ThreadStatic] public static Action<string> Log;
        // This thread's tools run below normal priority (EncodeJob, by EncodeSettings.LowPriority).
        [ThreadStatic] public static bool LowPriority;

        public static Process Start(string exe, IEnumerable<string> args, bool stdin, bool stdout, bool stderr)
        {
            if (exe == null) throw new InvalidOperationException("tool not found");
            string joined = CommandBuilder.Join(args);
            var log = Log; if (log != null) log("> " + exe + " " + joined);
            var psi = new ProcessStartInfo(exe, joined)
            {
                UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardInput = stdin, RedirectStandardOutput = stdout, RedirectStandardError = stderr,
            };
            // Every tool writes UTF-8 (celv2enc and av2_mux through their UTF-8 active code page); the default would be
            // Console.OutputEncoding, CP932 in a GUI process. Setting it on a stream that is not redirected throws.
            if (stdout) psi.StandardOutputEncoding = Utf8;
            if (stderr) psi.StandardErrorEncoding = Utf8;
            EnsureBomFreeStdin();
            var p = Process.Start(psi);
            // shortcut: a child the tool starts before AssignProcessToJobObject is outside the job; ours start none that early.
            Job.Attach(p);
            if (LowPriority)
            {
                try { p.PriorityClass = ProcessPriorityClass.BelowNormal; }
                catch (InvalidOperationException) { }  // already ended
                catch (Win32Exception) { }
            }
            return p;
        }

        static readonly Encoding Utf8 = new UTF8Encoding(false);
        static bool stdinChecked;
        static readonly object StdinLock = new object();

        // .NET Framework builds the redirected stdin writer from Console.InputEncoding (cached on first read) and,
        // for UTF-8, writes a BOM into the pipe at start-up, which corrupts a binary y4m stream. Replace a UTF-8 input
        // encoding with a BOM-free one once, before the first Start. A GUI process without a console has code page 0.
        static void EnsureBomFreeStdin()
        {
            lock (StdinLock)
            {
                if (stdinChecked) return;
                stdinChecked = true;
                try
                {
                    if (Console.InputEncoding.GetPreamble().Length > 0) Console.InputEncoding = new UTF8Encoding(false);
                }
                catch (IOException) { } // no console attached: nothing to fix
            }
        }

        // Ends p and every process it started (its job), or p alone where it has no job.
        public static void Kill(Process p)
        {
            if (Job.Terminate(p)) return;
            try { p.Kill(); }
            catch (InvalidOperationException) { } // already exited
            catch (Win32Exception) { }            // exiting right now
        }

        // After p has exited: closes its job, which also ends anything it left running (KILL_ON_JOB_CLOSE).
        public static void Release(Process p) { Job.Release(p); }

        // Each started tool in a job object of its own that ends its whole tree when terminated (Kill) or when its last
        // handle closes: this process exiting or being killed. Process.Kill alone left ffmpeg (celv2enc --target-vmaf's
        // probes) running.
        static class Job
        {
            static readonly ConditionalWeakTable<Process, JobHandle> Jobs = new ConditionalWeakTable<Process, JobHandle>();

            public static void Attach(Process p)
            {
                var job = CreateJobObjectW(IntPtr.Zero, null);
                if (job.IsInvalid) { job.Dispose(); return; }
                var info = new ExtendedLimit { Basic = new BasicLimit { LimitFlags = 0x2000 } };  // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                if (!SetInformationJobObject(job, 9 /* JobObjectExtendedLimitInformation */, ref info, (uint)Marshal.SizeOf(info)) ||
                    !AssignProcessToJobObject(job, p.Handle))
                {
                    job.Dispose();  // as before: Kill ends p alone
                    return;
                }
                Jobs.Add(p, job);
            }

            public static bool Terminate(Process p)
            {
                JobHandle job;
                return Jobs.TryGetValue(p, out job) && TerminateJobObject(job, unchecked((uint)-1));  // Process.Kill's exit code
            }

            // Closes p's job handle now rather than at a finalizer: each tool run held one until a GC.
            public static void Release(Process p)
            {
                JobHandle job;
                if (p == null || !Jobs.TryGetValue(p, out job)) return;
                Jobs.Remove(p);
                job.Dispose();
            }

            sealed class JobHandle : SafeHandleZeroOrMinusOneIsInvalid
            {
                JobHandle() : base(true) { }
                protected override bool ReleaseHandle() { return CloseHandle(handle); }
            }

            [StructLayout(LayoutKind.Sequential)]
            struct BasicLimit
            {
                public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
                public uint LimitFlags;
                public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
                public uint ActiveProcessLimit;
                public UIntPtr Affinity;
                public uint PriorityClass, SchedulingClass;
            }

            [StructLayout(LayoutKind.Sequential)]
            struct ExtendedLimit
            {
                public BasicLimit Basic;
                public ulong ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes;  // IO_COUNTERS
                public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
            }

            [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern JobHandle CreateJobObjectW(IntPtr attributes, string name);
            [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(JobHandle job, int infoClass, ref ExtendedLimit info, uint size);
            [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(JobHandle job, IntPtr process);
            [DllImport("kernel32.dll")] static extern bool TerminateJobObject(JobHandle job, uint exitCode);
            [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
        }

        // Runs to completion, draining both streams. Cancelling kills the process (the caller checks the token).
        public static Output Capture(string exe, IEnumerable<string> args, CancellationToken cancel = default(CancellationToken))
        {
            var o = new StringBuilder();
            var e = new StringBuilder();
            using (var p = Start(exe, args, false, true, true))
            try
            {
                p.OutputDataReceived += (s, ev) => { if (ev.Data != null) lock (o) o.AppendLine(ev.Data); };
                p.ErrorDataReceived += (s, ev) => { if (ev.Data != null) lock (e) e.AppendLine(ev.Data); };
                p.BeginOutputReadLine();
                p.BeginErrorReadLine();
                using (cancel.Register(() => Kill(p))) p.WaitForExit();
                var log = Log;
                if (log != null)
                {
                    foreach (string l in (e + "\n" + o).Split('\n'))  // celv2enc's per-frame progress lines left out
                        if (l.Trim().Length > 0 && !l.StartsWith("progress frame=", StringComparison.Ordinal)) log(l.TrimEnd('\r'));
                    log("(終了コード " + p.ExitCode + ")");
                }
                return new Output { ExitCode = p.ExitCode, Out = o.ToString(), Err = e.ToString() };
            }
            finally { Release(p); }
        }

        // The last non-empty lines of text, for error messages.
        public static string Tail(string text, int lines)
        {
            var l = (text ?? "").Split('\n').Select(x => x.TrimEnd('\r')).Where(x => x.Trim().Length > 0).ToList();
            return string.Join("\n", l.Skip(Math.Max(0, l.Count - lines)));
        }
    }
}
