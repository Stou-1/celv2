using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace CelV2.Runner
{
    // One coded frame from celv2enc's "progress frame=N type=T qindex=Q bytes=B" (T: K keyframe, P lone frame,
    // A anchor, B the others). An older celv2enc's "progress frame=N" gives Type '?', Qindex 0, Bytes -1.
    public sealed class FrameInfo { public long Frame; public char Type = '?'; public int Qindex; public long Bytes = -1; }

    public static class ProgressLine
    {
        const string Prefix = "progress frame=";

        // null for any other line.
        public static FrameInfo Parse(string line)
        {
            if (line == null || !line.StartsWith(Prefix, StringComparison.Ordinal)) return null;
            string[] parts = line.Substring(Prefix.Length).Split(' ');
            long frame;
            if (!long.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out frame)) return null;
            var f = new FrameInfo { Frame = frame };
            foreach (string p in parts.Skip(1))
            {
                int eq = p.IndexOf('=');
                if (eq < 0) continue;
                string k = p.Substring(0, eq), v = p.Substring(eq + 1);
                if (k == "type" && v.Length == 1) f.Type = v[0];
                else if (k == "qindex") int.TryParse(v, NumberStyles.None, CultureInfo.InvariantCulture, out f.Qindex);
                else if (k == "bytes" && !long.TryParse(v, NumberStyles.None, CultureInfo.InvariantCulture, out f.Bytes)) f.Bytes = -1;
            }
            return f;
        }
    }

    // celv2enc --profile's summary: the lines from "celv2: profile begin" to "celv2: profile end" (markers kept).
    public sealed class ProfileBlock
    {
        public const string BeginMarker = "celv2: profile begin", EndMarker = "celv2: profile end";
        List<string> lines;  // null outside a block

        public bool Open { get { return lines != null; } }  // a begin marker seen, its end not yet

        // Each stderr line in order; returns the whole block at its end marker, else null.
        public IReadOnlyList<string> Add(string line)
        {
            if (line == BeginMarker) lines = new List<string>();
            if (lines == null) return null;
            lines.Add(line);
            if (line != EndMarker) return null;
            var done = lines;
            lines = null;
            return done;
        }
    }

    // What the details window shows of the running (or last) encode: filled from any thread, read as a Snapshot.
    public sealed class EncodeDetails
    {
        public const int MaxLogLines = 2000;

        public sealed class View
        {
            public string Name = "", Stage = "", Engine = "";
            public int Pass;                      // 1 from the first frame; frame 1 again (target size's second pass) adds 1
            public long Total;                    // the input's frame count, 0 unknown
            public TimeSpan Elapsed;
            public bool Running;
            public IReadOnlyList<FrameInfo> Frames = new FrameInfo[0];
            public long Bytes;                    // the frames' bytes so far (this pass)
            public double Kbps;                   // their bitrate at the input's frame rate
            public long ProjectedBytes = -1;      // the video's bytes at the end at this rate, -1 unknown
            public IReadOnlyList<string> Log = new string[0];
            public long LogLinesSeen;             // every line added, kept or not (the window appends the new ones)
            public IReadOnlyList<string> Profile = new string[0];  // celv2enc --profile's summary (ProfileBlock), kept apart from the log's cap
            public int RunId;                     // 1 up at each Begin: a new encode's log, even of the last one's length
            public long Version;                  // 1 up at each change: the window skips copying an unchanged view
        }

        readonly object gate = new object();
        readonly List<FrameInfo> frames = new List<FrameInfo>();
        readonly Queue<string> log = new Queue<string>();
        readonly System.Diagnostics.Stopwatch clock = new System.Diagnostics.Stopwatch();
        string name = "", stage = "", engine = "";
        IReadOnlyList<string> profile = new string[0];
        int pass, run;
        long total, bytes, logSeen, version;
        double fps;

        public long Version { get { lock (gate) return version; } }
        public TimeSpan Elapsed { get { lock (gate) return clock.Elapsed; } }

        public void Begin(string name, long totalFrames, int fpsNum, int fpsDen)
        {
            lock (gate)
            {
                run++; version++;
                this.name = name ?? ""; stage = ""; engine = "";
                pass = 0; total = totalFrames; bytes = 0;
                fps = fpsNum > 0 && fpsDen > 0 ? (double)fpsNum / fpsDen : 0;
                frames.Clear(); log.Clear(); logSeen = 0;
                profile = new string[0];
                clock.Restart();
            }
        }

        // The last summary of this encode (サイズ指定's pass 2 replaces pass 1's).
        public void SetProfile(IReadOnlyList<string> block) { lock (gate) { profile = block ?? new string[0]; version++; } }

        public void End() { lock (gate) { clock.Stop(); version++; } }
        public void SetStage(string s) { lock (gate) { stage = s ?? ""; version++; } }
        public void SetEngine(string line) { lock (gate) { engine = line ?? ""; version++; } }

        public void AddFrame(FrameInfo f)
        {
            lock (gate)
            {
                version++;
                if (f.Frame <= 1 || pass == 0) { frames.Clear(); bytes = 0; pass++; stage = ""; }  // what ran before is over
                frames.Add(f);
                if (f.Bytes > 0) bytes += f.Bytes;
            }
        }

        public void AddLog(string line)
        {
            lock (gate)
            {
                log.Enqueue(line ?? "");
                logSeen++; version++;
                while (log.Count > MaxLogLines) log.Dequeue();
            }
        }

        public View Snapshot()
        {
            lock (gate)
            {
                int n = frames.Count;
                double seconds = fps > 0 ? n / fps : 0;
                return new View
                {
                    Name = name, Stage = stage, Engine = engine, Pass = pass, Total = total,
                    Elapsed = clock.Elapsed, Running = clock.IsRunning,
                    Frames = frames.ToArray(), Bytes = bytes,
                    Kbps = seconds > 0 ? bytes * 8 / seconds / 1000 : 0,
                    ProjectedBytes = total > 0 && n > 0 ? bytes * total / n : -1,
                    Log = log.ToArray(), LogLinesSeen = logSeen, Profile = profile, RunId = run, Version = version,
                };
            }
        }
    }
}
