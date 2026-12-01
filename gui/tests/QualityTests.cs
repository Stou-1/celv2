using System;
using System.IO;
using CelV2.Runner;
using CelV2.Settings;

namespace CelV2.Tests
{
    public static class QualityTests
    {
        public static readonly (string name, Action run)[] All =
        {
            ("quality_probe_finds_the_size_cap", FindsSizeCap),
            ("quality_probe_keeps_a_small_enough_qindex", KeepsStart),
            ("quality_probe_kbps_leaves_out_sample_starts", KbpsWithoutStarts),
            ("quality_probe_kbps_leaves_out_short_sample_starts", KbpsWithoutShortStarts),
            ("probe_reads_video_bit_rate", ReadsBitRate),
            ("keep_under_source_defaults_on", DefaultsOn),
            ("quality_probe_appends_samples_without_their_headers", AppendsSamples),
            ("quality_probe_skips_an_empty_sample", SkipsEmptySample),
            ("quality_probe_counts_sample_frames", CountsSampleFrames),
        };

        // A temp path of its own (GUID-named, as RunnerTests' WithTemp), so runs side by side never share a file.
        static string TempPath(string name)
        {
            return Path.Combine(Path.GetTempPath(), "celv2qt_" + Guid.NewGuid().ToString("N") + "_" + name);
        }

        static string WriteSample(string name, string text)
        {
            string p = TempPath(name);
            File.WriteAllBytes(p, System.Text.Encoding.ASCII.GetBytes(text));
            return p;
        }

        // The first sample whole, the next one's header line left out.
        static void AppendsSamples()
        {
            string a = WriteSample("celv2_sample_a.y4m", "YUV4MPEG2 W2 H2\nFRAME\nabcdef");
            string b = WriteSample("celv2_sample_b.y4m", "YUV4MPEG2 W2 H2\nFRAME\nghijkl");
            try
            {
                var o = new MemoryStream();
                Check.Equal(1, QualityProbe.AppendSample(o, a, true), "first appended, 1 frame");
                Check.Equal(1, QualityProbe.AppendSample(o, b, false), "second appended, 1 frame");
                Check.Equal("YUV4MPEG2 W2 H2\nFRAME\nabcdefFRAME\nghijkl", System.Text.Encoding.ASCII.GetString(o.ToArray()), "samples");
            }
            finally { File.Delete(a); File.Delete(b); }
        }

        // An empty file, a header alone, or no line end (a sample past the video's end): nothing written, not even the
        // header, so samples.y4m takes its header line from the first sample with frames.
        static void SkipsEmptySample()
        {
            foreach (var text in new[] { "", "YUV4MPEG2 W2 H2\n", "YUV4MPEG2 W2 H2" })
                foreach (bool first in new[] { true, false })
                {
                    string p = WriteSample("celv2_sample_empty.y4m", text);
                    try
                    {
                        var o = new MemoryStream();
                        Check.Equal(0, QualityProbe.AppendSample(o, p, first), "skipped: \"" + text + "\" first " + first);
                        Check.Equal(0L, o.Length, "nothing written: \"" + text + "\" first " + first);
                    }
                    finally { File.Delete(p); }
                }
        }

        // A bitrate halving every 20 qindex from 20000 kbps at 45: 1000 kbps is first met at
        // 45 + 20 * log2(20) = 131.4, so 132; the search lands within 2 of it in at most 7 trials.
        static void FindsSizeCap()
        {
            int trials = 0;
            Func<int, double> kbps = qi => { trials++; return 20000 * Math.Pow(2, -(qi - 45) / 20.0); };
            int q = QualityProbe.Choose(45, 1000, kbps);
            Check.That(trials <= 7, "trials: " + trials);
            Check.That(kbps(q) <= 1000, "chosen qindex is within the cap: " + q);
            Check.That(q >= 132 && q <= 134, "chosen qindex near the cap: " + q);
        }

        static void KeepsStart()
        {
            Check.Equal(150, QualityProbe.Choose(150, 1000, q => 900), "already under the cap");
            Check.Equal(255, QualityProbe.Choose(45, 10, q => 1000), "never under the cap: the coarsest");
        }

        // The frame count from the header's size and depth: 8-bit 2x2 is 6 bytes a picture, 10-bit 4x2 is 24.
        static void CountsSampleFrames()
        {
            string a = WriteSample("celv2_sample_8.y4m", "YUV4MPEG2 W2 H2 F30:1 C420jpeg\nFRAME\nabcdefFRAME\nghijklFRAME\nmnopqr");
            string b = WriteSample("celv2_sample_10.y4m", "YUV4MPEG2 W4 H2 F30:1 C420p10 XYSCSS=420P10\nFRAME\n" + new string('x', 24) + "FRAME\n" + new string('y', 24));
            try
            {
                Check.Equal(3, QualityProbe.AppendSample(new MemoryStream(), a, true), "8-bit frames");
                Check.Equal(2, QualityProbe.AppendSample(new MemoryStream(), b, true), "10-bit frames");
            }
            finally { File.Delete(a); File.Delete(b); }
        }

        // An IVF of these frame sizes (header and frame headers zeroed) at 30 fps; its kbps leaving out the samples' starts.
        static double Kbps(int[] sizes, int[] counts)
        {
            string path = TempPath("celv2_quality_test.ivf");
            using (var w = new BinaryWriter(File.Create(path)))
            {
                w.Write(new byte[32]);
                foreach (int size in sizes)
                {
                    w.Write((uint)size);
                    w.Write(0UL);
                    w.Write(new byte[size]);
                }
            }
            try { return QualityProbe.KbpsWithoutSampleStarts(path, counts, 30, 1); }
            finally { File.Delete(path); }
        }

        // 100 bytes a frame left in, frames of them: frames * 8 * 100 bits over frames / 30 seconds.
        static void CheckKbps(double k, int frames, string what)
        {
            Check.That(Math.Abs(k - frames * 100 * 8 / 1000.0 / (frames / 30.0)) < 1e-9, what + ": kbps " + k);
        }

        // Samples of 3 frames: sizes 1000 (keyframe), 100, 100, ... at 30 fps: the starts at 0, 3 (and 6) left out.
        static void KbpsWithoutStarts()
        {
            CheckKbps(Kbps(new[] { 1000, 100, 100, 1000, 100, 100 }, new[] { 3, 3 }), 4, "two samples of 3");
            CheckKbps(Kbps(new[] { 1000, 100, 100, 1000, 100, 100, 1000, 100, 100 }, new[] { 3, 3, 3 }), 6, "three samples of 3");
        }

        // A clip shorter than about 2n frames: samples of n, fewer, and fewer still (5, 3, 2). The starts at 0, 5 and 8 are
        // left out, not every 5th frame (which kept frame 8's keyframe and left out none of the others).
        static void KbpsWithoutShortStarts()
        {
            CheckKbps(Kbps(new[] { 1000, 100, 100, 100, 100, 1000, 100, 100, 1000, 100 }, new[] { 5, 3, 2 }), 7, "samples of 5, 3, 2");
            CheckKbps(Kbps(new[] { 1000, 100, 100, 1000, 100, 1000 }, new[] { 3, 2, 1 }), 3, "samples of 3, 2, 1");
        }

        static void ReadsBitRate()
        {
            const string stream = "{\"streams\":[{\"index\":0,\"codec_type\":\"video\",\"width\":1920,\"height\":1080,\"r_frame_rate\":\"30/1\",\"avg_frame_rate\":\"30/1\",\"pix_fmt\":\"yuv420p\",\"bit_rate\":\"1145276\"}],\"format\":{\"duration\":\"10\",\"bit_rate\":\"1300000\"}}";
            Check.Equal(1145276L, ProbeParser.Parse(stream).VideoBitRate, "stream bit_rate");
            const string mkv = "{\"streams\":[{\"index\":0,\"codec_type\":\"video\",\"width\":1920,\"height\":1080,\"r_frame_rate\":\"30/1\",\"avg_frame_rate\":\"30/1\",\"pix_fmt\":\"yuv420p\"},{\"index\":1,\"codec_type\":\"audio\",\"codec_name\":\"aac\",\"bit_rate\":\"128000\"}],\"format\":{\"duration\":\"10\",\"bit_rate\":\"1300000\"}}";
            Check.Equal(1172000L, ProbeParser.Parse(mkv).VideoBitRate, "container less audio");
            const string none = "{\"streams\":[{\"index\":0,\"codec_type\":\"video\",\"width\":64,\"height\":48,\"r_frame_rate\":\"30/1\",\"avg_frame_rate\":\"30/1\",\"pix_fmt\":\"yuv420p\"}],\"format\":{\"duration\":\"1\"}}";
            Check.Equal(0L, ProbeParser.Parse(none).VideoBitRate, "unknown");
        }

        static void DefaultsOn()
        {
            Check.That(new EncodeSettings().KeepUnderSource, "default on");
            foreach (var p in PresetStore.BuiltIn) Check.That(p.Settings.KeepUnderSource, "preset " + p.Name);
        }
    }
}
