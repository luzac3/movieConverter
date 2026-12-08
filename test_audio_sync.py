import io
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

import audio_sync
import changer

try:
    import numpy as np
    from scipy import ndimage, signal
except ImportError:
    np = ndimage = signal = None


class RangeTests(unittest.TestCase):
    def test_empty_range_is_whole_video(self):
        self.assertEqual(audio_sync.parse_analysis_range('', ''), (0, None))

    def test_default_start_is_whole_video(self):
        self.assertEqual(audio_sync.parse_analysis_range('00:00:00', ''), (0, None))

    def test_range_supports_start_and_fractional_minutes(self):
        self.assertEqual(audio_sync.parse_analysis_range(' 01:02:03 ', ' 1.5 '), (3723, 90))
        self.assertEqual(audio_sync.parse_analysis_range('', '2'), (0, 120))
        self.assertEqual(audio_sync.parse_analysis_range('00:00:10', ''), (10, None))

    def test_invalid_ranges(self):
        for start, minutes in [('1:00', ''), ('00:60:00', ''), ('00:00:60', ''),
                               ('-1:00:00', ''), ('', '0'), ('', '-1'), ('', 'nan'),
                               ('', 'inf'), ('', 'abc')]:
            with self.subTest(start=start, minutes=minutes), self.assertRaises(audio_sync.SyncError):
                audio_sync.parse_analysis_range(start, minutes)

    def test_partial_reads_are_combined(self):
        stream = Mock()
        stream.read.side_effect = [b'ab', b'c', b'd']
        self.assertEqual(audio_sync.read_frame(stream, 4), b'abcd')


@unittest.skipIf(signal is None, 'SciPy is not installed')
class OffsetTests(unittest.TestCase):
    def setUp(self):
        self.dependencies = patch.object(audio_sync, 'load_dependencies',
                                         return_value=(None, None, np, ndimage, signal))
        self.dependencies.start()
        self.addCleanup(self.dependencies.stop)
        rng = np.random.default_rng(42)
        self.mouth = ndimage.gaussian_filter1d(rng.random(25 * 80), 1.8) * 2

    def shifted(self, frames):
        audio = np.zeros_like(self.mouth)
        if frames > 0:
            audio[frames:] = self.mouth[:-frames]
        elif frames < 0:
            audio[:frames] = self.mouth[-frames:]
        else:
            audio[:] = self.mouth
        return audio

    def test_audio_late_is_corrected_by_advancing(self):
        result = audio_sync.estimate_offset(self.mouth, self.shifted(10))
        self.assertEqual(result.correction_ms, -400)
        self.assertGreaterEqual(result.windows, 2)

    def test_audio_early_is_corrected_by_delaying(self):
        self.assertEqual(audio_sync.estimate_offset(self.mouth, self.shifted(-15)).correction_ms, 600)

    def test_zero_offset(self):
        self.assertEqual(audio_sync.estimate_offset(self.mouth, self.mouth).correction_ms, 0)

    def test_missing_faces_do_not_generate_correlation(self):
        with self.assertRaises(audio_sync.SyncError):
            audio_sync.estimate_offset(np.full(2000, np.nan), self.mouth)

    def test_silence_and_static_mouth_are_rejected(self):
        for mouth, audio in [(self.mouth, np.zeros(2000)), (np.ones(2000), self.mouth)]:
            with self.subTest(), self.assertRaises(audio_sync.SyncError):
                audio_sync.estimate_offset(mouth, audio)

    def test_uncorrelated_signals_are_rejected(self):
        other = ndimage.gaussian_filter1d(np.random.default_rng(100).random(2000), 1.8)
        with self.assertRaises(audio_sync.SyncError):
            audio_sync.estimate_offset(self.mouth, other)

    def test_periodic_signal_is_ambiguous(self):
        periodic = np.sin(np.arange(2000) * 2 * np.pi / 25)
        with self.assertRaises(audio_sync.SyncError):
            audio_sync.estimate_offset(periodic, periodic)

    def test_limit_peak_and_short_range_are_rejected(self):
        for mouth, audio in [(self.mouth, self.shifted(75)), (self.mouth[:200], self.mouth[:200])]:
            with self.subTest(), self.assertRaises(audio_sync.SyncError):
                audio_sync.estimate_offset(mouth, audio)

    def test_conflicting_windows_are_rejected(self):
        audio = self.shifted(10)
        audio[1000:] = self.shifted(-15)[1000:]
        with self.assertRaises(audio_sync.SyncError):
            audio_sync.estimate_offset(self.mouth, audio)

    def test_small_gaps_are_tolerated(self):
        mouth = self.mouth.copy()
        mouth[100:120] = np.nan
        mouth[900:915] = np.nan
        result = audio_sync.estimate_offset(mouth, self.shifted(10))
        self.assertEqual(result.correction_ms, -400)

    def test_mouth_measurement_requires_one_clear_face(self):
        def face(scale):
            points = [Mock(x=.5, y=.5) for _ in range(478)]
            points[33], points[263] = Mock(x=.5 - scale, y=.5), Mock(x=.5 + scale, y=.5)
            points[78], points[308] = Mock(x=.45, y=.6), Mock(x=.55, y=.6)
            points[13], points[14] = Mock(x=.5, y=.59), Mock(x=.5, y=.61)
            return points
        value, tracking = audio_sync.mouth_measurement([face(.1)], 960, 540, np)
        self.assertGreater(value, 0)
        self.assertIsNotNone(tracking)
        self.assertTrue(np.isnan(audio_sync.mouth_measurement([face(.1), face(.1)], 960, 540, np)[0]))
        self.assertTrue(np.isnan(audio_sync.mouth_measurement([], 960, 540, np)[0]))


class SaveTests(unittest.TestCase):
    def test_positive_delay_covers_every_channel(self):
        filters = audio_sync.correction_filter(120, 10)
        self.assertIn('adelay=120:all=1', filters)
        self.assertNotIn('asetpts', filters)

    def test_negative_delay_trims_and_pads(self):
        self.assertIn('atrim=start=0.400,asetpts=PTS-STARTPTS,apad,atrim=duration=10.000000',
                      audio_sync.correction_filter(-400, 10))

    def test_zero_offset_and_invalid_settings(self):
        filters = audio_sync.correction_filter(0, 10)
        self.assertNotIn('adelay', filters)
        self.assertIn('apad', filters)
        for offset, duration in [(3001, 10), (-3001, 10), (float('nan'), 10),
                                 (float('inf'), 10), (float('-inf'), 10),
                                 (0, 0), (0, float('nan')), (0, float('inf'))]:
            with self.subTest(), self.assertRaises(audio_sync.SyncError):
                audio_sync.correction_filter(offset, duration)

    def test_output_is_unique_and_input_is_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.mp4'
            source.write_bytes(b'original')
            def write_output(command):
                Path(command[-1]).write_bytes(b'corrected')
            with patch.object(audio_sync, 'run_ffmpeg', side_effect=write_output) as run:
                first = Path(audio_sync.save_corrected(source, directory, -400, 20))
                second = Path(audio_sync.save_corrected(source, directory, 400, 20))
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), b'corrected')
            self.assertEqual(source.read_bytes(), b'original')
            command = run.call_args.args[0]
            self.assertEqual(command[command.index('-c') + 1], 'copy')
            self.assertIn('0:a', command)
            self.assertIn('0:s?', command)
            self.assertEqual(command[command.index('-filter:a') + 1], audio_sync.correction_filter(400, 20))
            self.assertEqual(len(list((Path(directory) / 'editMovie').iterdir())), 2)

    def test_failed_output_leaves_no_files(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(audio_sync, 'run_ffmpeg', side_effect=audio_sync.SyncError('failed')):
                with self.assertRaises(audio_sync.SyncError):
                    audio_sync.save_corrected('source.mp4', directory, 400, 20)
            self.assertEqual(list((Path(directory) / 'editMovie').iterdir()), [])

    def test_ffmpeg_failure_contains_stderr(self):
        def fail(command, stdout, stderr):
            stderr.write(b'decode failed')
            return Mock(returncode=1)
        with patch.object(audio_sync.subprocess, 'run', side_effect=fail):
            with self.assertRaisesRegex(audio_sync.SyncError, 'decode failed'):
                audio_sync.run_ffmpeg(['ffmpeg'])


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        self.dependencies = patch.object(audio_sync, 'load_dependencies', return_value=(None,) * 5).start()
        self.probe = patch.object(audio_sync, 'probe_media', return_value=(100, 0)).start()
        self.model = patch.object(audio_sync, 'ensure_model', return_value=Path('model.task')).start()
        self.audio = patch.object(audio_sync, 'audio_envelope', return_value=[1]).start()
        self.visual = patch.object(audio_sync, 'visual_envelope', return_value=[2]).start()
        self.estimate = patch.object(audio_sync, 'estimate_offset',
                                     return_value=audio_sync.SyncResult(-400, .8, 3)).start()
        self.save = patch.object(audio_sync, 'save_corrected', return_value='result.mkv').start()

    def test_analysis_only_returns_correction_without_saving(self):
        result = audio_sync.analyze_sync('source.mp4', 30, 200)
        self.assertEqual(result, audio_sync.SyncResult(-400, .8, 3))
        self.assertEqual(self.audio.call_args.args[1:3], (30, 70))
        self.save.assert_not_called()

    def test_analysis_range_does_not_trim_output(self):
        result, destination = audio_sync.analyze_and_correct('source.mp4', 'output', 30, 200)
        self.assertEqual(self.audio.call_args.args[1:3], (30, 70))
        self.assertEqual(self.visual.call_args.args[2:4], (30, 70))
        self.save.assert_called_once_with('source.mp4', 'output', -400, 100)
        self.assertEqual(destination, 'result.mkv')

    def test_default_analyzes_everything(self):
        audio_sync.analyze_and_correct('source.mp4', 'output')
        self.assertEqual(self.audio.call_args.args[1:3], (0, 100))

    def test_unreliable_estimate_never_saves(self):
        self.estimate.side_effect = audio_sync.SyncError('ambiguous')
        with self.assertRaises(audio_sync.SyncError):
            audio_sync.analyze_and_correct('source.mp4', 'output')
        self.save.assert_not_called()

    def test_empty_or_invalid_range_never_decodes(self):
        for start, duration in [(95, None), (100, None), (110, None), (-1, 20), (0, float('inf'))]:
            with self.subTest(), self.assertRaises(audio_sync.SyncError):
                audio_sync.analyze_and_correct('source.mp4', 'output', start, duration)
        self.audio.assert_not_called()


class ModelTests(unittest.TestCase):
    def test_existing_model_is_reused_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model.task'
            model.write_bytes(b'model')
            with patch.object(audio_sync.urllib.request, 'urlopen') as download:
                self.assertEqual(audio_sync.ensure_model(model), model)
            download.assert_not_called()

    def test_download_is_atomic_and_failure_is_cleaned(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / 'model.task'
            response = Mock()
            response.__enter__ = Mock(return_value=io.BytesIO(b'incomplete'))
            response.__exit__ = Mock(return_value=False)
            with patch.object(audio_sync.urllib.request, 'urlopen', return_value=response):
                with self.assertRaises(audio_sync.SyncError):
                    audio_sync.ensure_model(model)
            self.assertEqual(list(Path(directory).iterdir()), [])


class GuiSyncTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.source = self.directory / 'source.mp4'
        self.source.write_bytes(b'original')
        self.output = self.directory / 'editMovie'
        self.conversion = dict(in_file=str(self.source), delay='999', start='00:00:10',
                               end='00:00:30', mode='cq', qp='24', vbr_avg='', vbr_max='',
                               crop=(.25, .25, .5, .5, '16:9'))
        self.button, self.status = Mock(), Mock()
        self.delay = Mock()
        patch.multiple(changer, create=True, sync_running=False, delay_var=self.delay,
                       convert_button=self.button, sync_status_var=self.status).start()
        self.messages = patch.object(changer, 'messagebox').start()
        self.worker = patch.object(changer.threading, 'Thread').start()
        self.analyze = patch.object(changer.audio_sync, 'analyze_sync',
                                    return_value=audio_sync.SyncResult(-400, .8, 3)).start()
        self.convert = patch.object(changer, 'convert_video').start()
        self.parent = Mock()

    def start(self, start=20, duration=90):
        changer.start_audio_sync(self.parent, self.conversion, str(self.output), start, duration)

    def run_worker(self):
        kwargs = self.worker.call_args.kwargs
        kwargs['target'](*kwargs.get('args', ()))

    def poll(self):
        self.parent.after.call_args.args[1]()

    def test_worker_captures_range_and_result_is_reported_on_main_thread(self):
        self.start()
        self.run_worker()
        self.assertEqual(self.analyze.call_args.args, (str(self.source), 20, 90))
        self.convert.assert_not_called()
        self.delay.set.assert_not_called()
        self.poll()
        self.delay.set.assert_called_once_with('-400')
        self.assertTrue(changer.sync_running)
        self.run_worker()
        settings = self.convert.call_args.kwargs
        self.assertEqual(settings['sync_correction'], -400)
        self.assertEqual(settings['delay'], '-400')
        self.assertEqual(settings['crop'], self.conversion['crop'])
        self.assertEqual(settings['start'], '00:00:10')
        self.assertEqual(settings['end'], '00:00:30')
        self.assertEqual(Path(settings['out_file']).suffix, '.mp4')
        self.poll()
        self.messages.showinfo.assert_called_once()
        self.assertIn(settings['out_file'], self.messages.showinfo.call_args.args[1])
        self.assertEqual(self.source.read_bytes(), b'original')
        self.assertFalse(changer.sync_running)
        self.button.config.assert_called_with(state='normal')

    def test_worker_failure_is_reported_and_button_restored(self):
        self.analyze.side_effect = audio_sync.SyncError('ambiguous')
        self.start()
        self.run_worker()
        self.poll()
        self.messages.showerror.assert_called_once_with('解析・変換エラー', 'ambiguous')
        self.convert.assert_not_called()
        self.delay.set.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse(changer.sync_running)
        self.button.config.assert_called_with(state='normal')

    def test_default_range_is_passed_to_worker(self):
        self.start(0, None)
        self.run_worker()
        self.assertEqual(self.analyze.call_args.args, (str(self.source), 0, None))

    def test_reentry_does_not_start_second_worker(self):
        self.start()
        self.start()
        self.worker.assert_called_once()

    def test_conversion_failure_cleans_partial_output(self):
        self.convert.side_effect = RuntimeError('encode failed')
        self.start()
        self.run_worker()
        self.poll()
        self.run_worker()
        self.poll()
        self.assertEqual(list(self.output.iterdir()), [])
        self.messages.showerror.assert_called_once_with('解析・変換エラー', 'encode failed')
        self.messages.showinfo.assert_not_called()
        self.assertFalse(changer.sync_running)

    def test_repeated_conversion_has_unique_output(self):
        destinations = []
        for _ in range(2):
            self.start()
            self.run_worker()
            self.poll()
            self.run_worker()
            destinations.append(self.convert.call_args.kwargs['out_file'])
            self.poll()
        self.assertNotEqual(*destinations)

    def test_settings_are_snapshotted(self):
        self.start()
        self.conversion['in_file'] = 'another.mp4'
        self.conversion['qp'] = '63'
        self.run_worker()
        self.poll()
        self.run_worker()
        self.assertEqual(self.convert.call_args.kwargs['in_file'], str(self.source))
        self.assertEqual(self.convert.call_args.kwargs['qp'], '24')


@unittest.skipIf(signal is None or not shutil.which('ffmpeg') or not shutil.which('ffprobe'),
                 'SciPy and FFmpeg are required')
class FFmpegIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name)
        cls.source = cls.directory / 'source.mkv'
        wav_path = cls.directory / 'source.wav'
        rate = 16000
        t = np.arange(rate * 12) / rate
        stereo = np.column_stack([
            np.sin(2 * np.pi * 600 * t) * np.exp(-((t - 1.0) / .025) ** 2),
            np.sin(2 * np.pi * 900 * t) * np.exp(-((t - 1.3) / .025) ** 2),
        ])
        with wave.open(str(wav_path), 'wb') as target:
            target.setparams((2, 2, rate, 0, 'NONE', 'not compressed'))
            target.writeframes((stereo * 25000).astype('<i2').tobytes())
        audio_sync.run_ffmpeg([
            'ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 'lavfi', '-i',
            'color=c=black:s=160x90:r=25:d=12', '-i', str(wav_path),
            '-map', '0:v', '-map', '1:a', '-map', '1:a',
            '-c:v', 'mpeg4', '-c:a', 'pcm_s16le', str(cls.source),
        ])

    def test_real_correction_moves_both_channels_and_both_tracks(self):
        def video_hash(path):
            return subprocess.run([
                'ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0',
                '-c:v', 'copy', '-f', 'hash', '-hash', 'sha256', 'pipe:1',
            ], check=True, capture_output=True).stdout

        original_hash = video_hash(self.source)
        for correction in (-400, 400):
            with self.subTest(correction=correction):
                destination = audio_sync.save_corrected(self.source, self.directory, correction, 12)
                self.assertEqual(video_hash(destination), original_hash)
                metadata = audio_sync.ffmpeg.probe(destination)
                self.assertEqual(len([s for s in metadata['streams'] if s['codec_type'] == 'audio']), 2)
                self.assertEqual(next(s for s in metadata['streams'] if s['codec_type'] == 'video')['codec_name'], 'mpeg4')
                for track in range(2):
                    decoded = subprocess.run([
                        'ffmpeg', '-v', 'error', '-i', destination, '-map', f'0:a:{track}',
                        '-ar', '16000', '-f', 'f32le', 'pipe:1',
                    ], check=True, capture_output=True).stdout
                    samples = np.frombuffer(decoded, dtype='<f4').reshape(-1, 2)
                    for channel, original_peak in enumerate((1.0, 1.3)):
                        power = samples[:, channel] ** 2
                        centroid = np.dot(np.arange(len(power)) / 16000, power) / power.sum()
                        self.assertAlmostEqual(centroid, original_peak + correction / 1000, delta=.04)

    def test_real_audio_range_is_respected(self):
        with tempfile.TemporaryDirectory() as directory:
            envelope = audio_sync.audio_envelope(self.source, 1, 2, directory, np, signal)
        self.assertEqual(len(envelope), 50)

    def test_normal_conversion_applies_ai_correction_and_cut(self):
        original_output = changer.ffmpeg.output

        def cpu_output(*streams, **options):
            options['vcodec'] = 'mpeg4'
            for name in ('rc', 'cq', 'qp', 'b:v', 'maxrate', 'preset'):
                options.pop(name, None)
            return original_output(*streams, **options)

        with patch.object(changer.ffmpeg, 'output', side_effect=cpu_output):
            for correction in (-400, 0, 400):
                destination = self.directory / f'converted_{correction}.mp4'
                changer.convert_video(str(self.source), str(destination), '999', '00:00:00.200',
                                      '00:00:03.200', 'cq', '24', '', '', sync_correction=correction)
                for track in range(2):
                    decoded = subprocess.run([
                        'ffmpeg', '-v', 'error', '-i', str(destination), '-map', f'0:a:{track}',
                        '-ar', '16000', '-f', 'f32le', 'pipe:1',
                    ], check=True, capture_output=True).stdout
                    samples = np.frombuffer(decoded, dtype='<f4').reshape(-1, 2)
                    self.assertAlmostEqual(len(samples) / 16000, 3, delta=.15)
                    for channel, original_peak in enumerate((1.0, 1.3)):
                        power = samples[:, channel] ** 2
                        centroid = np.dot(np.arange(len(power)) / 16000, power) / power.sum()
                        self.assertAlmostEqual(centroid, original_peak - .2 + correction / 1000, delta=.05)

    @unittest.skipUnless(audio_sync.MODEL_PATH.is_file(), 'Face model has not been downloaded')
    def test_real_face_detector_rejects_blank_video_without_output(self):
        with tempfile.TemporaryDirectory() as output:
            with self.assertRaisesRegex(audio_sync.SyncError, '検出できません'):
                audio_sync.analyze_and_correct(self.source, output, start=1, duration=10)
            self.assertEqual(list(Path(output).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
