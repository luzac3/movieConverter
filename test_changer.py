import unittest
from unittest.mock import Mock, patch

import ffmpeg

import changer


class RateControlTests(unittest.TestCase):
    def test_cq_uses_unconstrained_quality_target(self):
        self.assertEqual(
            changer.get_rate_control_options('cq', '24', '2000k', '4000k'),
            {'rc': 'vbr', 'cq': 24, 'b:v': 0},
        )

    def test_qp_uses_constant_quantization(self):
        self.assertEqual(
            changer.get_rate_control_options('qp', '24', '', ''),
            {'rc': 'constqp', 'qp': 24},
        )

    def test_vbr_preserves_bitrate_settings(self):
        self.assertEqual(
            changer.get_rate_control_options('vbr', '', '2000k', '4000k'),
            {'rc': 'vbr', 'b:v': '2000k', 'maxrate': '4000k'},
        )

    def test_quality_boundaries(self):
        for mode, values in (('cq', ('1', '63')), ('qp', ('0', '63'))):
            for value in values:
                with self.subTest(mode=mode, value=value):
                    options = changer.get_rate_control_options(mode, value, '', '')
                    self.assertEqual(options[mode], int(value))

    def test_invalid_quality_is_rejected(self):
        for mode in ('cq', 'qp'):
            for value in ('', '-1', '64', '24.5', 'abc', None):
                with self.subTest(mode=mode, value=value):
                    with self.assertRaises(ValueError):
                        changer.get_rate_control_options(mode, value, '', '')
        with self.assertRaises(ValueError):
            changer.get_rate_control_options('cq', '0', '', '')

    def test_vbr_requires_both_bitrates(self):
        for average, maximum in (('', ''), ('2000k', ''), ('', '4000k')):
            with self.subTest(average=average, maximum=maximum):
                with self.assertRaises(ValueError):
                    changer.get_rate_control_options('vbr', '', average, maximum)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            changer.get_rate_control_options('unknown', '24', '', '')


class ConversionTests(unittest.TestCase):
    def compile_conversion(self, mode, audio_streams=()):
        with patch.object(changer, 'get_audio_streams', return_value=audio_streams):
            with patch.object(changer.ffmpeg, 'run') as run:
                changer.convert_video(
                    'input.mp4', 'output.mp4', '120', '00:00:10', '00:00:30',
                    mode, '24', '2000k', '4000k',
                )
        return ffmpeg.compile(run.call_args.args[0])

    def test_cq_command_has_no_fixed_qp_or_bitrate_cap(self):
        args = self.compile_conversion('cq')
        for option, value in (('-rc', 'vbr'), ('-cq', '24'), ('-b:v', '0')):
            self.assertEqual(args[args.index(option) + 1], value)
        self.assertNotIn('-qp', args)
        self.assertNotIn('-maxrate', args)
        self.assertEqual(args[args.index('-vcodec') + 1], 'av1_nvenc')
        self.assertEqual(args[args.index('-preset') + 1], 'p7')

    def test_existing_modes_compile_without_cq(self):
        for mode, options in (
            ('qp', {'-rc': 'constqp', '-qp': '24'}),
            ('vbr', {'-rc': 'vbr', '-b:v': '2000k', '-maxrate': '4000k'}),
        ):
            with self.subTest(mode=mode):
                args = self.compile_conversion(mode)
                for option, value in options.items():
                    self.assertEqual(args[args.index(option) + 1], value)
                self.assertNotIn('-cq', args)

    def test_audio_and_trimming_are_preserved(self):
        args = self.compile_conversion('cq', audio_streams=[1, 2])
        self.assertEqual(args[args.index('-ss') + 1], '00:00:10')
        self.assertEqual(args[args.index('-to') + 1], '00:00:30')
        self.assertEqual(args[args.index('-vf') + 1], 'bwdif=mode=0')
        self.assertEqual(args[args.index('-acodec') + 1], 'aac')
        filters = args[args.index('-filter_complex') + 1]
        self.assertEqual(filters.count('loudnorm='), 2)
        self.assertEqual(filters.count('adelay='), 1)
        self.assertIn('[0:a:0]adelay=delays=120', filters)
        self.assertIn('[0:a:1]loudnorm=', filters)

    def test_invalid_quality_is_rejected_before_probe(self):
        with patch.object(changer, 'get_audio_streams') as probe:
            with self.assertRaises(ValueError):
                changer.convert_video(
                    'input.mp4', 'output.mp4', '', '', '', 'cq', '0', '', '',
                )
        probe.assert_not_called()


class EncodingModeTests(unittest.TestCase):
    def test_quality_and_bitrate_field_states(self):
        for mode in ('cq', 'qp', 'vbr'):
            with self.subTest(mode=mode):
                mode_var = Mock()
                mode_var.get.return_value = mode
                quality, average, maximum = Mock(), Mock(), Mock()
                with patch.multiple(
                    changer, create=True, encoding_mode_var=mode_var,
                    qp_entry=quality, vbr_avg_entry=average, vbr_max_entry=maximum,
                ):
                    changer.update_encoding_mode()
                quality.config.assert_called_once_with(
                    state='disabled' if mode == 'vbr' else 'normal',
                )
                for entry in (average, maximum):
                    entry.config.assert_called_once_with(
                        state='normal' if mode == 'vbr' else 'disabled',
                    )


if __name__ == '__main__':
    unittest.main()
