import os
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

    def test_ai_correction_replaces_manual_delay_for_every_audio(self):
        for correction in (-400, 0, 400):
            with self.subTest(correction=correction):
                with patch.object(changer, 'get_audio_streams', return_value=[1, 2]):
                    with patch.object(changer.ffmpeg, 'run') as run:
                        changer.convert_video('input.mp4', 'output.mp4', '999', '00:00:10',
                                              '00:00:30', 'cq', '24', '', '',
                                              sync_correction=correction)
                args = ffmpeg.compile(run.call_args.args[0])
                filters = args[args.index('-filter_complex') + 1]
                self.assertIn('-shortest', args)
                self.assertEqual(filters.count('apad'), 2)
                self.assertEqual(filters.count('loudnorm='), 2)
                self.assertNotIn('999', filters)
                self.assertEqual(args[args.index('-ss') + 1], '00:00:10')
                self.assertEqual(args[args.index('-vcodec') + 1], 'av1_nvenc')
                if correction > 0:
                    self.assertEqual(filters.count('adelay=all=1:delays=400'), 2)
                elif correction < 0:
                    self.assertEqual(filters.count('atrim=start=0.4'), 2)
                    self.assertEqual(filters.count('asetpts=PTS-STARTPTS'), 2)
                else:
                    self.assertNotIn('adelay', filters)
                    self.assertNotIn('atrim', filters)

    def test_ffmpeg_failure_is_propagated(self):
        with patch.object(changer, 'get_audio_streams', return_value=[]):
            with patch.object(changer.ffmpeg, 'run', side_effect=ffmpeg.Error('ffmpeg', b'', b'failed')):
                with self.assertRaises(ffmpeg.Error):
                    changer.convert_video('input.mp4', 'output.mp4', '0', '', '', 'cq', '24', '', '')

    def test_invalid_ai_correction_is_rejected(self):
        for value in (float('nan'), 3001, -3001, '400'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                changer.convert_video('input.mp4', 'output.mp4', '0', '', '', 'cq', '24', '', '',
                                      sync_correction=value)


class CropOverlayTests(unittest.TestCase):
    def setUp(self):
        self.overlay = Mock()
        self.overlay.rect = (100, 200, 400, 225)
        self.overlay.ratio_name = '16:9'
        self.overlay.ratio = (16, 9)
        self.overlay.screen_width = 1920
        self.overlay.screen_height = 1080
        self.overlay.drag_origin = None

    def test_move_rectangle_has_nontransparent_fill(self):
        changer.CropOverlay.draw(self.overlay)
        rectangle = self.overlay.canvas.create_rectangle.call_args_list[0]
        self.assertEqual(rectangle.args, (103, 203, 497, 422))
        self.assertEqual(rectangle.kwargs['tags'], ('selection', 'move'))
        self.assertEqual(rectangle.kwargs['fill'], 'black')

    def test_resize_handle_is_drawn_above_move_area(self):
        changer.CropOverlay.draw(self.overlay)
        last_item = self.overlay.canvas.method_calls[-1]
        self.assertEqual(last_item[0], 'create_rectangle')
        self.assertEqual(last_item.args, (482, 407, 498, 423))
        self.assertEqual(last_item.kwargs['tags'], ('selection', 'resize'))

    def test_drag_from_center_moves_whole_rectangle(self):
        changer.CropOverlay.start_drag(
            self.overlay, Mock(x_root=300, y_root=312), False,
        )
        changer.CropOverlay.drag(self.overlay, Mock(x_root=350, y_root=342))
        self.assertEqual(self.overlay.rect, (150, 230, 400, 225))
        self.overlay.draw.assert_called_once()
        changer.CropOverlay.end_drag(self.overlay, Mock())
        self.assertIsNone(self.overlay.drag_origin)

    def test_resize_preserves_origin_and_aspect_ratio(self):
        changer.CropOverlay.start_drag(
            self.overlay, Mock(x_root=490, y_root=415), True,
        )
        changer.CropOverlay.drag(self.overlay, Mock(x_root=570, y_root=460))
        x, y, width, height = self.overlay.rect
        self.assertEqual((x, y), (100, 200))
        self.assertAlmostEqual(width, 480)
        self.assertAlmostEqual(height, 270)


class CropTests(unittest.TestCase):
    def test_frame_keeps_ratio_and_stays_on_screen(self):
        for ratio in changer.CROP_RATIOS.values():
            for x, y, width in ((-100, -200, 1), (2000, 1500, 10000), (100, 200, 400)):
                with self.subTest(ratio=ratio, x=x, y=y, width=width):
                    left, top, w, h = changer.fit_crop_rect(x, y, width, 1920, 1080, ratio)
                    self.assertGreaterEqual(left, 0)
                    self.assertGreaterEqual(top, 0)
                    self.assertLessEqual(left + w, 1920)
                    self.assertLessEqual(top + h, 1080)
                    self.assertAlmostEqual(w / h, ratio[0] / ratio[1])

    def test_filter_maps_screen_percentages_to_video_pixels(self):
        self.assertEqual(
            changer.get_crop_filter(1920, 1080, (.25, .25, .5, .5, '16:9')),
            'bwdif=mode=0,crop=960:540:480:270,scale=960:540,setsar=1',
        )

    def test_different_source_aspect_is_scaled_to_selected_ratio(self):
        self.assertEqual(
            changer.get_crop_filter(1440, 1080, (.25, .25, .5, .5, '16:9')),
            'bwdif=mode=0,crop=720:540:360:270,scale=704:396,setsar=1',
        )

    def test_output_is_even_and_has_exact_ratio(self):
        for name, (rw, rh) in changer.CROP_RATIOS.items():
            with self.subTest(ratio=name):
                filters = changer.get_crop_filter(1919, 1079, (0, 0, 1, 1, name))
                scale = filters.split('scale=')[1].split(',')[0]
                width, height = map(int, scale.split(':'))
                self.assertEqual(width % 2, 0)
                self.assertEqual(height % 2, 0)
                self.assertEqual(width * rh, height * rw)
                self.assertLessEqual(width, 1919)
                self.assertLessEqual(height, 1079)

    def test_invalid_or_tiny_selection_is_rejected(self):
        for selection in (
            (-.1, 0, .5, .5, '16:9'), (0, 0, 0, .5, '16:9'),
            (.8, 0, .5, .5, '16:9'), (0, 0, .5, .5, 'unknown'),
            (0, 0, .001, .001, '16:9'),
        ):
            with self.subTest(selection=selection):
                with self.assertRaises(ValueError):
                    changer.get_crop_filter(1920, 1080, selection)

    def test_rotated_video_uses_display_dimensions(self):
        probe = {'streams': [{'codec_type': 'video', 'width': 1920, 'height': 1080,
                              'side_data_list': [{'rotation': -90}]}]}
        with patch.object(changer.ffmpeg, 'probe', return_value=probe):
            filters = changer.get_video_crop_filter('input.mp4', (0, 0, 1, 1, '9:16'))
        self.assertEqual(filters, 'bwdif=mode=0,crop=1080:1920:0:0,scale=1080:1920,setsar=1')

    def test_missing_video_is_rejected(self):
        with patch.object(changer.ffmpeg, 'probe', return_value={'streams': []}):
            with self.assertRaises(ValueError):
                changer.get_video_crop_filter('audio.mp4', (0, 0, 1, 1, '1:1'))

    def test_crop_conversion_preserves_audio_and_encoding(self):
        probe = {'streams': [{'codec_type': 'video', 'width': 1920, 'height': 1080}]}
        with patch.object(changer.ffmpeg, 'probe', return_value=probe):
            with patch.object(changer, 'get_audio_streams', return_value=[1, 2]):
                with patch.object(changer.ffmpeg, 'run') as run:
                    changer.convert_video('input.mp4', 'output.mp4', '120', '', '',
                                          'cq', '24', '', '', crop=(.25, .25, .5, .5, '16:9'))
        args = ffmpeg.compile(run.call_args.args[0])
        self.assertEqual(args[args.index('-vf') + 1],
                         'bwdif=mode=0,crop=960:540:480:270,scale=960:540,setsar=1')
        self.assertEqual(args[args.index('-cq') + 1], '24')
        filters = args[args.index('-filter_complex') + 1]
        self.assertEqual(filters.count('loudnorm='), 2)
        self.assertEqual(filters.count('adelay='), 1)

    def test_confirm_normalizes_coordinates(self):
        overlay = Mock(rect=(480, 270, 960, 540), screen_width=1920,
                       screen_height=1080, ratio_name='16:9')
        changer.CropOverlay.confirm(overlay)
        self.assertEqual(overlay.result, (.25, .25, .5, .5, '16:9'))
        overlay.destroy.assert_called_once()

    def test_drag_move_is_clamped(self):
        overlay = Mock(drag_origin=(0, 0, (480, 270, 960, 540), False),
                       screen_width=1920, screen_height=1080, ratio=(16, 9))
        changer.CropOverlay.drag(overlay, Mock(x_root=3000, y_root=-2000))
        self.assertEqual(overlay.rect, (960, 0, 960, 540))

    def test_resize_preserves_origin_and_aspect(self):
        overlay = Mock(drag_origin=(0, 0, (480, 270, 960, 540), True),
                       screen_width=1920, screen_height=1080, ratio=(16, 9))
        changer.CropOverlay.drag(overlay, Mock(x_root=3000, y_root=2000))
        self.assertEqual(overlay.rect[:2], (480, 270))
        self.assertAlmostEqual(overlay.rect[2] / overlay.rect[3], 16 / 9)
        self.assertLessEqual(overlay.rect[1] + overlay.rect[3], 1080)

    def test_cancel_keeps_previous_selection(self):
        previous = (.25, .25, .5, .5, '16:9')
        ratio = Mock()
        ratio.get.return_value = '16:9'
        with patch.multiple(changer, create=True, crop_selection=previous, crop_ratio_var=ratio):
            with patch.object(changer, 'CropOverlay', return_value=Mock(result=None)):
                changer.select_crop(Mock())
            self.assertEqual(changer.crop_selection, previous)


class InputModeTests(unittest.TestCase):
    def setUp(self):
        values = {
            'input_file_var': 'source.mov', 'input_path_var': 'source_folder',
            'output_path_var': 'output', 'delay_var': '120',
            'start_var': '00:00:10', 'end_var': '00:00:30',
            'encoding_mode_var': 'cq', 'qp_var': '24',
            'vbr_avg_var': '2000k', 'vbr_max_var': '4000k',
            'crop_enabled_var': True,
            'sync_enabled_var': False, 'sync_start_var': '00:00:20', 'sync_minutes_var': '1.5',
        }
        self.variables = {name: Mock() for name in values}
        for name, value in values.items():
            self.variables[name].get.return_value = value
        self.notebook = Mock()
        self.notebook.select.return_value = 'file_tab'
        self.crop = (.25, .25, .5, .5, '16:9')
        self.addCleanup(patch.stopall)
        patch.multiple(changer, create=True, **self.variables,
                       input_notebook=self.notebook, file_tab='file_tab',
                       sync_running=False, convert_button=Mock(),
                       crop_selection=self.crop).start()
        self.convert = patch.object(changer, 'convert_video').start()
        self.messages = patch.object(changer, 'messagebox').start()
        self.makedirs = patch.object(changer.os, 'makedirs').start()
        self.walk = patch.object(changer.os, 'walk', return_value=[
            ('source_folder', [], ['movie.mov', 'notes.txt']),
            (os.path.join('source_folder', 'nested'), [], ['clip.mkv']),
        ]).start()
        self.copy = patch.object(changer.shutil, 'copy2').start()
        patch.object(changer.os.path, 'isfile', return_value=True).start()
        patch.object(changer.os.path, 'isdir', return_value=True).start()

    def test_file_conversion_applies_crop_and_cut_without_walking_folder(self):
        changer.process()
        self.convert.assert_called_once_with(
            'source.mov', os.path.join('output', 'editMovie', 'source.mp4'),
            '120', '00:00:10', '00:00:30', 'cq', '24', '2000k', '4000k', crop=self.crop,
        )
        self.walk.assert_not_called()
        self.copy.assert_not_called()
        self.messages.showerror.assert_not_called()
        self.messages.showinfo.assert_called_once()

    def test_ai_option_passes_snapshot_to_analysis_before_converting(self):
        self.variables['sync_enabled_var'].get.return_value = True
        with patch.object(changer, 'start_audio_sync') as analyze:
            changer.process()
        args = analyze.call_args.args
        self.assertEqual(args[1], dict(in_file='source.mov', delay='120', start='00:00:10',
                                      end='00:00:30', mode='cq', qp='24', vbr_avg='2000k',
                                      vbr_max='4000k', crop=self.crop))
        self.assertEqual(args[2:], (os.path.join('output', 'editMovie'), 20, 90))
        self.convert.assert_not_called()
        self.makedirs.assert_not_called()

    def test_ai_range_is_validated_only_when_enabled(self):
        self.variables['sync_enabled_var'].get.return_value = True
        self.variables['sync_start_var'].get.return_value = 'bad'
        with patch.object(changer, 'start_audio_sync') as analyze:
            changer.process()
        analyze.assert_not_called()
        self.convert.assert_not_called()
        self.messages.showerror.assert_called_once()

    def test_disabled_ai_ignores_invalid_analysis_range(self):
        self.variables['sync_start_var'].get.return_value = 'bad'
        with patch.object(changer, 'start_audio_sync') as analyze:
            changer.process()
        analyze.assert_not_called()
        self.convert.assert_called_once()

    def test_folder_mode_never_uses_ai(self):
        self.notebook.select.return_value = 'folder_tab'
        self.variables['sync_enabled_var'].get.return_value = True
        self.variables['sync_start_var'].get.return_value = 'bad'
        with patch.object(changer, 'start_audio_sync') as analyze:
            changer.process()
        analyze.assert_not_called()
        self.assertEqual(self.convert.call_count, 2)

    def test_process_does_not_reenter_during_ai_pipeline(self):
        changer.sync_running = True
        changer.process()
        self.convert.assert_not_called()

    def test_folder_conversion_ignores_file_edits_and_preserves_hierarchy(self):
        self.notebook.select.return_value = 'folder_tab'
        changer.crop_selection = None
        changer.process()
        self.assertEqual(self.convert.call_count, 2)
        for conversion in self.convert.call_args_list:
            self.assertEqual(conversion.args[3:5], ('', ''))
            self.assertEqual(conversion.kwargs, {'crop': None})
        self.assertEqual(self.convert.call_args.args[1],
                         os.path.join('output', 'editMovie', 'nested', 'clip.mp4'))
        self.copy.assert_called_once_with(
            os.path.join('source_folder', 'notes.txt'),
            os.path.join('output', 'editMovie', 'notes.txt'),
        )
        self.messages.showerror.assert_not_called()

    def test_missing_input_or_output_is_rejected(self):
        for tab, name in (('file_tab', 'input_file_var'), ('folder_tab', 'input_path_var'),
                          ('file_tab', 'output_path_var'), ('folder_tab', 'output_path_var')):
            with self.subTest(tab=tab, variable=name):
                self.notebook.select.return_value = tab
                variable = self.variables[name]
                previous = variable.get.return_value
                variable.get.return_value = ''
                self.messages.reset_mock()
                changer.process()
                variable.get.return_value = previous
                self.messages.showerror.assert_called_once()
                self.convert.assert_not_called()
                self.makedirs.assert_not_called()

    def test_file_crop_requires_selection(self):
        changer.crop_selection = None
        changer.process()
        self.messages.showerror.assert_called_once_with('エラー', '切り抜き範囲を指定してください')
        self.convert.assert_not_called()

    def test_file_conversion_can_disable_crop(self):
        self.variables['crop_enabled_var'].get.return_value = False
        changer.process()
        self.assertEqual(self.convert.call_args.kwargs, {'crop': None})

    def test_invalid_video_file_is_rejected(self):
        self.variables['input_file_var'].get.return_value = 'notes.txt'
        changer.process()
        self.messages.showerror.assert_called_once()
        self.convert.assert_not_called()

    def test_file_picker_updates_only_file_path(self):
        with patch.object(changer.filedialog, 'askopenfilename', return_value='chosen.mkv'):
            changer.select_input_file()
        self.variables['input_file_var'].set.assert_called_once_with('chosen.mkv')
        self.variables['input_path_var'].set.assert_not_called()

    def test_cancel_file_picker_preserves_path(self):
        with patch.object(changer.filedialog, 'askopenfilename', return_value=''):
            changer.select_input_file()
        self.variables['input_file_var'].set.assert_not_called()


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
