import os
import shutil
import queue
import tempfile
import threading
import ffmpeg
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import audio_sync

VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv','.mpg','.m2ts')

CROP_RATIOS = {'16:9': (16, 9), '9:16': (9, 16), '1:1': (1, 1), '4:3': (4, 3)}
crop_selection = None
sync_running = False

def fit_crop_rect(x, y, width, screen_width, screen_height, ratio):
    aspect = ratio[0] / ratio[1]
    maximum = min(screen_width, screen_height * aspect)
    width = max(min(120, maximum), min(width, maximum))
    height = width / aspect
    x = max(0, min(x, screen_width - width))
    y = max(0, min(y, screen_height - height))
    return x, y, width, height

def get_crop_filter(width, height, selection):
    x, y, w, h, ratio_name = selection
    if ratio_name not in CROP_RATIOS or not (
        0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
        and x + w <= 1.000001 and y + h <= 1.000001
    ):
        raise ValueError("切り抜き範囲が不正です")
    crop_width = min(width // 2 * 2, int(width * w) // 2 * 2)
    crop_height = min(height // 2 * 2, int(height * h) // 2 * 2)
    rw, rh = CROP_RATIOS[ratio_name]
    units = min(crop_width // rw, crop_height // rh) // 2 * 2
    if units < 2:
        raise ValueError("切り抜き範囲が小さすぎます")
    left = min(int(width * x) // 2 * 2, width - crop_width)
    top = min(int(height * y) // 2 * 2, height - crop_height)
    return (f'bwdif=mode=0,crop={crop_width}:{crop_height}:{left}:{top},'
            f'scale={rw * units}:{rh * units},setsar=1')

def get_video_crop_filter(input_file, selection):
    probe = ffmpeg.probe(input_file)
    stream = next((s for s in probe['streams'] if s['codec_type'] == 'video'), None)
    if stream is None:
        raise ValueError("映像ストリームがありません")
    width, height = int(stream['width']), int(stream['height'])
    rotation = float(stream.get('tags', {}).get('rotate', 0))
    for data in stream.get('side_data_list', []):
        if 'rotation' in data:
            rotation = float(data['rotation'])
    if round(rotation) % 180 == 90:
        width, height = height, width
    return get_crop_filter(width, height, selection)

class CropOverlay(tk.Toplevel):
    def __init__(self, parent, ratio_name, selection=None):
        super().__init__(parent)
        self.withdraw()
        self.result = None
        self.ratio_name = ratio_name
        self.ratio = CROP_RATIOS[ratio_name]
        self.screen_width = self.winfo_screenwidth()
        self.screen_height = self.winfo_screenheight()
        self.overrideredirect(True)
        self.attributes('-topmost', True)
        self.attributes('-transparentcolor', '#010203')
        self.attributes('-alpha', 0.35)
        self.geometry(f'{self.screen_width}x{self.screen_height}+0+0')
        self.canvas = tk.Canvas(self, bg='#010203', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        width = min(self.screen_width * .5, self.screen_height * .5 * self.ratio[0] / self.ratio[1])
        x, y = (self.screen_width - width) / 2, self.screen_height / 4
        if selection:
            x, y = selection[0] * self.screen_width, selection[1] * self.screen_height
            width = selection[2] * self.screen_width
        self.rect = fit_crop_rect(x, y, width, self.screen_width, self.screen_height, self.ratio)
        toolbar = tk.Frame(self.canvas, bg='white')
        tk.Label(toolbar, text=f'{ratio_name}  枠内：移動／右下：サイズ変更', bg='white').pack(side='left')
        tk.Button(toolbar, text='確定 (Enter)', command=self.confirm).pack(side='left')
        tk.Button(toolbar, text='キャンセル (Esc)', command=self.destroy).pack(side='left')
        self.canvas.create_window(self.screen_width / 2, 0, anchor='n', window=toolbar)
        self.canvas.tag_bind('move', '<ButtonPress-1>', lambda e: self.start_drag(e, False))
        self.canvas.tag_bind('resize', '<ButtonPress-1>', lambda e: self.start_drag(e, True))
        self.canvas.bind('<B1-Motion>', self.drag)
        self.canvas.bind('<ButtonRelease-1>', self.end_drag)
        self.bind('<Return>', lambda e: self.confirm())
        self.bind('<Escape>', lambda e: self.destroy())
        self.drag_origin = None
        self.draw()
        self.deiconify()
        self.focus_force()

    def draw(self):
        self.canvas.delete('selection')
        x, y, width, height = self.rect
        self.canvas.create_rectangle(x + 3, y + 3, x + width - 3, y + height - 3,
                                     fill='black', outline='#ff6600', width=6,
                                     tags=('selection', 'move'))
        self.canvas.create_text(x + 10, y + 14, anchor='w', fill='#ff6600',
                                text=f'{self.ratio_name}  {round(width)} × {round(height)}',
                                tags=('selection', 'move'))
        self.canvas.create_rectangle(x + width - 18, y + height - 18,
                                     x + width - 2, y + height - 2,
                                     fill='#ff6600', outline='white', tags=('selection', 'resize'))

    def start_drag(self, event, resizing):
        self.drag_origin = (event.x_root, event.y_root, self.rect, resizing)

    def drag(self, event):
        if self.drag_origin is None:
            return
        start_x, start_y, rect, resizing = self.drag_origin
        x, y, width, height = rect
        dx, dy = event.x_root - start_x, event.y_root - start_y
        if resizing:
            aspect = self.ratio[0] / self.ratio[1]
            width += (dx + dy / aspect) / (1 + 1 / aspect ** 2)
            width = min(width, self.screen_width - x, (self.screen_height - y) * aspect)
        else:
            x, y = x + dx, y + dy
        self.rect = fit_crop_rect(x, y, width, self.screen_width, self.screen_height, self.ratio)
        self.draw()

    def end_drag(self, event):
        self.drag_origin = None

    def confirm(self):
        x, y, width, height = self.rect
        self.result = (x / self.screen_width, y / self.screen_height,
                       width / self.screen_width, height / self.screen_height, self.ratio_name)
        self.destroy()

def select_crop(parent):
    global crop_selection
    overlay = CropOverlay(parent, crop_ratio_var.get(), crop_selection)
    parent.wait_window(overlay)
    if overlay.result is not None:
        crop_selection = overlay.result
        crop_enabled_var.set(True)
        x, y, width, height, ratio = crop_selection
        crop_status_var.set(f'{ratio}  左{x:.1%}／上{y:.1%}／幅{width:.1%}／高さ{height:.1%}')

def change_crop_ratio(*args):
    global crop_selection
    crop_selection = None
    crop_enabled_var.set(False)
    crop_status_var.set('未指定：範囲を指定してください')

def select_input_dir():
    path = filedialog.askdirectory()
    if path:
        input_path_var.set(path)

def select_input_file():
    path = filedialog.askopenfilename(
        filetypes=[('動画ファイル', ' '.join('*' + ext for ext in VIDEO_EXTS))]
    )
    if path:
        input_file_var.set(path)

def select_output_dir():
    path = filedialog.askdirectory()
    if path:
        output_path_var.set(path)

def get_audio_streams(input_file):
    # ffprobeで音声ストリーム数を取得
    try:
        probe = ffmpeg.probe(input_file)
        streams = [s['index'] for s in probe['streams'] if s['codec_type'] == 'audio']
        return streams
    except ffmpeg.Error as e:
        print(f"ffprobe error: {e}")
        return []

def update_encoding_mode():
    # ラジオボタン選択に応じてフォーム有効/無効を切り替え
    if encoding_mode_var.get() in ('cq', 'qp'):
        qp_entry.config(state='normal')
        vbr_avg_entry.config(state='disabled')
        vbr_max_entry.config(state='disabled')
    else:
        qp_entry.config(state='disabled')
        vbr_avg_entry.config(state='normal')
        vbr_max_entry.config(state='normal')

def get_rate_control_options(mode, quality, vbr_avg, vbr_max):
    if mode in ('cq', 'qp'):
        minimum = 1 if mode == 'cq' else 0
        try:
            value = int(quality)
        except (TypeError, ValueError):
            raise ValueError(f"{mode.upper()}値は{minimum}〜63の整数で指定してください") from None
        if not minimum <= value <= 63:
            raise ValueError(f"{mode.upper()}値は{minimum}〜63の整数で指定してください")
        if mode == 'cq':
            return {'rc': 'vbr', 'cq': value, 'b:v': 0}
        return {'rc': 'constqp', 'qp': value}
    if mode == 'vbr':
        if not vbr_avg or not vbr_max:
            raise ValueError("VBRの平均と最大ビットレートを指定してください")
        return {'rc': 'vbr', 'b:v': vbr_avg, 'maxrate': vbr_max}
    raise ValueError("エンコーディングモードが不正です")

def convert_video(in_file, out_file, delay, start, end, mode, qp, vbr_avg, vbr_max, crop=None,
                  sync_correction=None):
    # GPU単一パスエンコード、音声正規化、AAC変換、副音声保持
    rate_control_options = get_rate_control_options(mode, qp, vbr_avg, vbr_max)
    if sync_correction is not None and (not isinstance(sync_correction, int) or abs(sync_correction) > 3000):
        raise ValueError('AI補正値は±3000ms以内の整数で指定してください')
    audio_delay = sync_correction if sync_correction is not None else int(delay or 0)
    video_filter = get_video_crop_filter(in_file, crop) if crop is not None else 'bwdif=mode=0'
    audio_streams = get_audio_streams(in_file)
    input_kwargs = {}
    if start:
        input_kwargs['ss'] = start
    if end:
        input_kwargs['to'] = end

    # 入力
    input_stream = ffmpeg.input(in_file, **input_kwargs)

    # 映像ストリーム
    video = input_stream.video

    # GPU エンコード: 音声あり、正規化・遅延処理
    audios = []
    for i, _ in enumerate(audio_streams):
        a = input_stream['a:{}'.format(i)]
        if sync_correction is not None:
            a = a.filter('aresample', **{'async': 1, 'first_pts': 0})
            if audio_delay > 0:
                a = a.filter('adelay', delays=audio_delay, all=1)
            elif audio_delay < 0:
                a = a.filter('atrim', start=-audio_delay / 1000).filter('asetpts', 'PTS-STARTPTS')
            a = a.filter('apad')
        elif i == 0:
            if audio_delay > 0:
                a = a.filter('adelay', delays=audio_delay)
            elif audio_delay < 0:
                a = a.filter('atrim', start=-audio_delay / 1000).filter('asetpts', 'PTS-STARTPTS').filter('apad')
        a = a.filter('loudnorm', I='-16', TP='-1.5', LRA='11')
        audios.append(a)

    # エンコードモードに応じて設定
    output_kwargs = {
        'vcodec': 'av1_nvenc',
        'vf': video_filter,
        'acodec': 'aac',
        'ar': 48000,
        'movflags': '+faststart',
        'preset': 'p7'
    }

    output_kwargs.update(rate_control_options)
    if sync_correction is not None or audio_delay < 0:
        output_kwargs['shortest'] = None

    stream = ffmpeg.output(
        video,
        *audios,
        out_file,
        **output_kwargs
    )

    try:
        ffmpeg.run(stream.overwrite_output())
    except ffmpeg.Error as e:
        # エラーメッセージをコンソールに出力
        print("FFmpeg Error Output:")
        if e.stderr:
            print(e.stderr.decode('utf8'))
        else:
            print(str(e))
        raise

def process():
    if sync_running:
        return
    file_mode = input_notebook.select() == str(file_tab)
    input_path = input_file_var.get() if file_mode else input_path_var.get()
    output_path = output_path_var.get()
    if not input_path or not output_path:
        messagebox.showerror("エラー", "入力ファイルと出力フォルダを指定してください" if file_mode
                             else "入力・出力フォルダを指定してください")
        return
    if file_mode and (not os.path.isfile(input_path) or not input_path.lower().endswith(VIDEO_EXTS)):
        messagebox.showerror("エラー", "有効な動画ファイルを指定してください")
        return
    if not file_mode and not os.path.isdir(input_path):
        messagebox.showerror("エラー", "有効な入力フォルダを指定してください")
        return
    output_dir = os.path.join(output_path, "editMovie")
    delay = delay_var.get()
    start = start_var.get() if file_mode else ''
    end = end_var.get() if file_mode else ''
    mode = encoding_mode_var.get()
    qp = qp_var.get()
    vbr_avg = vbr_avg_var.get()
    vbr_max = vbr_max_var.get()
    crop_enabled = file_mode and crop_enabled_var.get()
    crop = crop_selection if crop_enabled else None

    if crop_enabled and crop is None:
        messagebox.showerror("エラー", "切り抜き範囲を指定してください")
        return

    try:
        get_rate_control_options(mode, qp, vbr_avg, vbr_max)
    except ValueError as e:
        messagebox.showerror("エラー", str(e))
        return

    if file_mode:
        if sync_enabled_var.get():
            try:
                analysis_start, analysis_duration = audio_sync.parse_analysis_range(
                    sync_start_var.get(), sync_minutes_var.get())
            except ValueError as exc:
                messagebox.showerror('エラー', str(exc))
                return
            conversion = dict(in_file=input_path, delay=delay, start=start, end=end,
                              mode=mode, qp=qp, vbr_avg=vbr_avg, vbr_max=vbr_max, crop=crop)
            start_audio_sync(convert_button.winfo_toplevel(), conversion, output_dir,
                             analysis_start, analysis_duration)
            return
        try:
            os.makedirs(output_dir, exist_ok=True)
            out_file = os.path.join(output_dir, os.path.splitext(os.path.basename(input_path))[0] + ".mp4")
            convert_video(input_path, out_file, delay, start, end, mode, qp, vbr_avg, vbr_max, crop=crop)
        except Exception as e:
            messagebox.showerror("変換エラー", f"{input_path} の変換に失敗しました\n{e}")
            return
        messagebox.showinfo("完了", "変換が完了しました")
        return

    input_dir = input_path
    for root, _, files in os.walk(input_dir):
        for file in files:
            rel_dir = os.path.relpath(root, input_dir)
            out_dir = output_dir if rel_dir == "." else os.path.join(output_dir, rel_dir)
            os.makedirs(out_dir, exist_ok=True)
            in_file = os.path.join(root, file)
            out_file = os.path.join(out_dir, os.path.splitext(file)[0] + ".mp4")
            if file.lower().endswith(VIDEO_EXTS):
                try:
                    convert_video(in_file, out_file, delay, start, end, mode, qp, vbr_avg, vbr_max, crop=crop)
                except Exception as e:
                    messagebox.showerror("変換エラー", f"{in_file} の変換に失敗しました\n{e}")
            else:
                # 動画以外はコピー
                shutil.copy2(in_file, os.path.join(out_dir, file))
    messagebox.showinfo("完了", "変換が完了しました")

def start_audio_sync(parent, conversion, output_dir, start, duration):
    global sync_running
    if sync_running:
        return
    conversion = conversion.copy()
    events = queue.Queue()
    sync_running = True
    convert_button.config(state='disabled')
    sync_status_var.set('AI解析を開始します')

    def analyze():
        try:
            result = audio_sync.analyze_sync(
                conversion['in_file'], start, duration,
                progress=lambda text: events.put(('progress', text)))
            events.put(('analyzed', result))
        except Exception as exc:
            events.put(('error', str(exc)))

    def convert(result):
        destination = None
        try:
            os.makedirs(output_dir, exist_ok=True)
            prefix = os.path.splitext(os.path.basename(conversion['in_file']))[0] + '_synced_'
            descriptor, destination = tempfile.mkstemp(prefix=prefix, suffix='.mp4', dir=output_dir)
            os.close(descriptor)
            convert_video(out_file=destination, sync_correction=result.correction_ms, **conversion)
            events.put(('done', (result, destination)))
        except Exception as exc:
            if destination is not None:
                try:
                    os.remove(destination)
                except OSError:
                    pass
            events.put(('error', str(exc)))

    def poll():
        global sync_running
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == 'progress':
                    sync_status_var.set(value)
                    continue
                if kind == 'analyzed':
                    conversion['delay'] = str(value.correction_ms)
                    delay_var.set(conversion['delay'])
                    sync_status_var.set(f'解析完了: {value.correction_ms:+d} ms / 通常変換中')
                    threading.Thread(target=convert, args=(value,), daemon=True).start()
                    continue
                sync_running = False
                convert_button.config(state='normal')
                if kind == 'error':
                    sync_status_var.set('解析・変換を中止しました')
                    messagebox.showerror('解析・変換エラー', value)
                else:
                    result, destination = value
                    text = (f'音声補正: {result.correction_ms:+d} ms（＋は遅延／−は前倒し）\n'
                            f'相関: {result.correlation:.2f} / 一致区間: {result.windows}\n'
                            f'保存先: {destination}')
                    sync_status_var.set(f'完了: 音声補正 {result.correction_ms:+d} ms')
                    messagebox.showinfo('変換完了', text)
                return
        except queue.Empty:
            parent.after(100, poll)

    threading.Thread(target=analyze, daemon=True).start()
    parent.after(100, poll)


def main():
    global input_path_var, output_path_var, delay_var, start_var, end_var
    global input_file_var, input_notebook, file_tab
    global qp_var, vbr_avg_var, vbr_max_var, encoding_mode_var
    global qp_entry, vbr_avg_entry, vbr_max_entry
    global crop_ratio_var, crop_enabled_var, crop_status_var
    global sync_start_var, sync_minutes_var, sync_status_var, sync_enabled_var, convert_button

    root = tk.Tk()
    root.title("動画一括MP4変換(AV1 GPU CQ/QP/VBR/音量正規化/副音声対応)")

    input_path_var = tk.StringVar(value="")
    input_file_var = tk.StringVar(value="")
    output_path_var = tk.StringVar(value="")
    delay_var = tk.StringVar(value="0")
    start_var = tk.StringVar(value="00:00:00")
    end_var = tk.StringVar(value="")
    qp_var = tk.StringVar(value="24")
    vbr_avg_var = tk.StringVar(value="2000k")
    vbr_max_var = tk.StringVar(value="4000k")
    encoding_mode_var = tk.StringVar(value='cq')
    crop_ratio_var = tk.StringVar(value='16:9')
    crop_enabled_var = tk.BooleanVar(value=False)
    crop_status_var = tk.StringVar(value='未指定：範囲を指定してください')
    crop_ratio_var.trace_add('write', change_crop_ratio)
    sync_start_var = tk.StringVar(value='00:00:00')
    sync_minutes_var = tk.StringVar(value='')
    sync_status_var = tk.StringVar(value='未解析')
    sync_enabled_var = tk.BooleanVar(value=False)

    input_notebook = ttk.Notebook(root)
    input_notebook.grid(row=0, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    file_tab = ttk.Frame(input_notebook)
    folder_tab = ttk.Frame(input_notebook)
    input_notebook.add(file_tab, text="ファイル指定")
    input_notebook.add(folder_tab, text="フォルダ指定")

    tk.Label(file_tab, text="入力ファイル").grid(row=0, column=0)
    tk.Entry(file_tab, textvariable=input_file_var, width=40).grid(row=0, column=1)
    tk.Button(file_tab, text="参照", command=select_input_file).grid(row=0, column=2)

    tk.Label(folder_tab, text="入力フォルダ").grid(row=0, column=0)
    tk.Entry(folder_tab, textvariable=input_path_var, width=40).grid(row=0, column=1)
    tk.Button(folder_tab, text="参照", command=select_input_dir).grid(row=0, column=2)

    tk.Label(root, text="出力フォルダ").grid(row=1, column=0)
    tk.Entry(root, textvariable=output_path_var, width=40).grid(row=1, column=1)
    tk.Button(root, text="参照", command=select_output_dir).grid(row=1, column=2)

    tk.Label(root, text="音声と映像のずれ(ms)").grid(row=2, column=0)
    tk.Entry(root, textvariable=delay_var).grid(row=2, column=1)

    tk.Label(file_tab, text="カット開始時間(例: 00:00:10)").grid(row=1, column=0)
    tk.Entry(file_tab, textvariable=start_var).grid(row=1, column=1)

    tk.Label(file_tab, text="カット終了時間(例: 00:00:30)").grid(row=2, column=0)
    tk.Entry(file_tab, textvariable=end_var).grid(row=2, column=1)

    # エンコーディングモード選択
    tk.Label(root, text="エンコーディングモード").grid(row=5, column=0)
    mode_frame = tk.Frame(root)
    mode_frame.grid(row=5, column=1, columnspan=2, sticky='w')
    tk.Radiobutton(mode_frame, text="CQ (一定品質・推奨)", variable=encoding_mode_var, value='cq', command=update_encoding_mode).pack(anchor='w')
    tk.Radiobutton(mode_frame, text="QP (固定量子化)", variable=encoding_mode_var, value='qp', command=update_encoding_mode).pack(anchor='w')
    tk.Radiobutton(mode_frame, text="VBR (ビットレートベース)", variable=encoding_mode_var, value='vbr', command=update_encoding_mode).pack(anchor='w')

    # 品質設定
    tk.Label(root, text="品質値(CQ:1-63 / QP:0-63、低いほど高品質)").grid(row=6, column=0)
    qp_entry = tk.Entry(root, textvariable=qp_var)
    qp_entry.grid(row=6, column=1)

    # VBR設定
    tk.Label(root, text="平均ビットレート(例: 2000k)").grid(row=7, column=0)
    vbr_avg_entry = tk.Entry(root, textvariable=vbr_avg_var, state='disabled')
    vbr_avg_entry.grid(row=7, column=1)

    tk.Label(root, text="最大ビットレート(例: 4000k)").grid(row=8, column=0)
    vbr_max_entry = tk.Entry(root, textvariable=vbr_max_var, state='disabled')
    vbr_max_entry.grid(row=8, column=1)

    tk.Label(root, text="CQは画質目標に応じて容量が変動します。CQとQPの同じ値は同じ画質ではありません。\nまずCQ 24で確認し、画質優先なら値を下げ、容量優先なら上げてください。").grid(row=9, column=0, columnspan=3)
    crop_frame = tk.LabelFrame(file_tab, text='画面上の枠で切り抜き範囲を指定')
    crop_frame.grid(row=3, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    tk.Checkbutton(crop_frame, text='切り抜きを適用', variable=crop_enabled_var).grid(row=0, column=0)
    tk.OptionMenu(crop_frame, crop_ratio_var, *CROP_RATIOS).grid(row=0, column=1)
    tk.Button(crop_frame, text='範囲を指定', command=lambda: select_crop(root)).grid(row=0, column=2)
    tk.Label(crop_frame, textvariable=crop_status_var).grid(row=1, column=0, columnspan=3)
    tk.Label(crop_frame, text='主画面全体＝動画全体として対応します。映像の読み込み・表示は行いません。\n画面と動画の縦横比が異なる場合は、切り抜き後に選択比率へ補正します。').grid(row=2, column=0, columnspan=3)
    sync_frame = tk.LabelFrame(file_tab, text='AI音ズレ解析・自動補正（口の動き／全編共通）')
    sync_frame.grid(row=4, column=0, columnspan=3, sticky='ew', padx=8, pady=8)
    tk.Checkbutton(sync_frame, text='変換前にAI音ズレ解析を行う', variable=sync_enabled_var).grid(row=0, column=0, columnspan=2)
    tk.Label(sync_frame, text='解析開始 hh:mm:ss（空欄＝先頭）').grid(row=1, column=0)
    tk.Entry(sync_frame, textvariable=sync_start_var, width=14).grid(row=1, column=1)
    tk.Label(sync_frame, text='解析時間 分（空欄＝末尾まで）').grid(row=2, column=0)
    tk.Entry(sync_frame, textvariable=sync_minutes_var, width=14).grid(row=2, column=1)
    tk.Label(sync_frame, textvariable=sync_status_var, wraplength=520).grid(row=3, column=0, columnspan=2)
    tk.Label(sync_frame, text='未指定＝全動画を解析。10秒以上／探索±3秒。顔が明瞭な単独歌唱・台詞を推奨。\n'
             '判定困難時は保存しません。足音・部分ズレ・徐々に増えるズレは非対応。\n'
             '有効時は「変換開始」で解析後、カット・切り抜き・品質設定どおり通常変換します。\n'
             '手動遅延を推定値に置換し全音声を補正。元動画を残し別名MP4で保存します。').grid(row=4, column=0, columnspan=2)
    convert_button = tk.Button(root, text="変換開始", command=process)
    convert_button.grid(row=11, column=1)

    def close():
        if sync_running:
            messagebox.showinfo('AI音ズレ補正', '解析・変換が完了してから終了してください')
        else:
            root.destroy()

    root.protocol('WM_DELETE_WINDOW', close)
    root.mainloop()

if __name__ == '__main__':
    main()
