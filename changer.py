import os
import shutil
import ffmpeg
import tkinter as tk
from tkinter import filedialog, messagebox

VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv','.mpg','.m2ts')

def select_input_dir():
    path = filedialog.askdirectory()
    if path:
        input_path_var.set(path)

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

def convert_video(in_file, out_file, delay, start, end, mode, qp, vbr_avg, vbr_max):
    # GPU単一パスエンコード、音声正規化、AAC変換、副音声保持
    rate_control_options = get_rate_control_options(mode, qp, vbr_avg, vbr_max)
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

    # 音声ストリーム
    audios = []
    for i, _ in enumerate(audio_streams):
        a = input_stream['a:{}'.format(i)]
        if delay and i == 0:
            # 主音声のみ遅延
            a = a.filter('adelay', delays=int(delay))
        audios.append(a)

    # ラウドネス正規化
    audios = [a.filter('loudnorm', I='-16', TP='-1.5', LRA='11') for a in audios]

    # GPU エンコード: 音声あり、正規化・遅延処理
    input_stream = ffmpeg.input(in_file, **input_kwargs)
    video = input_stream.video
    audios = []
    for i, _ in enumerate(audio_streams):
        a = input_stream['a:{}'.format(i)]
        if delay and i == 0:
            a = a.filter('adelay', delays=int(delay))
        a = a.filter('loudnorm', I='-16', TP='-1.5', LRA='11')
        audios.append(a)

    # エンコードモードに応じて設定
    output_kwargs = {
        'vcodec': 'av1_nvenc',
        'vf': 'bwdif=mode=0',
        'acodec': 'aac',
        'ar': 48000,
        'movflags': '+faststart',
        'preset': 'p7'
    }

    output_kwargs.update(rate_control_options)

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

def process():
    input_dir = input_path_var.get()
    output_dir = output_path_var.get() + "\\editMovie"
    delay = delay_var.get()
    start = start_var.get()
    end = end_var.get()
    mode = encoding_mode_var.get()
    qp = qp_var.get()
    vbr_avg = vbr_avg_var.get()
    vbr_max = vbr_max_var.get()

    if not input_dir or not output_dir:
        messagebox.showerror("エラー", "入力・出力フォルダを指定してください")
        return

    try:
        get_rate_control_options(mode, qp, vbr_avg, vbr_max)
    except ValueError as e:
        messagebox.showerror("エラー", str(e))
        return

    for root, _, files in os.walk(input_dir):
        for file in files:
            rel_dir = os.path.relpath(root, input_dir)
            out_dir = output_dir if rel_dir == "." else os.path.join(output_dir, rel_dir)
            os.makedirs(out_dir, exist_ok=True)
            in_file = os.path.join(root, file)
            out_file = os.path.join(out_dir, os.path.splitext(file)[0] + ".mp4")
            if file.lower().endswith(VIDEO_EXTS):
                try:
                    convert_video(in_file, out_file, delay, start, end, mode, qp, vbr_avg, vbr_max)
                except Exception as e:
                    messagebox.showerror("変換エラー", f"{in_file} の変換に失敗しました\n{e}")
            else:
                # 動画以外はコピー
                shutil.copy2(in_file, os.path.join(out_dir, file))
    messagebox.showinfo("完了", "変換が完了しました")

def main():
    global input_path_var, output_path_var, delay_var, start_var, end_var
    global qp_var, vbr_avg_var, vbr_max_var, encoding_mode_var
    global qp_entry, vbr_avg_entry, vbr_max_entry

    root = tk.Tk()
    root.title("動画一括MP4変換(AV1 GPU CQ/QP/VBR/音量正規化/副音声対応)")

    input_path_var = tk.StringVar(value="")
    output_path_var = tk.StringVar(value="")
    delay_var = tk.StringVar(value="0")
    start_var = tk.StringVar(value="00:00:00")
    end_var = tk.StringVar(value="")
    qp_var = tk.StringVar(value="24")
    vbr_avg_var = tk.StringVar(value="2000k")
    vbr_max_var = tk.StringVar(value="4000k")
    encoding_mode_var = tk.StringVar(value='cq')

    tk.Label(root, text="入力フォルダ").grid(row=0, column=0)
    tk.Entry(root, textvariable=input_path_var, width=40).grid(row=0, column=1)
    tk.Button(root, text="参照", command=select_input_dir).grid(row=0, column=2)

    tk.Label(root, text="出力フォルダ").grid(row=1, column=0)
    tk.Entry(root, textvariable=output_path_var, width=40).grid(row=1, column=1)
    tk.Button(root, text="参照", command=select_output_dir).grid(row=1, column=2)

    tk.Label(root, text="音声と映像のずれ(ms)").grid(row=2, column=0)
    tk.Entry(root, textvariable=delay_var).grid(row=2, column=1)

    tk.Label(root, text="サンプリング開始時間(例: 00:00:10)").grid(row=3, column=0)
    tk.Entry(root, textvariable=start_var).grid(row=3, column=1)

    tk.Label(root, text="サンプリング終了時間(例: 00:00:30)").grid(row=4, column=0)
    tk.Entry(root, textvariable=end_var).grid(row=4, column=1)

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
    tk.Button(root, text="変換開始", command=process).grid(row=10, column=1)

    root.mainloop()

if __name__ == '__main__':
    main()
