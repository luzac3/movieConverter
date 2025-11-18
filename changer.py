import os
import shutil
import ffmpeg
import tkinter as tk
from tkinter import filedialog, messagebox

VIDEO_EXTS = ('.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv')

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

def convert_video(in_file, out_file, delay, start, end, bitrate):
    # 2Passエンコード、音声正規化、AAC変換、副音声保持
    tmp_file = out_file + ".tmp.mp4"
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


    # 1st pass: 音声なし、出力先はnull
    stream1 = ffmpeg.input(in_file, **input_kwargs).output(
        'null',
        vcodec='libx264',
        video_bitrate=bitrate,
        an=None,  # 音声なし
        passlogfile=tmp_file + '.log',
        pass_='1',
        f='null'
    )
    try:
        ffmpeg.run(stream1, overwrite_output=True, quiet=False, capture_stderr=True)
    except ffmpeg.Error as e:
        # エラーメッセージをコンソールに出力
        print("FFmpeg Error Output:")
        print(e.stderr.decode('utf8'))

    # 2nd pass: 音声あり、正規化・遅延処理
    input_stream = ffmpeg.input(in_file, **input_kwargs)
    video = input_stream.video
    audios = []
    for i, _ in enumerate(audio_streams):
        a = input_stream['a:{}'.format(i)]
        if delay and i == 0:
            a = a.filter('adelay', delays=int(delay))
        a = a.filter('loudnorm', I='-16', TP='-1.5', LRA='11')
        audios.append(a)

    stream2 = ffmpeg.output(
        video,
        *audios,
        tmp_file,
        vcodec='libx264',
        video_bitrate=bitrate,
        acodec='aac',
        ar=48000,
        movflags='+faststart',
        # map=['0:v'] + ['0:a:{}'.format(idx) for idx in audio_streams],
        passlogfile=tmp_file + '.log'
    )
    stream2 = stream2.overwrite_output().global_args('-pass', '2')

    try:
        ffmpeg.run(stream2)
    except ffmpeg.Error as e:
        # エラーメッセージをコンソールに出力
        print("FFmpeg Error Output:")
        print(e.stderr.decode('utf8'))

    # パスファイル名をリネーム
    shutil.move(tmp_file, out_file)

def process():
    input_dir = input_path_var.get()
    output_dir = output_path_var.get() + "\\editMovie"
    delay = delay_var.get()
    start = start_var.get()
    end = end_var.get()
    bitrate = bitrate_var.get()

    if not input_dir or not output_dir or not bitrate:
        messagebox.showerror("エラー", "入力・出力フォルダとビットレートを指定してください")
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
                    convert_video(in_file, out_file, delay, start, end, bitrate)
                except Exception as e:
                    messagebox.showerror("変換エラー", f"{in_file} の変換に失敗しました\n{e}")
            else:
                # 動画以外はコピー
                shutil.copy2(in_file, os.path.join(out_dir, file))
    messagebox.showinfo("完了", "変換が完了しました")

root = tk.Tk()
root.title("動画一括MP4変換(2Pass/音量正規化/副音声対応)")

input_path_var = tk.StringVar(value="")
output_path_var = tk.StringVar(value="")
delay_var = tk.StringVar(value="0")
start_var = tk.StringVar(value="00:00:00")
end_var = tk.StringVar(value="")
bitrate_var = tk.StringVar(value="2000k")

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

tk.Label(root, text="映像ビットレート(例: 2000k)").grid(row=5, column=0)
tk.Entry(root, textvariable=bitrate_var).grid(row=5, column=1)

tk.Button(root, text="変換開始", command=process).grid(row=6, column=1)

root.mainloop()