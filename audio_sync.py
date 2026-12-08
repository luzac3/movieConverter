import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass

import ffmpeg

FPS = 25
SAMPLE_RATE = 16000
MODEL_PATH = Path(__file__).resolve().with_name('face_landmarker.task')
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/1/face_landmarker.task')


class SyncError(ValueError):
    pass


@dataclass(frozen=True)
class SyncResult:
    correction_ms: int
    correlation: float
    windows: int


def parse_analysis_range(start_text, minutes_text):
    start_text, minutes_text = start_text.strip(), minutes_text.strip()
    if start_text and not re.fullmatch(r'\d{2,}:\d{2}:\d{2}', start_text):
        raise SyncError('解析開始は hh:mm:ss 形式で指定してください')
    start = 0
    if start_text:
        hours, minutes, seconds = map(int, start_text.split(':'))
        if minutes >= 60 or seconds >= 60:
            raise SyncError('解析開始の分・秒は00〜59で指定してください')
        start = hours * 3600 + minutes * 60 + seconds
    duration = None
    if minutes_text:
        try:
            duration = float(minutes_text) * 60
        except ValueError:
            raise SyncError('解析時間は正の分数で指定してください') from None
        if not math.isfinite(duration) or duration <= 0:
            raise SyncError('解析時間は正の分数で指定してください')
    return start, duration


def load_dependencies():
    try:
        import cv2
        import mediapipe as mp
        import numpy as np
        from scipy import ndimage, signal
    except ImportError as exc:
        raise SyncError('AI解析の依存関係が不足しています。AUDIO_SYNC.mdに従い、'
                        '実行中のPython環境へrequirements.txtをインストールしてください。'
                        f'\n{exc}') from exc
    return cv2, mp, np, ndimage, signal


def ensure_model(path=MODEL_PATH):
    path = Path(path)
    if path.is_file() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.download', delete=False) as target:
            temporary = Path(target.name)
            with urllib.request.urlopen(MODEL_URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    target.write(chunk)
        if temporary.stat().st_size < 100000:
            raise SyncError('顔モデルのダウンロードが不完全です')
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def probe_media(path):
    try:
        probe = ffmpeg.probe(str(path))
        video = next((s for s in probe['streams'] if s['codec_type'] == 'video'
                      and not s.get('disposition', {}).get('attached_pic')), None)
        if video is None or not any(s['codec_type'] == 'audio' for s in probe['streams']):
            raise SyncError('解析には映像と音声の両方が必要です')
        duration = float(probe['format']['duration'])
        if not math.isfinite(duration) or duration <= 0:
            raise SyncError('動画の長さを取得できません')
        return duration, video['index']
    except (ffmpeg.Error, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, SyncError):
            raise
        raise SyncError(f'動画情報の取得に失敗しました: {exc}') from exc


def run_ffmpeg(command):
    with tempfile.TemporaryFile() as errors:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=errors)
        if result.returncode:
            errors.seek(max(0, errors.tell() - 6000))
            raise SyncError('FFmpeg処理に失敗しました\n' + errors.read().decode('utf-8', 'replace'))


def audio_envelope(path, start, duration, directory, np, signal):
    raw = Path(directory) / 'audio.f32'
    run_ffmpeg(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-ss', str(start),
                '-i', str(path), '-t', str(duration), '-map', '0:a:0', '-vn',
                '-af', 'aresample=async=1:first_pts=0', '-ac', '1', '-ar', str(SAMPLE_RATE),
                '-f', 'f32le', str(raw)])
    samples_per_frame = SAMPLE_RATE // FPS
    sos = signal.butter(4, [200, 3500], btype='bandpass', fs=SAMPLE_RATE, output='sos')
    state = np.zeros((len(sos), 2))
    chunks = []
    with raw.open('rb') as source:
        while True:
            samples = np.fromfile(source, dtype='<f4', count=SAMPLE_RATE * 20)
            if not len(samples):
                break
            filtered, state = signal.sosfilt(sos, samples, zi=state)
            count = len(filtered) // samples_per_frame
            if count:
                frames = filtered[:count * samples_per_frame].reshape(count, samples_per_frame)
                chunks.append(np.log1p(1000 * np.sqrt(np.mean(frames ** 2, axis=1))))
    if not chunks:
        raise SyncError('指定範囲の音声を読み込めません')
    return np.concatenate(chunks)


def mouth_measurement(faces, width, height, np):
    candidates = []
    for face in faces:
        points = np.array([(p.x * width, p.y * height) for p in face])
        size = np.linalg.norm(points[33] - points[263])
        mouth_width = np.linalg.norm(points[78] - points[308])
        if size >= 25 and mouth_width >= 10:
            candidates.append((size, points, mouth_width))
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] > candidates[0][0] * .65):
        return float('nan'), None
    size, points, mouth_width = candidates[0]
    center = (points[33] + points[263]) / 2
    return float(np.linalg.norm(points[13] - points[14]) / mouth_width), (center, size)


def read_frame(pipe, size):
    data = bytearray()
    while len(data) < size:
        chunk = pipe.read(size - len(data))
        if not chunk:
            break
        data.extend(chunk)
    return data


def visual_envelope(path, video_index, start, duration, model, dependencies, progress):
    cv2, mp, np, _, _ = dependencies
    width, height = 960, 540
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=4,
        min_face_detection_confidence=.6, min_face_presence_confidence=.6,
        min_tracking_confidence=.6)
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-ss', str(start), '-i', str(path),
               '-t', str(duration), '-map', f'0:{video_index}', '-an', '-vf',
               f'fps={FPS}:start_time=0,scale={width}:{height}:force_original_aspect_ratio=decrease,'
               f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1',
               '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1']
    values, previous = [], None
    with tempfile.TemporaryFile() as errors:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
            try:
                while True:
                    raw = read_frame(process.stdout, width * height * 3)
                    if not raw:
                        break
                    if len(raw) != width * height * 3:
                        raise SyncError('映像フレームの読み込みが途中で終了しました')
                    frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
                    result = detector.detect_for_video(image, round(len(values) * 1000 / FPS))
                    value, tracking = mouth_measurement(result.face_landmarks, width, height, np)
                    if tracking is not None and previous is not None:
                        if (np.linalg.norm(tracking[0] - previous[0]) > previous[1] * .6
                                or not .7 < tracking[1] / previous[1] < 1.4):
                            value = float('nan')
                    values.append(value)
                    previous = tracking
                    if len(values) % (FPS * 2) == 0:
                        progress(f'口の動きを解析中: {min(100, len(values) / FPS / duration * 100):.0f}%')
                if process.wait():
                    errors.seek(0)
                    raise SyncError('映像の解析に失敗しました\n' + errors.read().decode('utf-8', 'replace')[-6000:])
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                process.stdout.close()
    return np.array(values, dtype=float)


def estimate_offset(mouth, audio, fps=FPS, max_shift=3):
    _, _, np, ndimage, _ = load_dependencies()
    count = min(len(mouth), len(audio))
    if count < fps * 10:
        raise SyncError('解析範囲は10秒以上必要です')
    mouth, audio = np.asarray(mouth[:count]), np.asarray(audio[:count])
    valid = np.isfinite(mouth) & np.isfinite(audio)
    # Missing faces and camera cuts must not create artificial opening events.
    valid = ndimage.minimum_filter1d(valid.astype(int), size=5, mode='constant').astype(bool)
    visual = np.where(np.isfinite(mouth), mouth, 0.)
    visual = ndimage.gaussian_filter1d(visual, .7) - ndimage.gaussian_filter1d(visual, fps * .5)
    sound = ndimage.gaussian_filter1d(audio, .7) - ndimage.gaussian_filter1d(audio, fps * .5)
    limit = round(max_shift * fps)
    lags = np.arange(-limit, limit + 1)
    candidates, scores = [], []
    window = fps * 20
    for begin in range(0, count, window):
        stop = min(count, begin + window)
        if stop - begin < fps * 10:
            continue
        correlations = []
        for lag in lags:
            left, right = max(begin, -lag), min(stop, count - lag)
            mask = valid[left:right] & np.isfinite(sound[left + lag:right + lag])
            x, y = visual[left:right][mask], sound[left + lag:right + lag][mask]
            if len(x) < max(fps * 6, (stop - begin) * .6) or np.std(x) < .003 or np.std(y) < .005:
                correlations.append(-1.)
                continue
            x, y = x - x.mean(), y - y.mean()
            correlations.append(float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y))))
        correlations = np.array(correlations)
        best = int(np.argmax(correlations))
        alternative = correlations[np.abs(lags - lags[best]) > round(fps * .24)]
        if (0 < best < len(lags) - 1 and correlations[best] >= .30
                and correlations[best] - alternative.max() >= .06):
            candidates.append(int(lags[best]))
            scores.append(float(correlations[best]))
    if not candidates:
        raise SyncError('口と音声の対応を確実に検出できません。顔が大きく映り、'
                        '単独で話す・歌う区間を指定してください（探索範囲±3秒）。')
    center = float(np.median(candidates))
    agreeing = np.abs(np.array(candidates) - center) <= fps * .12
    required = 1 if count < fps * 30 else 2
    if (agreeing.sum() < required or agreeing.mean() < .7
            or (required == 1 and np.median(np.array(scores)[agreeing]) < .4)):
        raise SyncError('区間ごとの推定が一致しないか、根拠が不足しています。自動補正を中止しました。')
    correction = -round(float(np.median(np.array(candidates)[agreeing])) * 1000 / fps)
    return SyncResult(correction, float(np.median(np.array(scores)[agreeing])), int(agreeing.sum()))


def correction_filter(correction_ms, duration):
    if (not math.isfinite(correction_ms) or not math.isfinite(duration)
            or duration <= 0 or abs(correction_ms) > 3000):
        raise SyncError('補正値または動画の長さが不正です')
    filters = ['aresample=async=1:first_pts=0']
    if correction_ms > 0:
        filters.append(f'adelay={int(correction_ms)}:all=1')
    elif correction_ms < 0:
        filters.extend([f'atrim=start={-correction_ms / 1000:.3f}', 'asetpts=PTS-STARTPTS'])
    filters.extend(['apad', f'atrim=duration={duration:.6f}'])
    return ','.join(filters)


def save_corrected(path, output_directory, correction_ms, duration):
    directory = Path(output_directory) / 'editMovie'
    directory.mkdir(parents=True, exist_ok=True)
    # Reserve a unique destination; FFmpeg only writes to the temporary file.
    descriptor, destination = tempfile.mkstemp(prefix=Path(path).stem + '_synced_', suffix='.mkv', dir=directory)
    os.close(descriptor)
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(suffix='.mkv', dir=directory)
        os.close(descriptor)
        run_ffmpeg(['ffmpeg', '-v', 'error', '-nostdin', '-y', '-i', str(path),
                    '-map', '0:v', '-map', '0:a', '-map', '0:s?', '-map_metadata', '0',
                    '-map_chapters', '0', '-c', 'copy', '-c:a', 'aac', '-b:a', '192k',
                    '-filter:a', correction_filter(correction_ms, duration), '-t', str(duration), temporary])
        os.replace(temporary, destination)
        return destination
    except BaseException:
        Path(destination).unlink(missing_ok=True)
        raise
    finally:
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)


def analyze_sync(path, start=0, duration=None, progress=lambda text: None):
    if not math.isfinite(start) or start < 0 or (duration is not None and (not math.isfinite(duration) or duration <= 0)):
        raise SyncError('解析範囲が不正です')
    dependencies = load_dependencies()
    total, video_index = probe_media(path)
    available = total - start
    duration = available if duration is None else min(duration, available)
    if duration < 10:
        raise SyncError('解析開始位置と動画長を確認し、10秒以上の範囲を指定してください')
    progress('顔モデルを準備中（初回はダウンロード）')
    model = ensure_model()
    with tempfile.TemporaryDirectory(prefix='movie_sync_') as directory:
        progress('主音声を解析中')
        audio = audio_envelope(path, start, duration, directory, dependencies[2], dependencies[4])
        mouth = visual_envelope(path, video_index, start, duration, model, dependencies, progress)
        progress('音ズレを推定中')
        result = estimate_offset(mouth, audio)
    return result


def analyze_and_correct(path, output_directory, start=0, duration=None, progress=lambda text: None):
    result = analyze_sync(path, start, duration, progress)
    total, _ = probe_media(path)
    progress(f'音声補正 {result.correction_ms:+d} ms / 全編を保存中')
    destination = save_corrected(path, output_directory, result.correction_ms, total)
    return result, destination
