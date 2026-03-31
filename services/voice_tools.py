"""
语音工具模块：STT（faster-whisper）+ TTS（edge-tts）
负责语音转文字、文字转语音的核心逻辑。
"""
import asyncio
import base64
import os
import uuid
from pathlib import Path

# ============== 路径配置 ==============
ROOT_DIR = Path(__file__).parent.parent.resolve()
VOICE_DIR = ROOT_DIR / "data" / "voice"
VOICE_DIR.mkdir(parents=True, exist_ok=True)

# ============== STT：faster-whisper ==============


def _detect_audio_ext(audio_bytes: bytes) -> str:
    """根据文件魔数判断音频格式"""
    if not audio_bytes:
        return ".wav"
    # WebM/Opus: starts with 0x4f 0x67 0x67 0x53 (OggS)
    if audio_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return ".webm"
    # MP3: starts with ID3 or 0xFF 0xFB
    if audio_bytes[:3] == b"ID3" or (audio_bytes[0] == 0xFF and len(audio_bytes) > 1 and (audio_bytes[1] & 0xE0) == 0xE0):
        return ".mp3"
    # OGG
    if audio_bytes[:4] == b"OggS":
        return ".ogg"
    # Default wav
    return ".wav"


def stt_from_bytes(audio_bytes: bytes, filename: str = "temp_audio.wav") -> str:
    """
    将二进制音频数据转为文字（faster-whisper）。
    支持 .wav / .mp3 / .webm / .ogg 等格式（ffmpeg 自动转换）。

    参数：
        audio_bytes: 音频二进制数据
        filename: 写入的临时文件名

    返回：
        识别出的文字字符串
    """
    try:
        from faster_whisper import WhisperModel

        # 根据实际格式选择扩展名，避免 ffmpeg 无法识别
        ext = _detect_audio_ext(audio_bytes)
        temp_path = VOICE_DIR / (filename if filename.endswith(ext) else filename + ext)
        temp_path.write_bytes(audio_bytes)

        # base 模型，int8 量化，CPU 运行（省显存）
        model = WhisperModel("base", device="cpu", compute_type="int8")

        # 自动检测语言，最长 30 秒音频
        segments, _ = model.transcribe(
            str(temp_path),
            language="zh",
            max_segment_duration=30,
            initial_prompt="以下是中文普通话的语音转文字：",
        )

        text = "".join(segment.text for segment in segments).strip()

        # 清理临时文件
        _safe_delete(temp_path)

        return text if text else ""

    except Exception as e:
        print(f"[voice_tools] STT error: {type(e).__name__}: {e}")
        return ""


# ============== TTS：edge-tts ==============

async def tts_from_text(
    text: str,
    voice: str = "zh-CN-YunxiNeural",
    speed: float = 1.0,
    filename: str = "",
) -> str:
    """
    将文字转为语音（edge-tts），保存为 .mp3 文件。

    参数：
        text: 要转语音的文字
        voice: edge-tts 音色，默认为 YunxiNeural（年轻男性）
        speed: 语速，1.0=正常，1.1=稍快，0.9=稍慢
        filename: 指定保存文件名（不指定则自动生成）

    返回：
        音频文件的 URL 路径（相对于静态文件目录）
        如果失败返回空字符串
    """
    if not text:
        return ""

    try:
        import edge_tts

        if not filename:
            filename = f"voice_{uuid.uuid4().hex[:12]}.mp3"
        out_path = VOICE_DIR / filename

        # edge-tts communicate 生成 mp3
        communicate = edge_tts.Communicate(text, voice, rate=f"{int((speed-1)*100):+d}%")
        await communicate.save(str(out_path))

        # 返回可访问的 URL 路径（前端通过 Nginx/静态文件服务访问）
        audio_url = f"/static/voice/{filename}"
        return audio_url

    except Exception as e:
        print(f"[voice_tools] TTS error: {type(e).__name__}: {e}")
        return ""


# ============== 音频清理 ==============

def _safe_delete(path: Path):
    """安全删除文件，忽略不存在或权限错误"""
    try:
        if path.exists():
            path.unlink()
    except Exception:
        pass


def cleanup_voice_files(older_than_seconds: int = 3600):
    """
    清理 data/voice/ 目录下超过一定时间的临时音频文件。
    建议定时调用（如每小时一次）或面试结束时调用。
    """
    import time

    now = time.time()
    cleaned = 0
    for f in VOICE_DIR.glob("*.mp3"):
        try:
            if now - f.stat().st_mtime > older_than_seconds:
                f.unlink()
                cleaned += 1
        except Exception:
            pass
    return cleaned
