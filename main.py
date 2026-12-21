import asyncio
import base64
import gc
import html
import importlib.util
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("piper-audio-api")

APP_VERSION = "2.2.0"

# ---------------------------------------------------------------------------
# Optional imports: piper and faster-whisper (Whisper is lazy-imported)
# ---------------------------------------------------------------------------
_PiperVoice = None
_SynthesisConfig = None

try:
    from piper_tts import PiperVoice as _PiperVoice, SynthesisConfig as _SynthesisConfig  # type: ignore
except Exception:
    try:
        from piper import PiperVoice as _PiperVoice, SynthesisConfig as _SynthesisConfig  # type: ignore
    except Exception:
        try:
            from piper.voice import PiperVoice as _PiperVoice  # type: ignore
        except Exception:
            _PiperVoice = None
        _SynthesisConfig = None

PIPER_AVAILABLE = _PiperVoice is not None

_HAS_FASTER_WHISPER = importlib.util.find_spec("faster_whisper") is not None
WhisperModel = None  # imported lazily only if ASR is enabled and used


# ---------------------------------------------------------------------------
# Environment / configuration
# ---------------------------------------------------------------------------
def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, default)).strip())
    except Exception:
        return int(default)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "1" if default else "0").strip().lower()
    return raw not in {"0", "false", "no", "off", ""}


API_KEY = os.getenv("API_KEY", "").strip()
MAX_INPUT_CHARS = _env_int("MAX_INPUT_CHARS", 4096)
GOOGLE_MAX_INPUT_CHARS = _env_int("GOOGLE_MAX_INPUT_CHARS", 5000)
MAX_UPLOAD_BYTES = _env_int("MAX_UPLOAD_BYTES", 25 * 1024 * 1024)
OPENAI_PCM_SAMPLE_RATE = _env_int("OPENAI_PCM_SAMPLE_RATE", 24000)
OPENAI_WAV_SAMPLE_RATE = _env_int("OPENAI_WAV_SAMPLE_RATE", 0)
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "").strip()
TTS_MODEL = os.getenv("TTS_MODEL", "tiny").strip() or "tiny"
FFMPEG_BIN = os.getenv("FFMPEG_BIN", "ffmpeg")
FFMPEG_AVAILABLE = shutil.which(FFMPEG_BIN) is not None

ENABLE_ASR = _env_bool("ENABLE_ASR", False)
ASR_AVAILABLE = _HAS_FASTER_WHISPER and ENABLE_ASR
ASR_IDLE_UNLOAD_SECONDS = _env_int("ASR_IDLE_UNLOAD_SECONDS", 60)
PIPER_IDLE_UNLOAD_SECONDS = _env_int("PIPER_IDLE_UNLOAD_SECONDS", 0)

OPENAI_VOICE_ALIASES = {
    "alloy", "ash", "ballad", "coral", "echo", "fable", "onyx",
    "nova", "sage", "shimmer", "verse", "marin", "cedar",
}

TTS_MODEL_IDS = ["tts-1", "tts-1-hd", "gpt-4o-mini-tts", "piper-tts", "tiny"]
ASR_MODEL_IDS = ["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"]

WHISPER_LANG_ALIASES = {
    "english": "en", "russian": "ru", "spanish": "es", "french": "fr",
    "german": "de", "italian": "it", "portuguese": "pt", "ukrainian": "uk",
    "polish": "pl", "turkish": "tr", "arabic": "ar", "hindi": "hi",
    "chinese": "zh", "japanese": "ja", "korean": "ko",
}

SKIP_MODEL_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".cache"}

DEFAULT_NOISE_SCALE = 0.667
DEFAULT_NOISE_W = 0.8
DEFAULT_VOLUME = 1.0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
def _google_status_for(status_code: int) -> str:
    return {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        409: "ABORTED",
        413: "INVALID_ARGUMENT",
        422: "INVALID_ARGUMENT",
        429: "RESOURCE_EXHAUSTED",
        500: "INTERNAL",
        501: "UNIMPLEMENTED",
        503: "UNAVAILABLE",
        504: "DEADLINE_EXCEEDED",
    }.get(int(status_code), "UNKNOWN")


class APIError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        param: Optional[str] = None,
        code: Optional[str] = None,
        error_type: Optional[str] = None,
        google_status: Optional[str] = None,
    ):
        self.status_code = int(status_code)
        self.message = str(message)
        self.param = param
        self.code = code
        self.error_type = error_type or ("invalid_request_error" if self.status_code < 500 else "server_error")
        self.google_status = google_status or _google_status_for(self.status_code)
        super().__init__(self.message)


GOOGLE_PATHS = {"/v1/text:synthesize", "/text:synthesize", "/v1/voices", "/voices"}


def _is_google_path(path: str) -> bool:
    return path.rstrip("/") in {p.rstrip("/") for p in GOOGLE_PATHS}


def _error_content(
    path: str,
    status_code: int,
    message: str,
    *,
    param: Optional[str] = None,
    code: Optional[str] = None,
    error_type: Optional[str] = None,
    google_status: Optional[str] = None,
) -> Dict[str, Any]:
    if _is_google_path(path):
        return {
            "error": {
                "code": int(status_code),
                "message": message,
                "status": google_status or _google_status_for(status_code),
            }
        }

    return {
        "error": {
            "message": message,
            "type": error_type or ("invalid_request_error" if int(status_code) < 500 else "server_error"),
            "param": param,
            "code": code,
        }
    }


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
async def verify_api_key(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_goog_api_key: Optional[str] = Header(default=None, alias="x-goog-api-key"),
):
    if not API_KEY:
        return

    token = x_api_key or x_goog_api_key
    if not token and authorization:
        auth = authorization.strip()
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        else:
            token = auth

    if token != API_KEY:
        raise APIError(
            401,
            "Incorrect API key provided.",
            code="invalid_api_key",
            error_type="authentication_error",
        )


# ---------------------------------------------------------------------------
# Voice discovery
# ---------------------------------------------------------------------------
@dataclass
class VoiceInfo:
    id: str
    path: Path
    config_path: Path
    name: str
    language_code: str
    language_name: str
    gender: str
    sample_rate: int
    espeak_voice: Optional[str]
    num_speakers: int
    quality: Optional[str]
    aliases: Tuple[str, ...]


def _model_dirs() -> List[Path]:
    dirs: List[Path] = []
    env = os.getenv("MODELS_DIR", "").strip()
    if env:
        for part in re.split(r"[,;]", env):
            part = part.strip()
            if part:
                dirs.append(Path(part).expanduser())
    else:
        dirs.extend([
            Path(__file__).resolve().parent,
            Path("/app"),
            Path("/models"),
        ])

    out: List[Path] = []
    seen = set()
    for d in dirs:
        try:
            resolved = d.resolve()
        except Exception:
            resolved = d
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(resolved)
    return out


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return int(default)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _build_voice_info(voice_id: str, onnx_path: Path, config_path: Path, config: Dict[str, Any]) -> VoiceInfo:
    audio = config.get("audio") or {}
    sample_rate = _safe_int(audio.get("sample_rate") or config.get("sample_rate"), 22050)

    language = config.get("language") or {}
    espeak = config.get("espeak") or {}
    language_code = str(language.get("code") or espeak.get("voice") or "en_US")
    language_code = language_code.replace("-", "_")
    language_name = str(language.get("name_english") or language.get("name_native") or language_code)

    stem = onnx_path.stem
    lower_stem = stem.lower()

    gender = "NEUTRAL"
    if "female" in lower_stem:
        gender = "FEMALE"
    elif "male" in lower_stem:
        gender = "MALE"

    quality = None
    for q in ("x_low", "low", "medium", "high"):
        if q in lower_stem:
            quality = q
            break

    aliases = {
        stem,
        stem.lower(),
        stem.replace("_", "-"),
        stem.replace("_", "-").lower(),
    }
    parts = re.split(r"[-_]", stem)
    if len(parts) >= 3:
        aliases.add(parts[1])
        aliases.add(parts[1].lower())

    return VoiceInfo(
        id=voice_id,
        path=onnx_path,
        config_path=config_path,
        name=stem.replace("_", " ").replace("-", " "),
        language_code=language_code,
        language_name=language_name,
        gender=gender,
        sample_rate=sample_rate,
        espeak_voice=str(espeak.get("voice")) if espeak.get("voice") else None,
        num_speakers=_safe_int(config.get("num_speakers"), 1),
        quality=quality,
        aliases=tuple(sorted(a for a in aliases if a)),
    )


def _make_synthesis_config(
    length_scale: Optional[float],
    volume: Optional[float],
    noise_scale: Optional[float],
    noise_w: Optional[float],
    speaker_id: Optional[int],
):
    if _SynthesisConfig is None:
        return None

    base: Dict[str, Any] = {}
    if length_scale is not None:
        base["length_scale"] = float(length_scale)
    if volume is not None:
        base["volume"] = float(volume)
    if noise_scale is not None:
        base["noise_scale"] = float(noise_scale)
    if speaker_id is not None:
        base["speaker_id"] = int(speaker_id)

    candidates: List[Dict[str, Any]] = []
    if noise_w is not None:
        c1 = dict(base)
        c1["noise_w_scale"] = float(noise_w)
        candidates.append(c1)
        c2 = dict(base)
        c2["noise_w"] = float(noise_w)
        candidates.append(c2)
        candidates.append(dict(base))
    else:
        candidates.append(dict(base))

    for kwargs in candidates:
        try:
            return _SynthesisConfig(**kwargs)
        except TypeError:
            continue
        except Exception:
            continue

    try:
        return _SynthesisConfig(length_scale=float(length_scale) if length_scale else None)
    except Exception:
        return None


def _legacy_synth_kwargs(
    length_scale: Optional[float],
    volume: Optional[float],
    noise_scale: Optional[float],
    noise_w: Optional[float],
    speaker_id: Optional[int],
):
    base: Dict[str, Any] = {}
    if length_scale is not None:
        base["length_scale"] = float(length_scale)
    if noise_scale is not None:
        base["noise_scale"] = float(noise_scale)
    if speaker_id is not None:
        base["speaker_id"] = int(speaker_id)

    variants: List[Dict[str, Any]] = []
    if noise_w is not None:
        v1 = dict(base)
        v1["noise_w"] = float(noise_w)
        variants.append(v1)
        v2 = dict(base)
        v2["noise_w_scale"] = float(noise_w)
        variants.append(v2)
    variants.append(dict(base))
    variants.append({})
    return variants


def _synthesize_voice(
    voice: Any,
    text: str,
    wav_file: wave.Wave_write,
    length_scale: Optional[float],
    volume: Optional[float],
    noise_scale: Optional[float],
    noise_w: Optional[float],
    speaker_id: Optional[int] = None,
) -> None:
    errors: List[Exception] = []
    cfg = _make_synthesis_config(length_scale, volume, noise_scale, noise_w, speaker_id)

    if cfg is not None and hasattr(voice, "synthesize_wav"):
        try:
            voice.synthesize_wav(text, wav_file, syn_config=cfg)
            return
        except TypeError as exc:
            errors.append(exc)

    if hasattr(voice, "synthesize_wav"):
        for kwargs in _legacy_synth_kwargs(length_scale, volume, noise_scale, noise_w, speaker_id):
            try:
                voice.synthesize_wav(text, wav_file, **kwargs)
                return
            except TypeError as exc:
                errors.append(exc)

    if hasattr(voice, "synthesize"):
        for kwargs in _legacy_synth_kwargs(length_scale, volume, noise_scale, noise_w, speaker_id):
            try:
                voice.synthesize(text, wav_file, **kwargs)
                return
            except TypeError as exc:
                errors.append(exc)
        try:
            voice.synthesize(text, wav_file)
            return
        except Exception as exc:
            errors.append(exc)

    logger.error("Piper synthesis failed with all known APIs: %s", errors)
    raise APIError(500, "Piper synthesis failed.", code="synthesis_failed", error_type="server_error")


class PiperVoiceManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._cache: "OrderedDict[str, Any]" = OrderedDict()
        self._max_cache = max(1, _env_int("VOICE_CACHE_SIZE", 1))
        self._synth_lock = threading.Lock()
        self._last_used = time.time()

        if PIPER_IDLE_UNLOAD_SECONDS > 0:
            t = threading.Thread(target=self._watchdog, daemon=True)
            t.start()

    def _watchdog(self):
        while True:
            time.sleep(10)
            if PIPER_IDLE_UNLOAD_SECONDS <= 0:
                continue
            with self._lock:
                if self._cache and (time.time() - self._last_used) > PIPER_IDLE_UNLOAD_SECONDS:
                    logger.info("Unloading idle Piper voice cache to free memory")
                    self._cache.clear()
                    gc.collect()

    def clear(self):
        with self._lock:
            self._cache.clear()
            gc.collect()

    def get_voice(self, info: VoiceInfo):
        if not PIPER_AVAILABLE or _PiperVoice is None:
            raise APIError(
                501,
                "piper-tts is not installed on this server.",
                code="tts_unavailable",
                error_type="server_error",
            )

        with self._lock:
            self._last_used = time.time()
            voice = self._cache.get(info.id)
            if voice is not None:
                self._cache.move_to_end(info.id)
                return voice

            # If ASR model is loaded and memory is tight, unload it before loading Piper
            try:
                ASR.unload_if_loaded()
            except Exception:
                pass

            logger.info("Loading Piper voice %s from %s", info.id, info.path)
            try:
                try:
                    voice = _PiperVoice.load(str(info.path), config_path=str(info.config_path))
                except TypeError:
                    voice = _PiperVoice.load(str(info.path))
            except Exception:
                logger.exception("Failed to load Piper voice %s", info.id)
                raise APIError(
                    500,
                    f"Failed to load voice model '{info.id}'.",
                    code="voice_load_failed",
                    error_type="server_error",
                )

            try:
                if hasattr(voice, "config"):
                    setattr(voice.config, "num_threads", max(1, _env_int("PIPER_NUM_THREADS", 1)))
            except Exception:
                pass

            self._cache[info.id] = voice
            while len(self._cache) > self._max_cache:
                old_id, _old_voice = self._cache.popitem(last=False)
                logger.info("Evicting cached Piper voice %s", old_id)
            gc.collect()

            return voice

    def synthesize(
        self,
        info: VoiceInfo,
        text: str,
        *,
        speed: float = 1.0,
        volume: Optional[float] = None,
        noise_scale: Optional[float] = None,
        noise_w: Optional[float] = None,
        speaker_id: Optional[int] = None,
    ) -> bytes:
        voice = self.get_voice(info)
        speed = max(0.25, min(4.0, _safe_float(speed, 1.0)))
        length_scale = 1.0 / speed
        vol = DEFAULT_VOLUME if volume is None else max(0.0, min(2.0, _safe_float(volume, DEFAULT_VOLUME)))

        ns = None if noise_scale is None else max(0.0, min(1.5, _safe_float(noise_scale, DEFAULT_NOISE_SCALE)))
        nw = None if noise_w is None else max(0.0, min(1.5, _safe_float(noise_w, DEFAULT_NOISE_W)))

        with self._synth_lock:
            self._last_used = time.time()
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                _synthesize_voice(voice, text, wf, length_scale, vol, ns, nw, speaker_id)
            return buf.getvalue()


class VoiceRegistry:
    def __init__(self):
        self.voices: Dict[str, VoiceInfo] = {}
        self.aliases: Dict[str, str] = {}
        self.default_id: Optional[str] = None
        self._lock = threading.RLock()
        self._manager = PiperVoiceManager()

    @property
    def manager(self) -> PiperVoiceManager:
        return self._manager

    def scan(self) -> int:
        found: Dict[str, VoiceInfo] = {}

        for base in _model_dirs():
            if not base.exists():
                continue

            for onnx_path in sorted(base.rglob("*.onnx")):
                if any(part in SKIP_MODEL_DIRS for part in onnx_path.parts):
                    continue
                if onnx_path.name.endswith(".encoder.onnx") or onnx_path.name.endswith(".decoder.onnx"):
                    continue

                config_path = Path(str(onnx_path) + ".json")
                if not config_path.exists():
                    continue

                try:
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                except Exception:
                    logger.warning("Skipping invalid Piper config: %s", config_path)
                    continue

                voice_id = onnx_path.stem
                if voice_id in found:
                    continue

                found[voice_id] = _build_voice_info(voice_id, onnx_path, config_path, config)

        with self._lock:
            self.voices = found
            self.aliases = {}
            for voice_id, info in found.items():
                for alias in info.aliases:
                    self.aliases[alias.lower()] = voice_id

            self.default_id = None
            if DEFAULT_VOICE:
                if DEFAULT_VOICE in found:
                    self.default_id = DEFAULT_VOICE
                elif DEFAULT_VOICE.lower() in self.aliases:
                    self.default_id = self.aliases[DEFAULT_VOICE.lower()]

            if not self.default_id and found:
                self.default_id = sorted(found.keys())[0]

            self._manager.clear()

        logger.info("Discovered %d Piper voice(s): %s", len(found), sorted(found.keys()))
        return len(found)

    def _default(self) -> VoiceInfo:
        if not self.voices:
            raise APIError(
                503,
                "No Piper voice models are installed on this server.",
                code="no_voices",
                error_type="server_error",
            )
        if self.default_id and self.default_id in self.voices:
            return self.voices[self.default_id]
        return self.voices[sorted(self.voices.keys())[0]]

    def resolve(self, voice: Optional[Union[str, Dict[str, Any]]]) -> VoiceInfo:
        with self._lock:
            if isinstance(voice, dict):
                voice = voice.get("id")

            key = str(voice).strip() if voice is not None else ""

            if key:
                if key in self.voices:
                    return self.voices[key]

                low = key.lower()
                if low in self.aliases:
                    return self.voices[self.aliases[low]]

                if low in OPENAI_VOICE_ALIASES:
                    return self._default()

            return self._default()

    def resolve_google(self, name: Optional[str], language_code: Optional[str]) -> VoiceInfo:
        with self._lock:
            if not self.voices:
                raise APIError(
                    503,
                    "No Piper voice models are installed on this server.",
                    code="no_voices",
                    error_type="server_error",
                )

            if name:
                key = str(name).strip()
                if key in self.voices:
                    return self.voices[key]
                low = key.lower()
                if low in self.aliases:
                    return self.voices[self.aliases[low]]

            if language_code:
                info = self.find_by_language(language_code)
                if info is not None:
                    return info

            return self._default()

    def get(self, voice_id: str) -> VoiceInfo:
        with self._lock:
            if voice_id in self.voices:
                return self.voices[voice_id]
            low = str(voice_id).lower()
            if low in self.aliases:
                return self.voices[self.aliases[low]]
        raise APIError(
            404,
            f"Voice '{voice_id}' not found.",
            param="voice",
            code="voice_not_found",
        )

    def list_voices(self, language_code: Optional[str] = None) -> List[VoiceInfo]:
        with self._lock:
            all_voices = list(self.voices.values())

        if not language_code:
            return sorted(all_voices, key=lambda v: v.id)

        norm = str(language_code).strip().replace("-", "_").lower()
        if not norm:
            return sorted(all_voices, key=lambda v: v.id)

        prefix = norm.split("_")[0]
        filtered = [
            v for v in all_voices
            if v.language_code.lower() == norm or v.language_code.lower().startswith(prefix)
        ]
        return sorted(filtered, key=lambda v: v.id)

    def find_by_language(self, language_code: str) -> Optional[VoiceInfo]:
        candidates = self.list_voices(language_code)
        return candidates[0] if candidates else None


VOICES = VoiceRegistry()
VOICES.scan()


# ---------------------------------------------------------------------------
# Whisper / ASR (lazy import + idle unload)
# ---------------------------------------------------------------------------
class ASRManager:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()
        self._last_used = 0.0

        t = threading.Thread(target=self._watchdog, daemon=True)
        t.start()

    def _watchdog(self):
        while True:
            time.sleep(5)
            if ASR_IDLE_UNLOAD_SECONDS <= 0:
                continue
            with self._lock:
                if self._model is not None and (time.time() - self._last_used) > ASR_IDLE_UNLOAD_SECONDS:
                    logger.info("Unloading idle Whisper model to free memory")
                    self._model = None
                    gc.collect()

    def unload_if_loaded(self):
        with self._lock:
            if self._model is not None:
                logger.info("Unloading Whisper model to make room for Piper")
                self._model = None
                gc.collect()

    def get(self):
        if not ASR_AVAILABLE:
            if not _HAS_FASTER_WHISPER:
                raise APIError(
                    501,
                    "Transcription is not available: install faster-whisper.",
                    code="transcription_unavailable",
                    error_type="server_error",
                )
            raise APIError(
                501,
                "Transcription is disabled on this server.",
                code="transcription_disabled",
                error_type="server_error",
            )

        with self._lock:
            self._last_used = time.time()
            if self._model is None:
                # Lazy import so Whisper/faster-whisper code is never loaded if ASR is unused
                global WhisperModel
                if WhisperModel is None:
                    from faster_whisper import WhisperModel as _WM  # type: ignore
                    WhisperModel = _WM

                model_path = os.getenv("WHISPER_MODEL_PATH", "").strip()
                source = model_path if model_path else os.getenv("WHISPER_MODEL", "tiny").strip()
                device = os.getenv("WHISPER_DEVICE", "cpu").strip() or "cpu"
                compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8").strip() or "int8"

                logger.info("Loading Whisper model %s (device=%s, compute=%s)", source, device, compute_type)
                try:
                    self._model = WhisperModel(source, device=device, compute_type=compute_type)
                except Exception:
                    logger.exception("Failed to load Whisper model %s", source)
                    raise APIError(
                        500,
                        f"Failed to load Whisper model '{source}'.",
                        code="whisper_load_failed",
                        error_type="server_error",
                    )
            return self._model


ASR = ASRManager()


# ---------------------------------------------------------------------------
# Audio conversion (temp-file based to avoid pipe memory duplication)
# ---------------------------------------------------------------------------
def _ffmpeg_convert(wav_bytes: bytes, args: List[str], sample_rate: Optional[int] = None) -> bytes:
    if not FFMPEG_AVAILABLE:
        raise APIError(
            501,
            "ffmpeg is not installed on this server; this audio format is unavailable.",
            code="ffmpeg_unavailable",
            error_type="server_error",
        )

    in_path = None
    out_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="piper_in_", suffix=".wav", delete=False) as fin:
            fin.write(wav_bytes)
            in_path = fin.name

        with tempfile.NamedTemporaryFile(prefix="piper_out_", suffix=".bin", delete=False) as fout:
            out_path = fout.name

        cmd = [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-threads", "1",
            "-f", "wav",
            "-i", in_path,
        ]
        if sample_rate:
            cmd += ["-ar", str(int(sample_rate))]
        cmd += list(args)
        cmd += ["-threads", "1", out_path]

        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            raise APIError(
                500,
                "Audio conversion timed out.",
                code="audio_conversion_timeout",
                error_type="server_error",
            )

        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", "replace")[-1000:]
            logger.error("ffmpeg failed (%s): %s", proc.returncode, err)
            raise APIError(
                500,
                "Audio conversion failed.",
                code="audio_conversion_failed",
                error_type="server_error",
            )

        with open(out_path, "rb") as f:
            return f.read()
    finally:
        for p in (in_path, out_path):
            try:
                if p and os.path.exists(p):
                    os.unlink(p)
            except OSError:
                pass


def _wav_to_pcm(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.readframes(wf.getnframes())


AUDIO_FORMAT_CONFIG: Dict[str, Tuple[Optional[List[str]], str, str]] = {
    "mp3": (["-codec:a", "libmp3lame", "-q:a", "2", "-f", "mp3"], "audio/mpeg", "mp3"),
    "opus": (["-codec:a", "libopus", "-b:a", "64k", "-f", "ogg"], "audio/ogg", "ogg"),
    "aac": (["-codec:a", "aac", "-b:a", "128k", "-f", "adts"], "audio/aac", "aac"),
    "flac": (["-codec:a", "flac", "-f", "flac"], "audio/flac", "flac"),
    "wav": (["-codec:a", "pcm_s16le", "-f", "wav"], "audio/wav", "wav"),
    "pcm": (None, "audio/pcm", "pcm"),
    "mulaw": (["-codec:a", "pcm_mulaw", "-f", "mulaw"], "audio/basic", "mulaw"),
    "alaw": (["-codec:a", "pcm_alaw", "-f", "alaw"], "audio/x-alaw-basic", "alaw"),
}


def convert_audio(
    wav_bytes: bytes,
    fmt: str,
    *,
    sample_rate: Optional[int] = None,
) -> Tuple[bytes, str, str]:
    fmt = (fmt or "wav").lower()
    if fmt not in AUDIO_FORMAT_CONFIG:
        raise APIError(
            400,
            f"Unsupported audio format '{fmt}'.",
            param="response_format",
            code="invalid_response_format",
        )

    if fmt == "wav":
        if sample_rate and FFMPEG_AVAILABLE:
            args, media, ext = AUDIO_FORMAT_CONFIG["wav"]
            assert args is not None
            return _ffmpeg_convert(wav_bytes, args, sample_rate), media, ext
        return wav_bytes, "audio/wav", "wav"

    if fmt == "pcm":
        if sample_rate and FFMPEG_AVAILABLE:
            args, _media, _ext = AUDIO_FORMAT_CONFIG["wav"]
            assert args is not None
            wav_bytes = _ffmpeg_convert(wav_bytes, args, sample_rate)
        return _wav_to_pcm(wav_bytes), "audio/pcm", "pcm"

    args, media, ext = AUDIO_FORMAT_CONFIG[fmt]
    assert args is not None
    return _ffmpeg_convert(wav_bytes, args, sample_rate), media, ext


GOOGLE_ENCODING_TO_FORMAT = {
    "LINEAR16": "wav",
    "MP3": "mp3",
    "OGG_OPUS": "opus",
    "MULAW": "mulaw",
    "ALAW": "alaw",
    "PCM": "pcm",
}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class OpenAISpeechRequest(BaseModel):
    model: Optional[str] = "tts-1"
    input: str
    voice: Union[str, Dict[str, Any]] = "alloy"
    instructions: Optional[str] = None
    response_format: Optional[str] = "mp3"
    speed: Optional[float] = 1.0
    stream_format: Optional[str] = "audio"
    volume: Optional[float] = 1.0
    noise_scale: Optional[float] = None
    noise_w: Optional[float] = None
    speaker_id: Optional[int] = None


class SimpleTTSRequest(BaseModel):
    text: str
    model: Optional[str] = "tts-1"
    voice: Optional[str] = "zani"
    response_format: Optional[str] = "wav"
    speed: Optional[float] = 1.0
    volume: Optional[float] = 1.0
    noise_scale: Optional[float] = None
    noise_w: Optional[float] = None
    speaker_id: Optional[int] = None
    instructions: Optional[str] = None


class GoogleSynthesisInput(BaseModel):
    text: Optional[str] = None
    ssml: Optional[str] = None


class GoogleVoiceSelectionParams(BaseModel):
    languageCode: Optional[str] = None
    name: Optional[str] = None
    ssmlGender: Optional[str] = None


class GoogleAudioConfig(BaseModel):
    audioEncoding: str = "LINEAR16"
    speakingRate: float = 1.0
    pitch: float = 0.0
    volumeGainDb: float = 0.0
    sampleRateHertz: Optional[int] = None


class GoogleSynthesizeRequest(BaseModel):
    input: GoogleSynthesisInput
    voice: Optional[GoogleVoiceSelectionParams] = None
    audioConfig: Optional[GoogleAudioConfig] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _model_to_dict(model: Any) -> Dict[str, Any]:
    if model is None:
        return {}
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=True)
    return model.dict(exclude_none=True)


def _openai_voice_object(info: VoiceInfo) -> Dict[str, Any]:
    return {
        "id": info.id,
        "object": "voice",
        "name": info.name,
        "language": info.language_code,
        "language_name": info.language_name,
        "gender": info.gender.lower(),
        "sample_rate": info.sample_rate,
        "quality": info.quality,
        "num_speakers": info.num_speakers,
        "preview_url": None,
    }


def _google_voice_object(info: VoiceInfo) -> Dict[str, Any]:
    return {
        "languageCodes": [info.language_code.replace("_", "-")],
        "name": info.id,
        "ssmlGender": info.gender.upper(),
        "naturalSampleRateHertz": info.sample_rate,
    }


CREATED_AT = int(time.time())


def _model_objects() -> List[Dict[str, Any]]:
    models: List[Dict[str, Any]] = []

    for model_id in TTS_MODEL_IDS:
        models.append({
            "id": model_id,
            "object": "model",
            "created": CREATED_AT,
            "owned_by": "piper" if model_id == "piper-tts" else "openai",
        })

    for info in VOICES.list_voices():
        models.append({
            "id": info.id,
            "object": "model",
            "created": CREATED_AT,
            "owned_by": "piper",
            "voice": True,
        })

    if ASR_AVAILABLE:
        for model_id in ASR_MODEL_IDS:
            models.append({
                "id": model_id,
                "object": "model",
                "created": CREATED_AT,
                "owned_by": "openai",
            })

    return models


def _find_model(model_id: str) -> Optional[Dict[str, Any]]:
    for obj in _model_objects():
        if obj.get("id") == model_id:
            return obj
    return None


def _strip_ssml(ssml: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(ssml or ""))
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _srt_time(seconds: float) -> str:
    ms = max(0, int(round(_safe_float(seconds) * 1000)))
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _vtt_time(seconds: float) -> str:
    ms = max(0, int(round(_safe_float(seconds) * 1000)))
    hours, ms = divmod(ms, 3600000)
    minutes, ms = divmod(ms, 60000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _format_srt(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for index, seg in enumerate(segments, start=1):
        start = _srt_time(seg.get("start", 0))
        end = _srt_time(seg.get("end", 0))
        text = str(seg.get("text", "")).strip()
        lines.append(f"{index}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def _format_vtt(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = ["WEBVTT", ""]
    for seg in segments:
        start = _vtt_time(seg.get("start", 0))
        end = _vtt_time(seg.get("end", 0))
        text = str(seg.get("text", "")).strip()
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Piper-compatible Audio API",
    version=APP_VERSION,
    description="OpenAI + Google compatible TTS/ASR gateway backed by Piper and Whisper.",
)

cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins or ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(APIError)
async def api_error_handler(request: Request, exc: APIError):
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_content(
            request.url.path,
            exc.status_code,
            exc.message,
            param=exc.param,
            code=exc.code,
            error_type=exc.error_type,
            google_status=exc.google_status,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = ".".join(str(x) for x in first.get("loc", []))
    msg = str(first.get("msg", "Invalid request"))
    param = loc or None

    if _is_google_path(request.url.path):
        message = f"Invalid value at '{param}': {msg}" if param else msg
    else:
        message = f"Invalid value for '{param}': {msg}" if param else msg

    return JSONResponse(
        status_code=400,
        content=_error_content(
            request.url.path,
            400,
            message,
            param=param,
            code="invalid_request_error",
        ),
    )


@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    status = int(exc.status_code)
    message = str(exc.detail) if exc.detail else "HTTP error"
    if status == 404:
        message = f"Not found: {request.url.path}"
    return JSONResponse(
        status_code=status,
        content=_error_content(
            request.url.path,
            status,
            message,
            code="not_found" if status == 404 else None,
        ),
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error")
    return JSONResponse(
        status_code=500,
        content=_error_content(
            request.url.path,
            500,
            "Internal server error.",
            code="internal_error",
            error_type="server_error",
        ),
    )


# ---------------------------------------------------------------------------
# Service info / health
# ---------------------------------------------------------------------------
@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {
        "service": "piper-compatible-audio-api",
        "version": APP_VERSION,
        "model": TTS_MODEL,
        "endpoints": {
            "openai_speech": ["/v1/audio/speech", "/audio/speech"],
            "openai_transcriptions": ["/v1/audio/transcriptions", "/audio/transcriptions"],
            "openai_models": ["/v1/models", "/models", "/v1/audio/models"],
            "openai_voices": ["/v1/audio/voices", "/v1/audio/voices/{voice_id}"],
            "google_tts": ["/v1/text:synthesize", "/text:synthesize"],
            "google_voices": ["/v1/voices", "/voices"],
            "simple_tts": ["/synthesize"],
            "health": ["/health", "/v1/health"],
        },
    }


app.add_api_route("/v1", root, methods=["GET", "HEAD"], include_in_schema=False)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "piper-compatible-audio-api",
        "version": APP_VERSION,
        "model": TTS_MODEL,
        "tts": {
            "available": PIPER_AVAILABLE,
            "model": TTS_MODEL,
        },
        "piper": {
            "available": PIPER_AVAILABLE,
            "voices": len(VOICES.voices),
            "default_voice": VOICES.default_id,
            "ffmpeg": FFMPEG_AVAILABLE,
            "model": TTS_MODEL,
        },
        "asr": {
            "available": ASR_AVAILABLE,
            "enabled": ENABLE_ASR,
            "model": (os.getenv("WHISPER_MODEL", "tiny") if ASR_AVAILABLE else None),
        },
        "auth_required": bool(API_KEY),
    }


app.add_api_route("/v1/health", health, methods=["GET", "HEAD"], include_in_schema=False)


# ---------------------------------------------------------------------------
# OpenAI models
# ---------------------------------------------------------------------------
@app.get("/v1/models", dependencies=[Depends(verify_api_key)])
async def openai_models():
    return {"object": "list", "data": _model_objects()}


app.add_api_route("/models", openai_models, methods=["GET"], include_in_schema=False, dependencies=[Depends(verify_api_key)])
app.add_api_route("/v1/audio/models", openai_models, methods=["GET"], include_in_schema=False, dependencies=[Depends(verify_api_key)])


@app.get("/v1/models/{model_id}", dependencies=[Depends(verify_api_key)])
async def openai_model(model_id: str):
    obj = _find_model(model_id)
    if obj is None:
        raise APIError(
            404,
            f"The model '{model_id}' does not exist.",
            param="model",
            code="model_not_found",
        )
    return obj


app.add_api_route("/models/{model_id}", openai_model, methods=["GET"], include_in_schema=False, dependencies=[Depends(verify_api_key)])


# ---------------------------------------------------------------------------
# OpenAI / custom voices
# ---------------------------------------------------------------------------
@app.get("/v1/audio/voices", dependencies=[Depends(verify_api_key)])
async def openai_list_voices():
    return {
        "object": "list",
        "data": [_openai_voice_object(v) for v in VOICES.list_voices()],
    }


@app.get("/v1/audio/voices/{voice_id}", dependencies=[Depends(verify_api_key)])
async def openai_get_voice(voice_id: str):
    info = VOICES.get(voice_id)
    return _openai_voice_object(info)


@app.post("/v1/audio/voices/refresh", dependencies=[Depends(verify_api_key)])
async def refresh_voices():
    count = VOICES.scan()
    return {
        "object": "list",
        "data": [_openai_voice_object(v) for v in VOICES.list_voices()],
        "count": count,
    }


# ---------------------------------------------------------------------------
# OpenAI speech
# ---------------------------------------------------------------------------
async def _openai_speech(req: OpenAISpeechRequest) -> Response:
    text = str(req.input or "").strip()
    if not text:
        raise APIError(400, "The input field cannot be empty.", param="input", code="empty_input")
    if len(text) > MAX_INPUT_CHARS:
        raise APIError(
            400,
            f"Input is too long: maximum is {MAX_INPUT_CHARS} characters.",
            param="input",
            code="input_too_long",
        )

    # Any model string is accepted (tts-1, tiny, piper-tts, ...)
    voice_info = VOICES.resolve(req.voice)

    speed = _safe_float(req.speed, 1.0)
    if not (0.25 <= speed <= 4.0):
        raise APIError(
            400,
            "speed must be between 0.25 and 4.0.",
            param="speed",
            code="invalid_speed",
        )

    volume = _safe_float(req.volume, DEFAULT_VOLUME) if req.volume is not None else DEFAULT_VOLUME
    volume = max(0.0, min(2.0, volume))

    noise_scale = None
    if req.noise_scale is not None:
        noise_scale = max(0.0, min(1.5, _safe_float(req.noise_scale, DEFAULT_NOISE_SCALE)))

    noise_w = None
    if req.noise_w is not None:
        noise_w = max(0.0, min(1.5, _safe_float(req.noise_w, DEFAULT_NOISE_W)))

    speaker_id = req.speaker_id
    if speaker_id is not None:
        speaker_id = int(speaker_id)
        if speaker_id < 0:
            speaker_id = None

    fmt = str(req.response_format or "mp3").strip().lower()
    if fmt not in {"mp3", "opus", "aac", "flac", "wav", "pcm"}:
        raise APIError(
            400,
            f"Unsupported response_format '{fmt}'. Supported: mp3, opus, aac, flac, wav, pcm.",
            param="response_format",
            code="invalid_response_format",
        )

    stream_format = str(req.stream_format or "audio").strip().lower()
    if stream_format not in {"audio", "sse"}:
        raise APIError(
            400,
            "stream_format must be 'audio' or 'sse'.",
            param="stream_format",
            code="invalid_stream_format",
        )

    wav_bytes = await asyncio.to_thread(
        VOICES.manager.synthesize,
        voice_info,
        text,
        speed=speed,
        volume=volume,
        noise_scale=noise_scale,
        noise_w=noise_w,
        speaker_id=speaker_id,
    )

    sample_rate: Optional[int] = None
    if fmt == "pcm" and OPENAI_PCM_SAMPLE_RATE > 0:
        sample_rate = OPENAI_PCM_SAMPLE_RATE
    elif fmt == "wav" and OPENAI_WAV_SAMPLE_RATE > 0:
        sample_rate = OPENAI_WAV_SAMPLE_RATE

    # Fast path: WAV without resampling returns directly without ffmpeg
    audio_bytes, media_type, ext = convert_audio(wav_bytes, fmt, sample_rate=sample_rate)

    if stream_format == "sse":
        b64 = base64.b64encode(audio_bytes).decode("ascii")

        async def event_stream():
            chunk_size = 32768
            for i in range(0, len(b64), chunk_size):
                chunk = b64[i:i + chunk_size]
                yield "data: " + json.dumps({
                    "type": "speech.audio.delta",
                    "audio": chunk,
                }) + "\n\n"
                await asyncio.sleep(0)
            yield "data: " + json.dumps({"type": "speech.audio.done"}) + "\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return Response(
        content=audio_bytes,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="speech.{ext}"',
        },
    )


@app.post("/v1/audio/speech", dependencies=[Depends(verify_api_key)])
async def openai_speech(req: OpenAISpeechRequest):
    return await _openai_speech(req)


app.add_api_route(
    "/audio/speech",
    openai_speech,
    methods=["POST"],
    include_in_schema=False,
    dependencies=[Depends(verify_api_key)],
)


# ---------------------------------------------------------------------------
# Simple /synthesize shim
# ---------------------------------------------------------------------------
@app.post("/synthesize", dependencies=[Depends(verify_api_key)])
async def simple_synthesize(req: SimpleTTSRequest):
    return await _openai_speech(
        OpenAISpeechRequest(
            model=req.model or TTS_MODEL,
            input=req.text,
            voice=req.voice or "zani",
            response_format=req.response_format or "wav",
            speed=req.speed if req.speed is not None else 1.0,
            volume=req.volume if req.volume is not None else 1.0,
            noise_scale=req.noise_scale,
            noise_w=req.noise_w,
            speaker_id=req.speaker_id,
            stream_format="audio",
            instructions=req.instructions,
        )
    )


# ---------------------------------------------------------------------------
# OpenAI Whisper-compatible transcriptions
# ---------------------------------------------------------------------------
def _transcribe_to_result(
    path: str,
    language: Optional[str],
    prompt: Optional[str],
    temperature: Optional[float],
    word_timestamps: bool,
) -> Dict[str, Any]:
    model = ASR.get()

    lang = (language or "").strip().lower() or None
    if lang in WHISPER_LANG_ALIASES:
        lang = WHISPER_LANG_ALIASES[lang]

    try:
        segments_iter, info = model.transcribe(
            path,
            language=lang,
            task="transcribe",
            initial_prompt=prompt,
            temperature=_safe_float(temperature, 0.0) if temperature is not None else 0.0,
            word_timestamps=bool(word_timestamps),
            vad_filter=False,
            beam_size=5,
        )
    except Exception:
        logger.exception("Whisper transcription failed")
        raise APIError(
            500,
            "Transcription failed.",
            code="transcription_failed",
            error_type="server_error",
        )

    raw_segments: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    all_words: List[Dict[str, Any]] = []

    for index, seg in enumerate(segments_iter):
        seg_text = str(getattr(seg, "text", "") or "").strip()
        if seg_text:
            text_parts.append(seg_text)

        seg_dict: Dict[str, Any] = {
            "id": _safe_int(getattr(seg, "id", index), index),
            "seek": _safe_int(getattr(seg, "seek", 0), 0),
            "start": _safe_float(getattr(seg, "start", 0.0), 0.0),
            "end": _safe_float(getattr(seg, "end", 0.0), 0.0),
            "text": seg_text,
            "tokens": list(getattr(seg, "tokens", []) or []),
            "temperature": _safe_float(getattr(seg, "temperature", temperature), 0.0),
            "avg_logprob": _safe_float(getattr(seg, "avg_logprob", 0.0), 0.0),
            "compression_ratio": _safe_float(getattr(seg, "compression_ratio", 1.0), 1.0),
            "no_speech_prob": _safe_float(getattr(seg, "no_speech_prob", 0.0), 0.0),
        }

        words = getattr(seg, "words", None)
        if word_timestamps and words:
            seg_words: List[Dict[str, Any]] = []
            for w in words:
                item = {
                    "word": str(getattr(w, "word", "") or ""),
                    "start": _safe_float(getattr(w, "start", 0.0), 0.0),
                    "end": _safe_float(getattr(w, "end", 0.0), 0.0),
                    "probability": _safe_float(getattr(w, "probability", 0.0), 0.0),
                }
                seg_words.append(item)
                all_words.append(item)
            seg_dict["words"] = seg_words

        raw_segments.append(seg_dict)

    duration = _safe_float(getattr(info, "duration", 0.0), 0.0)
    if duration <= 0 and raw_segments:
        duration = max(_safe_float(s.get("end", 0.0), 0.0) for s in raw_segments)

    return {
        "text": " ".join(text_parts).strip(),
        "segments": raw_segments,
        "language": getattr(info, "language", None),
        "duration": duration,
        "words": all_words,
    }


async def _openai_transcriptions(
    file: UploadFile,
    model: str,
    language: Optional[str],
    prompt: Optional[str],
    response_format: str,
    temperature: Optional[float],
    granularities: List[str],
) -> Response:
    fmt = str(response_format or "json").strip().lower()
    if fmt not in {"json", "text", "srt", "vtt", "verbose_json", "diarized_json"}:
        raise APIError(
            400,
            f"Unsupported response_format '{fmt}'.",
            param="response_format",
            code="invalid_response_format",
        )

    if fmt == "diarized_json":
        raise APIError(
            400,
            "diarized_json is not supported by this server.",
            param="response_format",
            code="unsupported_response_format",
        )

    try:
        content = await file.read(MAX_UPLOAD_BYTES + 1)
    except Exception:
        raise APIError(400, "Failed to read uploaded audio file.", param="file", code="file_read_error")

    if not content:
        raise APIError(400, "Uploaded audio file is empty.", param="file", code="empty_file")

    if len(content) > MAX_UPLOAD_BYTES:
        raise APIError(
            413,
            f"Audio file is too large. Maximum is {MAX_UPLOAD_BYTES} bytes.",
            param="file",
            code="file_too_large",
        )

    suffix = Path(file.filename or "audio.wav").suffix.lower()
    allowed_suffixes = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}
    if suffix not in allowed_suffixes:
        suffix = ".wav"

    normalized_granularities = {str(g).strip().lower() for g in (granularities or [])}
    word_timestamps = "word" in normalized_granularities

    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            tmp_file.write(content)

        result = await asyncio.to_thread(
            _transcribe_to_result,
            tmp_path,
            language,
            prompt,
            temperature,
            word_timestamps,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    if fmt == "text":
        return PlainTextResponse(content=result["text"], media_type="text/plain")

    if fmt == "srt":
        return PlainTextResponse(content=_format_srt(result["segments"]), media_type="text/plain")

    if fmt == "vtt":
        return PlainTextResponse(content=_format_vtt(result["segments"]), media_type="text/plain")

    if fmt == "verbose_json":
        payload: Dict[str, Any] = {
            "task": "transcribe",
            "language": result.get("language"),
            "duration": result.get("duration", 0.0),
            "text": result.get("text", ""),
            "segments": result.get("segments", []),
        }
        if word_timestamps:
            payload["words"] = result.get("words", [])
        return JSONResponse(payload)

    return JSONResponse({"text": result.get("text", "")})


@app.post("/v1/audio/transcriptions", dependencies=[Depends(verify_api_key)])
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
    timestamp_granularities: Optional[List[str]] = Form(None),
    timestamp_granularities_bracket: Optional[List[str]] = Form(None, alias="timestamp_granularities[]"),
):
    granularities: List[str] = []
    if timestamp_granularities:
        granularities.extend(timestamp_granularities)
    if timestamp_granularities_bracket:
        granularities.extend(timestamp_granularities_bracket)

    return await _openai_transcriptions(
        file=file,
        model=model,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        granularities=granularities,
    )


app.add_api_route(
    "/audio/transcriptions",
    openai_transcriptions,
    methods=["POST"],
    include_in_schema=False,
    dependencies=[Depends(verify_api_key)],
)


# ---------------------------------------------------------------------------
# Google Cloud TTS: voices
# ---------------------------------------------------------------------------
def _google_voices_response(language_code: Optional[str]) -> Dict[str, Any]:
    return {
        "voices": [_google_voice_object(v) for v in VOICES.list_voices(language_code)]
    }


@app.get("/v1/voices", dependencies=[Depends(verify_api_key)])
async def google_list_voices(languageCode: Optional[str] = None):
    return _google_voices_response(languageCode)


@app.get("/voices", dependencies=[Depends(verify_api_key)], include_in_schema=False)
async def google_list_voices_alias(languageCode: Optional[str] = None):
    return _google_voices_response(languageCode)


# ---------------------------------------------------------------------------
# Google Cloud TTS: text:synthesize
# ---------------------------------------------------------------------------
async def _google_synthesize(req: GoogleSynthesizeRequest) -> Dict[str, Any]:
    if req.input.text is not None:
        text = str(req.input.text).strip()
    elif req.input.ssml is not None:
        text = _strip_ssml(req.input.ssml)
    else:
        raise APIError(
            400,
            "input.text or input.ssml is required.",
            param="input",
            code="invalid_input",
            google_status="INVALID_ARGUMENT",
        )

    if not text:
        raise APIError(
            400,
            "The input text is empty.",
            param="input.text",
            code="empty_input",
            google_status="INVALID_ARGUMENT",
        )

    if len(text) > GOOGLE_MAX_INPUT_CHARS:
        raise APIError(
            400,
            f"Input is too long: maximum is {GOOGLE_MAX_INPUT_CHARS} characters.",
            param="input.text",
            code="input_too_long",
            google_status="INVALID_ARGUMENT",
        )

    voice_name = req.voice.name if req.voice else None
    language_code = req.voice.languageCode if req.voice else None
    voice_info = VOICES.resolve_google(voice_name, language_code)

    audio_config = req.audioConfig or GoogleAudioConfig()
    encoding = str(audio_config.audioEncoding or "LINEAR16").strip().upper()
    if encoding not in GOOGLE_ENCODING_TO_FORMAT:
        raise APIError(
            400,
            f"Unsupported audioEncoding '{encoding}'. Supported: {', '.join(GOOGLE_ENCODING_TO_FORMAT.keys())}.",
            param="audioConfig.audioEncoding",
            code="invalid_audio_encoding",
            google_status="INVALID_ARGUMENT",
        )

    speed = _safe_float(audio_config.speakingRate, 1.0)
    if not (0.25 <= speed <= 4.0):
        raise APIError(
            400,
            "audioConfig.speakingRate must be between 0.25 and 4.0.",
            param="audioConfig.speakingRate",
            code="invalid_speaking_rate",
            google_status="INVALID_ARGUMENT",
        )

    volume_gain_db = _safe_float(audio_config.volumeGainDb, 0.0)
    volume = max(0.0, min(2.0, 10.0 ** (volume_gain_db / 20.0)))

    sample_rate = None
    if audio_config.sampleRateHertz:
        sample_rate = _safe_int(audio_config.sampleRateHertz, 0)
        if sample_rate <= 0 or sample_rate > 192000:
            raise APIError(
                400,
                "audioConfig.sampleRateHertz must be between 1 and 192000.",
                param="audioConfig.sampleRateHertz",
                code="invalid_sample_rate",
                google_status="INVALID_ARGUMENT",
            )

    wav_bytes = await asyncio.to_thread(
        VOICES.manager.synthesize,
        voice_info,
        text,
        speed=speed,
        volume=volume,
    )

    fmt = GOOGLE_ENCODING_TO_FORMAT[encoding]
    audio_bytes, _media_type, _ext = convert_audio(wav_bytes, fmt, sample_rate=sample_rate)

    response_audio_config = _model_to_dict(audio_config)
    response_audio_config["audioEncoding"] = encoding
    if sample_rate:
        response_audio_config["sampleRateHertz"] = int(sample_rate)

    return {
        "audioContent": base64.b64encode(audio_bytes).decode("ascii"),
        "audioConfig": response_audio_config,
    }


@app.post("/v1/text:synthesize", dependencies=[Depends(verify_api_key)])
async def google_text_synthesize(req: GoogleSynthesizeRequest):
    return await _google_synthesize(req)


@app.post("/text:synthesize", dependencies=[Depends(verify_api_key)], include_in_schema=False)
async def google_text_synthesize_alias(req: GoogleSynthesizeRequest):
    return await _google_synthesize(req)
