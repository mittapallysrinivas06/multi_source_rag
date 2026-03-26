from __future__ import annotations

"""
ingestors/youtube_ingestor.py — YouTube → Audio → ASR → Document pipeline.

Flow (mirrors the top row of the architecture diagram):
  YouTube URL
    → yt-dlp  (extract audio as .wav)
    → Hugging Face Whisper ASR model
    → list[Document] with transcript text + timestamps

Dependencies:
    pip install yt-dlp transformers torch soundfile langchain-core
"""

import os
import tempfile
from typing import Any

import soundfile as sf
from langchain_core.documents import Document
from transformers import pipeline as hf_pipeline

from config import settings
from ingestors.base import BaseIngestor
from utils.logger import get_logger

log = get_logger(__name__)


class YouTubeIngestor(BaseIngestor):
    """
    Ingest audio from a YouTube video and transcribe it using Whisper.

    Parameters
    ----------
    asr_model : str, optional
        HuggingFace model ID for the ASR pipeline.
        Defaults to ``settings.huggingface.asr_model`` (``openai/whisper-base``).
    device : str, optional
        Torch device string, e.g. ``"cpu"``, ``"cuda"``, ``"mps"``.
    chunk_length_s : int
        Audio chunk size fed to Whisper (seconds). Larger = more context.
    """

    source_type = "youtube"

    def __init__(
        self,
        asr_model: str | None = None,
        device: str | None = None,
        chunk_length_s: int = 30,
    ) -> None:
        self.asr_model = asr_model or settings.huggingface.asr_model
        self.device = device or settings.huggingface.device
        self.chunk_length_s = chunk_length_s
        self._asr: Any = None  # lazy-loaded

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, url: str, **kwargs: Any) -> list[Document]:  # type: ignore[override]
        """
        Download audio from *url* and return a single Document containing
        the full transcript.  The document metadata includes:

        - ``source``      : the original YouTube URL
        - ``source_type`` : ``"youtube"``
        - ``audio_path``  : path to the temporary .wav file (cleaned up)
        """
        log.info("Downloading audio from YouTube", extra={"url": url})
        audio_path = self._download_audio(url)

        log.info("Transcribing audio with Whisper", extra={"model": self.asr_model})
        transcript = self._transcribe(audio_path)

        # Clean up temp file
        try:
            os.remove(audio_path)
        except OSError:
            pass

        doc = Document(
            page_content=transcript,
            metadata={"source": url, "source_type": self.source_type},
        )
        return [doc]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _download_audio(self, url: str) -> str:
        """Use yt-dlp to download and convert audio to a mono 16 kHz WAV file."""
        import yt_dlp  # noqa: PLC0415

        tmp_dir = settings.tmp_dir
        os.makedirs(tmp_dir, exist_ok=True)
        output_template = os.path.join(tmp_dir, "%(id)s.%(ext)s")

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": output_template,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192",
                }
            ],
            "quiet": True,
            "no_warnings": True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            video_id = info.get("id", "audio")

        wav_path = os.path.join(tmp_dir, f"{video_id}.wav")
        log.debug("Audio saved to %s", wav_path)
        return wav_path

    def _transcribe(self, audio_path: str) -> str:
        """Run Whisper inference and return the full transcript string."""
        if self._asr is None:
            log.info("Loading Whisper model '%s' on device '%s'", self.asr_model, self.device)
            self._asr = hf_pipeline(
                "automatic-speech-recognition",
                model=self.asr_model,
                device=self.device,
                chunk_length_s=self.chunk_length_s,
                stride_length_s=5,
                return_timestamps=False,
            )

        # Read audio and pass as numpy array (avoids librosa dependency)
        data, sample_rate = sf.read(audio_path)
        if data.ndim > 1:
            data = data.mean(axis=1)  # stereo → mono

        result = self._asr({"sampling_rate": sample_rate, "raw": data})
        return result["text"].strip()  # type: ignore[index]
