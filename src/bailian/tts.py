from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

import dashscope
from dashscope.audio.tts_v2 import AudioFormat, SpeechSynthesizer
from livekit.agents import APIConnectionError, APIConnectOptions, tts
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS


@dataclass
class _TTSOptions:
    api_key: str
    model: str
    voice: str
    base_url: str
    sample_rate: int = 24000


class BailianTTS(tts.TTS):
    """CosyVoice adapter that returns raw 24 kHz mono PCM to LiveKit."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "cosyvoice-v3-flash",
        voice: str = "longanyang",
        base_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
    ) -> None:
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self._opts = _TTSOptions(
            api_key=api_key,
            model=model,
            voice=voice,
            base_url=base_url,
        )

    @property
    def model(self) -> str:
        return self._opts.model

    @property
    def provider(self) -> str:
        return "Alibaba Cloud Model Studio"

    def synthesize(
        self,
        text: str,
        *,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> BailianChunkedStream:
        return BailianChunkedStream(
            tts=self,
            text=text,
            conn_options=conn_options,
        )

    async def aclose(self) -> None:
        return None


class BailianChunkedStream(tts.ChunkedStream):
    def __init__(
        self,
        *,
        tts: BailianTTS,
        text: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(
            tts=tts,
            input_text=text,
            conn_options=conn_options,
        )
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        if not self._input_text.strip():
            output_emitter.initialize(
                request_id="empty",
                sample_rate=self._opts.sample_rate,
                num_channels=1,
                mime_type="audio/pcm",
            )
            return

        try:
            audio, request_id = await asyncio.to_thread(self._synthesize_pcm)
        except Exception as exc:
            raise APIConnectionError(f"Bailian TTS request failed: {exc}") from exc

        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._opts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        if audio:
            output_emitter.push(audio)

    def _synthesize_pcm(self) -> tuple[bytes, str]:
        dashscope.api_key = self._opts.api_key
        synthesizer = SpeechSynthesizer(
            model=self._opts.model,
            voice=self._opts.voice,
            format=AudioFormat.PCM_24000HZ_MONO_16BIT,
            url=self._opts.base_url,
        )
        timeout_ms = max(1000, int(self._conn_options.timeout * 1000))
        audio = synthesizer.call(self._input_text, timeout_millis=timeout_ms)
        request_id = synthesizer.get_last_request_id()
        if not audio:
            raise RuntimeError("CosyVoice returned no audio")
        return audio, request_id
