from __future__ import annotations

import asyncio
import base64
import json
import uuid
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import aiohttp
from livekit import rtc
from livekit.agents import APIConnectionError, APIConnectOptions, stt
from livekit.agents.types import (
    DEFAULT_API_CONNECT_OPTIONS,
    NOT_GIVEN,
    NotGivenOr,
)
from livekit.agents.utils import AudioBuffer, is_given


def _event_id() -> str:
    return f"event_{uuid.uuid4().hex}"


def build_realtime_url(base_url: str, model: str) -> str:
    """Add or replace the model query parameter on a Bailian realtime URL."""
    parts = urlsplit(base_url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["model"] = model
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


def asr_message_to_events(
    message: dict[str, object], *, default_language: str
) -> list[stt.SpeechEvent]:
    """Convert Bailian Qwen-ASR server events into LiveKit speech events."""
    event_type = str(message.get("type", ""))
    request_id = str(message.get("event_id", message.get("item_id", "")))
    language = str(message.get("language") or default_language)

    if event_type == "input_audio_buffer.speech_started":
        return [
            stt.SpeechEvent(
                type=stt.SpeechEventType.START_OF_SPEECH,
                request_id=request_id,
            )
        ]

    if event_type == "input_audio_buffer.speech_stopped":
        return [
            stt.SpeechEvent(
                type=stt.SpeechEventType.END_OF_SPEECH,
                request_id=request_id,
            )
        ]

    if event_type == "conversation.item.input_audio_transcription.text":
        text = f"{message.get('text', '')}{message.get('stash', '')}".strip()
        if not text:
            return []
        return [
            stt.SpeechEvent(
                type=stt.SpeechEventType.INTERIM_TRANSCRIPT,
                request_id=request_id,
                alternatives=[stt.SpeechData(language=language, text=text)],
            )
        ]

    if event_type == "conversation.item.input_audio_transcription.completed":
        text = str(message.get("transcript", "")).strip()
        if not text:
            return []
        return [
            stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                request_id=request_id,
                alternatives=[stt.SpeechData(language=language, text=text)],
            )
        ]

    return []


class BailianSTT(stt.STT):
    """Streaming Qwen-ASR-Realtime adapter for LiveKit Agents."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "qwen3-asr-flash-realtime",
        base_url: str = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime",
        language: str = "zh",
        vad_threshold: float = 0.2,
        silence_duration_ms: int = 800,
    ) -> None:
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=True,
                offline_recognize=False,
            )
        )
        self._api_key = api_key
        self._model = model
        self._base_url = base_url
        self._language = language
        self._vad_threshold = vad_threshold
        self._silence_duration_ms = silence_duration_ms

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "Alibaba Cloud Model Studio"

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions,
    ) -> stt.SpeechEvent:
        raise NotImplementedError("BailianSTT supports streaming recognition only")

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> BailianRecognizeStream:
        selected_language = language if is_given(language) else self._language
        return BailianRecognizeStream(
            stt=self,
            language=str(selected_language),
            conn_options=conn_options,
        )


class BailianRecognizeStream(stt.RecognizeStream):
    def __init__(
        self,
        *,
        stt: BailianSTT,
        language: str,
        conn_options: APIConnectOptions,
    ) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=16000)
        self._bailian_stt = stt
        self._language = language
        self._audio_duration_since_usage = 0.0

    async def _run(self) -> None:
        url = build_realtime_url(
            self._bailian_stt._base_url,
            self._bailian_stt._model,
        )
        headers = {"Authorization": f"Bearer {self._bailian_stt._api_key}"}
        timeout = aiohttp.ClientTimeout(
            total=None,
            sock_connect=self._conn_options.timeout,
            sock_read=None,
        )

        try:
            async with (
                aiohttp.ClientSession(timeout=timeout) as session,
                session.ws_connect(url, headers=headers, heartbeat=20) as ws,
            ):
                await ws.send_json(
                    {
                        "type": "session.update",
                        "event_id": _event_id(),
                        "session": {
                            "input_audio_format": "pcm",
                            "sample_rate": 16000,
                            "input_audio_transcription": {
                                "language": self._language,
                            },
                            "turn_detection": {
                                "type": "server_vad",
                                "threshold": self._bailian_stt._vad_threshold,
                                "silence_duration_ms": (
                                    self._bailian_stt._silence_duration_ms
                                ),
                            },
                        },
                    }
                )

                send_task = asyncio.create_task(self._send_audio(ws))
                receive_task = asyncio.create_task(self._receive_events(ws))
                try:
                    await asyncio.gather(send_task, receive_task)
                finally:
                    for task in (send_task, receive_task):
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(
                        send_task,
                        receive_task,
                        return_exceptions=True,
                    )
        except asyncio.CancelledError:
            raise
        except aiohttp.WSServerHandshakeError as exc:
            raise APIConnectionError(
                f"Bailian ASR WebSocket handshake failed: HTTP {exc.status}"
            ) from exc
        except aiohttp.ClientError as exc:
            raise APIConnectionError(f"Bailian ASR connection failed: {exc}") from exc

    async def _send_audio(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for item in self._input_ch:
            if isinstance(item, self._FlushSentinel):
                continue
            if not isinstance(item, rtc.AudioFrame):
                continue
            if item.num_channels != 1:
                raise APIConnectionError("Bailian ASR requires mono PCM audio")

            self._audio_duration_since_usage += item.duration
            audio = base64.b64encode(item.data.tobytes()).decode("ascii")
            await ws.send_json(
                {
                    "type": "input_audio_buffer.append",
                    "event_id": _event_id(),
                    "audio": audio,
                }
            )

        await ws.send_json(
            {
                "type": "session.finish",
                "event_id": _event_id(),
            }
        )

    async def _receive_events(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        async for raw in ws:
            if raw.type == aiohttp.WSMsgType.TEXT:
                message = json.loads(raw.data)
                event_type = str(message.get("type", ""))
                if event_type in {
                    "error",
                    "conversation.item.input_audio_transcription.failed",
                }:
                    error = message.get("error") or {}
                    detail = (
                        error.get("message", str(error))
                        if isinstance(error, dict)
                        else str(error)
                    )
                    raise APIConnectionError(f"Bailian ASR error: {detail}")

                for event in asr_message_to_events(
                    message,
                    default_language=self._language,
                ):
                    self._event_ch.send_nowait(event)
                    if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT:
                        self._event_ch.send_nowait(
                            stt.SpeechEvent(
                                type=stt.SpeechEventType.RECOGNITION_USAGE,
                                request_id=event.request_id,
                                recognition_usage=stt.RecognitionUsage(
                                    audio_duration=self._audio_duration_since_usage
                                ),
                            )
                        )
                        self._audio_duration_since_usage = 0.0

                if event_type == "session.finished":
                    return
            elif raw.type == aiohttp.WSMsgType.ERROR:
                raise APIConnectionError(
                    f"Bailian ASR WebSocket error: {ws.exception()}"
                )
            elif raw.type in {
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSED,
            }:
                return
