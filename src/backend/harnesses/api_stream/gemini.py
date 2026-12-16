"""A single Gemini Live connection per application session with explicit turn boundaries."""
import asyncio
import base64
import io
import os
from collections import deque
import json
import wave

from websockets.asyncio.client import connect

from contracts.errors import HarnessError


def _pcm(obs):
    data = obs.payload_bytes
    if obs.encoding == "wav":
        try:
            with wave.open(io.BytesIO(data)) as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                    raise HarnessError("Expected mono PCM16 at 16 kHz.", 422)
                data = wav.readframes(wav.getnframes())
        except (wave.Error, EOFError) as exc:
            raise HarnessError("Invalid WAV input.", 422) from exc
    if not data or len(data) % 2:
        raise HarnessError("Invalid PCM16 input.", 422)
    return data


class GeminiLive:
    def __init__(self, config):
        self.model = config["model_id"]
        self.url = config["base_url"]
        self.key = config["api_key"]
        self.socket = None
        self.notes = deque(maxlen=16)

    async def start(self):
        proxy = os.getenv("GEMINI_LIVE_PROXY")
        options = {"proxy": proxy} if proxy else {}
        self.socket = await connect(self.url, **options, additional_headers={"x-goog-api-key": self.key},
                                    open_timeout=20, close_timeout=3, max_queue=16)
        await self.socket.send(json.dumps({"setup": {
            "model": f"models/{self.model}",
            "generationConfig": {"responseModalities": ["AUDIO"]},
            "outputAudioTranscription": {},
            "realtimeInputConfig": {
                "automaticActivityDetection": {"disabled": True},
                "turnCoverage": "TURN_INCLUDES_ALL_INPUT",
            },
        }}))
        reply = json.loads(await asyncio.wait_for(self.socket.recv(), 12))
        if "setupComplete" not in reply:
            raise HarnessError("Gemini Live setup failed. Check the model and key.")

    async def _input(self, **fields):
        await self.socket.send(json.dumps({"realtimeInput": fields}))

    async def observe(self, obs):
        # Native Live text commits a turn immediately. Keep descriptive notes
        # with the next question so they cannot create a stray answer.
        if obs.modality == "text":
            self.notes.append(obs.payload_text)
            return
        audio = obs.modality == "audio"
        data = _pcm(obs) if audio else obs.payload_bytes
        await self._input(**{"audio" if audio else "video": {
            "mimeType": "audio/pcm;rate=16000" if audio else "image/jpeg",
            "data": base64.b64encode(data).decode("ascii"),
        }})

    async def answer(self, question):
        await self._input(text="\n".join([*self.notes, question]))
        self.notes.clear()
        async for raw in self.socket:
            msg = json.loads(raw)
            if "error" in msg or "goAway" in msg:
                break
            content = msg.get("serverContent", {})
            if content.get("interrupted"):
                raise HarnessError("Live turn interrupted.", 409)
            text = content.get("outputTranscription", {}).get("text")
            if text:
                yield text
            if content.get("turnComplete"):
                return
        raise HarnessError("Live connection ended. Start a new session.")

    async def close(self):
        if self.socket is not None:
            await self.socket.close()
