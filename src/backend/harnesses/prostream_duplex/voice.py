"""Duplex speech. A VAD onset preempts output without waiting for the transcript."""

import asyncio
import base64
from collections import OrderedDict, deque
import logging
import re
from time import perf_counter

from contracts.errors import HarnessError

LOG = logging.getLogger(__name__)
_CJK = re.compile(r"[\u3400-\u9fff]")
_BREAK = re.compile(r"[。！？!?，,、；;\n]|\.(?=\s|$)")


def split_phrase(text, first):
    """Short lead-in, then prefer punctuation. Do not split Latin words."""
    if first and re.fullmatch(r"[\u3400-\u9fff]{2,4}", text):
        # Preserve the model's word boundary, e.g. a complete two-character
        # Chinese verb. Don't wait several more decode steps to start the TTS.
        return text, ""
    is_zh = bool(_CJK.search(text))
    minimum = 3 if is_zh else 7
    boundary = _BREAK.search(text, minimum - 1)
    if boundary:
        return text[: boundary.end()], text[boundary.end() :]
    limit = (4 if first else 14) if is_zh else (8 if first else 50)
    if len(text) >= limit:
        if is_zh and _CJK.match(text[limit - 1]):
            return text[:limit], text[limit:]
        space = text.rfind(" ", 1)
        if space >= minimum or len(text) > 120:
            cut = space if space >= minimum else 120
            return text[:cut], text[cut:]
    return "", text


class DuplexVoice:
    def __init__(self, harness, root):
        self.harness = harness
        self.root = root
        self.enabled = False
        self.input = asyncio.Queue(maxsize=32)
        self.output = asyncio.Queue(maxsize=12)
        self.tasks = []
        self.epoch = 0
        self.mic_epoch = 0
        self.buffers = {}
        self.prefixes = OrderedDict()
        self.models = None

    async def start(self):
        from .speech_models import SpeechModels

        try:
            self.models = await asyncio.to_thread(SpeechModels, self.root)
        except Exception as exc:
            LOG.exception("Cannot initialize local speech models")
            raise HarnessError("Local speech models are unavailable.", 503) from exc
        self.tasks = [asyncio.create_task(self._listen()), asyncio.create_task(self._synthesize())]

    async def stop(self):
        self.interrupt()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()
        self.prefixes.clear()
        self.models = None
        self.harness.listening = False

    def push(self, data):
        if self.input.full():
            return False
        self.input.put_nowait((self.mic_epoch, data))
        return True

    async def flush(self):
        await self.input.put((self.mic_epoch, None))

    def reset_input(self):
        self.mic_epoch += 1
        self.harness.listening = False
        while not self.input.empty():
            self.input.get_nowait()

    def clear_cache(self):
        self.prefixes.clear()

    def interrupt(self):
        self.epoch += 1
        self.buffers.clear()
        while not self.output.empty():
            self.output.get_nowait()

    def enable(self, enabled):
        self.enabled = enabled
        if not enabled:
            self.interrupt()

    def preview(self, text):
        """Warm one phrase. Return False only if the prefix needs more text."""
        if not self.enabled or not self.output.empty():
            return True
        phrase, _ = split_phrase(text, True)
        if not phrase:
            return False
        if len(phrase) <= 12 and phrase not in self.prefixes:
            # No turn ID means _synthesize can only warm the session cache.
            self._enqueue(None, phrase, True, perf_counter())
        return True

    def delta(self, turn, text):
        if not self.enabled:
            return
        pending, first, start = self.buffers.get(turn, ("", True, perf_counter()))
        phrase, pending = split_phrase(pending + text, first)
        if phrase:
            self._enqueue(turn, phrase, first, start)
        self.buffers[turn] = (pending, first and not phrase, start)

    def finish(self, turn, valid):
        remainder = self.buffers.pop(turn, None)
        if not remainder:
            return
        if not valid:
            self.interrupt()
        elif remainder[0]:
            self._enqueue(turn, *remainder)

    def _enqueue(self, turn, text, first, start):
        if not re.search(r"\w", text):
            return
        if self.output.full():
            # Never let a backlog of spoken commentary delay perception.
            self.interrupt()
            return
        self.output.put_nowait((self.epoch, turn, text, first, start))

    async def _synthesize(self):
        while True:
            version, turn, phrase, first, start = await self.output.get()
            try:
                cached = self.prefixes.get(phrase) if first else None
                if cached:
                    self.prefixes.move_to_end(phrase)
                    pcm, rate = cached
                else:
                    pcm, rate = await asyncio.to_thread(self.models.speak, phrase)
                if version != self.epoch or not self.enabled:
                    continue
                if not pcm:
                    continue
                if not cached and first and len(phrase) <= 12 and len(pcm) <= 65536:
                    # Session-local, bounded. Repeated lead-ins cost no CPU pass.
                    self.prefixes[phrase] = (pcm, rate)
                    if len(self.prefixes) > 12:
                        self.prefixes.popitem(last=False)
                if turn is None:
                    continue
                await self.harness.emit(
                    "duplex.audio",
                    turn=turn,
                    rate=rate,
                    first=first,
                    cached=bool(cached),
                    since_text_ms=round((perf_counter() - start) * 1000, 2),
                    pcm=base64.b64encode(pcm).decode("ascii"),
                )
            except Exception:
                LOG.exception("Speech synthesis failed")
                if turn is None:
                    continue
                await self.harness.emit("duplex.error", message="Speech synthesis failed.", turn=turn)

    async def _listen(self):
        import numpy as np
        from .speech_models import WINDOW

        pre = deque(maxlen=8)
        pending = b""
        stream = None
        partial = ""
        version = self.mic_epoch
        while True:
            arrival, data = await self.input.get()
            if arrival != version:
                version = arrival
                self.models.reset_vad()
                pending, stream, partial = b"", None, ""
                pre.clear()
            flush = data is None
            pending += data or b""
            if flush:
                pending += bytes(2 * WINDOW - len(pending))
            try:
                while len(pending) >= WINDOW * 2:
                    samples = np.frombuffer(pending[: WINDOW * 2], dtype="<i2").astype(np.float32) / 32768
                    pending = pending[WINDOW * 2 :]
                    active, end, preview_active, preview_end = await asyncio.to_thread(
                        self.models.detect, samples
                    )
                    if version != self.mic_epoch:
                        break
                    if stream is None:
                        pre.append(samples)
                        if not active:
                            continue
                        self.harness.listening = True
                        await self.harness.interrupt("speech")
                        await self.harness.emit("duplex.speech", active=True)
                        stream = [self.models.asr.create_stream(), self.models.asr.create_stream()]
                        # A user may speak immediately after opening the mic.
                        # Supply the ASR's left context without extra wall time.
                        samples = np.concatenate(pre)
                        if len(pre) < pre.maxlen:
                            samples = np.pad(samples, ((pre.maxlen - len(pre)) * WINDOW, 0))
                        pre.clear()
                    final = end or flush
                    if preview_active:
                        self.harness.discard_tentative()
                    text, draft = await asyncio.to_thread(
                        self.models.transcribe, stream, samples, final, preview_end
                    )
                    if version != self.mic_epoch:
                        break
                    if draft and len(draft) >= 3:
                        self.harness.prepare_speech(draft)
                    if text != partial or final:
                        await self.harness.emit("duplex.transcript", text=text, final=final)
                        partial = text
                    if final:
                        stream, partial = None, ""
                        self.harness.listening = False
                        await self.harness.emit("duplex.speech", active=False)
                        if text:
                            await self.harness.ask(text, from_speech=True)
                        else:
                            self.harness.discard_tentative()
                if flush:
                    self.models.reset_vad()
                    pre.clear()
            except Exception:
                LOG.exception("Speech recognition failed")
                stream, partial = None, ""
                self.harness.listening = False
                self.harness.discard_tentative()
                self.models.reset_vad()
                pre.clear()
                await self.harness.emit("duplex.error", message="Speech recognition failed.")
