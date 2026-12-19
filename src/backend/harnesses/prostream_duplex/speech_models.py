"""Local optional speech front end. Imported only by enabled voice sessions."""

from pathlib import Path

import numpy as np

RATE = 16000
WINDOW = 512


class SpeechModels:
    def __init__(self, root):
        import sherpa_onnx as s

        if s.__version__ != "1.13.8":
            raise RuntimeError("Install requirements-duplex.txt for bilingual speech support")
        root = Path(root)
        asr = root / "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20"
        self.asr = s.OnlineRecognizer.from_transducer(
            tokens=str(asr / "tokens.txt"),
            encoder=str(asr / "encoder-epoch-99-avg-1.int8.onnx"),
            decoder=str(asr / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(asr / "joiner-epoch-99-avg-1.int8.onnx"),
            num_threads=2,
            provider="cpu",
        )

        def detector(silence):
            config = s.VadModelConfig()
            config.silero_vad.model = str(root / "silero_vad.onnx")
            config.silero_vad.threshold = 0.5
            config.silero_vad.min_speech_duration = 0.064
            config.silero_vad.min_silence_duration = silence
            config.silero_vad.max_speech_duration = 15
            config.silero_vad.window_size = WINDOW
            config.sample_rate = RATE
            config.num_threads = 1
            return s.VoiceActivityDetector(config, buffer_size_in_seconds=30)

        self.vad = detector(0.224)
        self.preview_vad = detector(0.032)
        self.reset_vad()
        # The 16 kHz bilingual voice has a short first-packet latency on CPU.
        # A voice directory containing only MeloTTS opts into 44.1 kHz output.
        tts = root / "matcha-icefall-zh-en"
        if tts.is_dir():
            matcha = s.OfflineTtsMatchaModelConfig(
                acoustic_model=str(tts / "model-steps-3.onnx"),
                vocoder=str(tts / "vocos-16khz-univ.onnx"),
                tokens=str(tts / "tokens.txt"),
                lexicon=str(tts / "lexicon.txt"),
                data_dir=str(tts / "espeak-ng-data"),
            )
            model = s.OfflineTtsModelConfig(matcha=matcha, num_threads=4, provider="cpu")
        else:
            tts = root / "vits-melo-tts-zh_en"
            vits = s.OfflineTtsVitsModelConfig(
                model=str(tts / "model.onnx"),
                tokens=str(tts / "tokens.txt"),
                lexicon=str(tts / "lexicon.txt"),
            )
            model = s.OfflineTtsModelConfig(vits=vits, num_threads=4, provider="cpu")
        self.tts = s.OfflineTts(s.OfflineTtsConfig(model=model))
        self.speak("你好")
        self.recognize(self.asr.create_stream(), np.zeros(RATE // 2, dtype=np.float32), True)

    def reset_vad(self):
        for vad in (self.vad, self.preview_vad):
            vad.reset()
            vad.accept_waveform(np.zeros(4 * WINDOW, dtype=np.float32))

    @staticmethod
    def _detect(vad, samples):
        vad.accept_waveform(samples)
        active = vad.is_speech_detected()
        ended = not vad.empty()
        while not vad.empty():
            vad.pop()
        return active, ended

    def detect(self, samples):
        return *self._detect(self.vad, samples), *self._detect(self.preview_vad, samples)

    def transcribe(self, streams, samples, final, preview_end):
        # Never feed synthetic end padding to the real recognizer on a short
        # pause. Finalize at most one independent preview stream per utterance.
        stream, preview = streams
        text = self.recognize(stream, samples, final)
        tentative = None
        if preview is not None and not final:
            draft = self.recognize(preview, samples, preview_end)
            if preview_end:
                tentative = draft
                streams[1] = None
        return text, tentative

    def recognize(self, stream, samples, final):
        stream.accept_waveform(RATE, samples)
        if final:
            stream.accept_waveform(RATE, np.zeros(RATE // 2, dtype=np.float32))
            stream.input_finished()
        while self.asr.is_ready(stream):
            self.asr.decode_stream(stream)
        return self.asr.get_result(stream).strip()

    def speak(self, text):
        audio = self.tts.generate(text, sid=0, speed=1.12)
        data = np.array(audio.samples, dtype=np.float32)
        if not audio.sample_rate:
            return b"", RATE
        # Matcha pads short segments with roughly 140 ms of silence. Preserve
        # the speech onset and natural breaks, but not a gap at every split.
        rate = audio.sample_rate
        voiced = np.flatnonzero(np.abs(data) >= 0.006)
        if voiced.size:
            start = min(int(0.19 * rate), max(0, voiced[0] - int(0.016 * rate)))
            end = max(len(data) - int(0.18 * rate), voiced[-1] + int(0.046 * rate))
            data = data[start:end]
        pcm = (np.clip(data, -1, 1) * 32767).astype("<i2")
        return pcm.tobytes(), audio.sample_rate
