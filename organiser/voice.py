"""Webcam microphone -> text (Whisper on the GPU server), and spoken replies (Windows SAPI via pyttsx3)."""
import io
import queue
import threading
import time
import wave

import numpy as np
import requests

RATE = 16000
BLOCK = 480            # 30 ms
PRE_ROLL_BLOCKS = 10   # keep 300 ms before speech starts
END_SILENCE_BLOCKS = 20
MAX_BLOCKS = int(8.0 * RATE / BLOCK)


class Speaker:
    """Queues sentences and speaks them one at a time on its own thread."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.speaking = threading.Event()
        self.last_spoke = 0.0
        self._queue = queue.Queue()
        if enabled:
            threading.Thread(target=self._loop, name="tts", daemon=True).start()

    def say(self, text):
        if self.enabled:
            self._queue.put(text)

    def _loop(self):
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        while True:
            text = self._queue.get()
            self.speaking.set()
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                print(f"[tts] {exc}")
            finally:
                self.last_spoke = time.time()
                self.speaking.clear()


def wav_bytes(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(RATE)
        wav.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


class Listener:
    """Energy-based voice activity detection; each utterance is sent to /transcribe."""

    def __init__(self, server_url, on_text, speaker=None, mic_name_contains="", prompt=""):
        self.server_url = server_url.rstrip("/")
        self.on_text = on_text
        self.speaker = speaker
        self.prompt = prompt
        self.device = self._find_device(mic_name_contains)
        self.ok = False
        self.last_error = ""
        self._running = True
        threading.Thread(target=self._loop, name="listener", daemon=True).start()

    @staticmethod
    def _find_device(name_part):
        if not name_part:
            return None
        import sounddevice as sd
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0 and name_part.lower() in dev["name"].lower():
                return idx
        print(f"[voice] no input device matching {name_part!r}; using the default microphone")
        return None

    def _muted(self):
        if self.speaker is None:
            return False
        return self.speaker.speaking.is_set() or time.time() - self.speaker.last_spoke < 0.4

    def _loop(self):
        import sounddevice as sd
        blocks = queue.Queue()

        def callback(indata, _frames, _time, _status):
            blocks.put(indata[:, 0].copy())

        noise = 200.0
        pre_roll, speech, loud_run, quiet_run = [], [], 0, 0
        try:
            with sd.InputStream(samplerate=RATE, blocksize=BLOCK, channels=1, dtype="int16",
                                device=self.device, callback=callback):
                self.ok = True
                while self._running:
                    block = blocks.get()
                    if self._muted():
                        pre_roll, speech, loud_run = [], [], 0
                        continue
                    rms = float(np.sqrt(np.mean(block.astype(np.float32) ** 2)))
                    threshold = max(noise * 3.0, 300.0)
                    loud = rms > threshold
                    if not speech:
                        if not loud:
                            noise = 0.95 * noise + 0.05 * rms  # track background noise while quiet
                        pre_roll = (pre_roll + [block])[-PRE_ROLL_BLOCKS:]
                        loud_run = loud_run + 1 if loud else 0
                        if loud_run >= 3:
                            speech = list(pre_roll)
                            quiet_run = 0
                        continue
                    speech.append(block)
                    quiet_run = 0 if loud else quiet_run + 1
                    if quiet_run >= END_SILENCE_BLOCKS or len(speech) >= MAX_BLOCKS:
                        audio = np.concatenate(speech)
                        speech, pre_roll, loud_run = [], [], 0
                        threading.Thread(target=self._transcribe, args=(audio,), daemon=True).start()
        except Exception as exc:
            self.ok = False
            self.last_error = f"microphone: {exc}"
            print(f"[voice] {self.last_error}")

    def _transcribe(self, audio):
        try:
            resp = requests.post(
                f"{self.server_url}/transcribe",
                files={"audio": ("speech.wav", wav_bytes(audio), "audio/wav")},
                data={"prompt": self.prompt},
                timeout=15,
            )
            resp.raise_for_status()
            text = resp.json().get("text", "").strip()
        except Exception as exc:
            self.last_error = f"transcribe: {exc}"
            print(f"[voice] {self.last_error}")
            return
        if text:
            self.on_text(text)

    def close(self):
        self._running = False
