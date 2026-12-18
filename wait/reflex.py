"""Local voice reflex and speech timestamps."""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time

import numpy as np

RATE = 16000
BLOCK = 480                     #30 ms
KEYWORDS = ("wait", "stop")


def post(base, token, path, body):
    import httpx
    try:
        httpx.post(base + path, json=body, headers={"x-token": token}, timeout=2)
    except Exception as e:      #never crash the listener because the server blinked
        print("post failed:", e)


class Listener:
    def __init__(self, a):
        self.a = a
        self.q: queue.Queue = queue.Queue()
        self.floor = None
        self.in_speech = False
        self.loud = 0
        self.quiet = 0
        self.t_onset = None
        self.fired = False
        self.rec = None
        if a.mode == "keyword":
            from vosk import KaldiRecognizer, Model, SetLogLevel
            SetLogLevel(-1)
            model = Model(a.vosk_model) if a.vosk_model else Model(lang="en-us")
            self.rec = KaldiRecognizer(model, RATE, json.dumps(list(KEYWORDS) + ["[unk]"]))

    def callback(self, indata, frames, t_info, status):
        self.q.put((time.time(), bytes(indata)))

    def fire(self, word):
        if self.fired:
            return
        self.fired = True
        print(f"REFLEX {word}  (onset {self.t_onset:.3f}, now +{time.time() - self.t_onset:.3f}s)")
        threading.Thread(target=post, args=(self.a.base, self.a.token, "/api/reflex",
                                            {"word": word, "t_onset": self.t_onset}), daemon=True).start()

    def step(self, t, raw):
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)) + 1e-6)
        if self.floor is None:
            self.floor = rms
        if not self.in_speech:
            self.floor = 0.98 * self.floor + 0.02 * min(rms, self.floor * 3)
        loud = rms > max(self.floor * self.a.ratio, self.a.min_rms)
        if loud:
            self.loud += 1
            self.quiet = 0
        else:
            self.quiet += 1
            self.loud = 0 if not self.in_speech else self.loud
        if not self.in_speech and self.loud >= 3:            #90 ms of speech
            self.in_speech = True
            self.t_onset = t - 3 * BLOCK / RATE
            self.fired = False
            print(f"speech onset {self.t_onset:.3f}")
            if self.a.mode == "onset":
                self.fire("speech")
        if self.rec is not None and self.in_speech:
            if self.rec.AcceptWaveform(raw):
                text = json.loads(self.rec.Result()).get("text", "")
            else:
                text = json.loads(self.rec.PartialResult()).get("partial", "")
            for k in KEYWORDS:
                if k in text.split():
                    self.fire(k)
        if self.in_speech and self.quiet * BLOCK / RATE > 0.5:
            self.in_speech = False
            text = None
            if self.rec is not None:
                text = json.loads(self.rec.FinalResult()).get("text", "")
                self.rec.Reset()
            t_end = t - self.quiet * BLOCK / RATE
            threading.Thread(target=post, args=(self.a.base, self.a.token, "/api/speech",
                                                {"t_onset": self.t_onset, "t_end": t_end, "text": text}),
                             daemon=True).start()

    def run(self):
        import sounddevice as sd
        with sd.RawInputStream(samplerate=RATE, blocksize=BLOCK, dtype="int16", channels=1,
                               callback=self.callback, device=self.a.device):
            print(f"listening ({self.a.mode}); Ctrl-C to quit")
            while True:
                t, raw = self.q.get()
                self.step(t, raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--token", required=True)
    ap.add_argument("--mode", choices=["keyword", "onset"], default="keyword")
    ap.add_argument("--vosk-model", default=None, help="path to a Vosk model; default downloads the small en-us one")
    ap.add_argument("--ratio", type=float, default=3.0, help="speech if RMS > ratio x noise floor")
    ap.add_argument("--min-rms", type=float, default=300.0)
    ap.add_argument("--device", default=None)
    Listener(ap.parse_args()).run()


if __name__ == "__main__":
    main()
