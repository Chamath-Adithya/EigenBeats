"""Local read-only example using generated audio and the same retrieval API."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil

import numpy as np
import soundfile as sf

from src.cli import build_index


def generate(directory):
    rate = 22050
    time = np.arange(rate * 2) / rate
    fade = np.minimum(np.minimum(time, time[-1] - time) * 25, 1)
    for name, frequency, harmonic in (
        ("Low tone", 220, 0), ("Low with harmonics", 220, 0.4),
        ("Middle tone", 330, 0), ("Middle with harmonics", 330, 0.4),
        ("High tone", 660, 0), ("High with harmonics", 660, 0.4),
    ):
        phase = 2 * np.pi * frequency * time
        signal = fade * 0.2 * (np.sin(phase) + harmonic * np.sin(2 * phase))
        sf.write(directory / f"{name}.wav", signal, rate)


def serve(port):
    with TemporaryDirectory(prefix="eigenbeats-") as temp:
        root = Path(temp)
        audio = root / "audio"
        audio.mkdir()
        generate(audio)
        index = build_index(audio, "scaled")
        results = {track: index.neighbors(track) for track in index.track_ids}
        (root / "results.json").write_text(json.dumps(results), encoding="utf-8")
        shutil.copyfile(Path(__file__).with_name("demo.html"), root / "index.html")
        handler = partial(SimpleHTTPRequestHandler, directory=root)
        with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
            print(f"EigenBeats demo: http://127.0.0.1:{server.server_port}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
