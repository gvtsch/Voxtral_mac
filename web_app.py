"""
Voxtral Web Interface - FastAPI Backend
Ermöglicht Push-to-Talk und Live-Streaming Spracherkennung im Browser.
"""

import asyncio
import subprocess
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

# Pfade konfigurieren
BASE_DIR = Path(__file__).parent
VOXTRAL_BIN = BASE_DIR / "voxtral.c" / "voxtral"
MODEL_DIR = BASE_DIR / "voxtral.c" / "voxtral-model"

app = FastAPI(title="Voxtral Web Interface")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Liefert die Push-to-Talk Oberfläche."""
    html_path = BASE_DIR / "web_interface.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="HTML-Datei nicht gefunden")
    return html_path.read_text(encoding="utf-8")


@app.get("/live", response_class=HTMLResponse)
async def live():
    """Liefert die Live-Streaming Oberfläche."""
    html_path = BASE_DIR / "web_interface_live.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="HTML-Datei nicht gefunden")
    return html_path.read_text(encoding="utf-8")


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Nimmt eine Audio-Datei entgegen und gibt die Transkription zurück."""
    if not VOXTRAL_BIN.exists():
        raise HTTPException(status_code=500, detail="voxtral.c nicht gefunden")

    if not MODEL_DIR.exists():
        raise HTTPException(status_code=500, detail="Modell nicht gefunden")

    temp_id = uuid.uuid4().hex[:8]
    temp_dir = Path(tempfile.gettempdir())
    wav_file = temp_dir / f"voxtral_audio_{temp_id}.wav"

    try:
        content = await audio.read()
        with open(wav_file, 'wb') as f:
            f.write(content)

        voxtral_cmd = [
            str(VOXTRAL_BIN),
            "-d", str(MODEL_DIR),
            "-i", str(wav_file),
            "--silent"
        ]

        voxtral_result = subprocess.run(
            voxtral_cmd,
            capture_output=True,
            text=True,
            timeout=120
        )

        if voxtral_result.returncode != 0:
            raise HTTPException(
                status_code=500,
                detail=f"Transkription fehlgeschlagen: {voxtral_result.stderr}"
            )

        transcription = voxtral_result.stdout.strip()

        return JSONResponse({
            "success": True,
            "transcription": transcription,
            "audio_size_bytes": len(content)
        })

    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Timeout")

    finally:
        if wav_file.exists():
            wav_file.unlink()


@app.websocket("/ws/transcribe")
async def websocket_transcribe(websocket: WebSocket):
    """
    WebSocket-Endpoint für Live-Streaming Transkription.
    Sammelt Audio-Chunks und verarbeitet sie periodisch.
    """
    await websocket.accept()

    if not VOXTRAL_BIN.exists() or not MODEL_DIR.exists():
        await websocket.send_json({"error": "Voxtral nicht verfügbar"})
        await websocket.close()
        return

    audio_buffer = bytearray()
    temp_dir = Path(tempfile.gettempdir())
    is_running = True
    last_transcription = ""

    await websocket.send_json({"status": "ready", "message": "Voxtral bereit"})

    async def process_audio():
        """Verarbeitet gesammelte Audio-Daten periodisch."""
        nonlocal audio_buffer, last_transcription

        while is_running:
            await asyncio.sleep(1.0)  # Jede Sekunde prüfen

            if len(audio_buffer) < 16000:  # Mindestens 0.5s Audio
                continue

            # Audio-Buffer kopieren und leeren
            current_audio = bytes(audio_buffer)
            audio_buffer.clear()

            if len(current_audio) == 0:
                continue

            # WAV-Header erstellen
            wav_data = create_wav_header(len(current_audio)) + current_audio

            # Temporäre Datei erstellen
            temp_id = uuid.uuid4().hex[:8]
            wav_file = temp_dir / f"voxtral_live_{temp_id}.wav"

            try:
                print(f"Verarbeite {len(current_audio)} bytes Audio...")
                with open(wav_file, 'wb') as f:
                    f.write(wav_data)

                # Voxtral ausführen
                result = subprocess.run(
                    [str(VOXTRAL_BIN), "-d", str(MODEL_DIR), "-i", str(wav_file), "--silent"],
                    capture_output=True,
                    text=True,
                    timeout=30
                )

                print(f"Voxtral returncode: {result.returncode}")
                print(f"Voxtral stdout: {result.stdout[:200] if result.stdout else '(leer)'}")
                print(f"Voxtral stderr: {result.stderr[:200] if result.stderr else '(leer)'}")

                if result.returncode == 0:
                    text = result.stdout.strip()
                    if text and text != last_transcription:
                        print(f"Sende Transkription: {text[:50]}...")
                        await websocket.send_json({"transcription": text})
                        last_transcription = text

            except Exception as e:
                print(f"Verarbeitungsfehler: {e}")

            finally:
                if wav_file.exists():
                    wav_file.unlink()

    # Processing-Task starten
    process_task = asyncio.create_task(process_audio())

    try:
        while True:
            data = await websocket.receive_bytes()
            audio_buffer.extend(data)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_json({"error": str(e)})

    finally:
        is_running = False
        process_task.cancel()
        try:
            await process_task
        except asyncio.CancelledError:
            pass


def create_wav_header(data_size: int) -> bytes:
    """Erstellt einen WAV-Header für 16kHz 16-bit Mono PCM."""
    import struct

    sample_rate = 16000
    bits_per_sample = 16
    channels = 1
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8

    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + data_size,
        b'WAVE',
        b'fmt ',
        16,  # Subchunk1Size
        1,   # AudioFormat (PCM)
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b'data',
        data_size
    )
    return header


@app.get("/health")
async def health():
    """Prüft ob alle Komponenten verfügbar sind."""
    return {
        "voxtral_binary": VOXTRAL_BIN.exists(),
        "model_available": MODEL_DIR.exists(),
        "ffmpeg_available": subprocess.run(
            ["which", "ffmpeg"], capture_output=True
        ).returncode == 0
    }


if __name__ == "__main__":
    import uvicorn
    print("Voxtral Web Interface")
    print("=" * 40)
    print(f"Push-to-Talk: http://localhost:8000")
    print(f"Live-Stream:  http://localhost:8000/live")
    print("=" * 40)
    uvicorn.run(app, host="0.0.0.0", port=8000)
