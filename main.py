import os
import time
import re
import tempfile
import yt_dlp
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import google.generativeai as genai

app = FastAPI()

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

model = genai.GenerativeModel("gemini-2.0-flash")

class AskRequest(BaseModel):
    video_url: str
    topic: str


def download_audio(video_url: str) -> str:
    temp_dir = tempfile.mkdtemp()
    output_path = os.path.join(temp_dir, "audio.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "quiet": True,
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    return os.path.join(temp_dir, "audio.mp3")


def wait_for_active(file):
    while True:
        file = genai.get_file(file.name)
        if file.state.name == "ACTIVE":
            return file
        elif file.state.name == "FAILED":
            raise Exception("File processing failed")
        time.sleep(2)


@app.post("/ask")
def ask_video(request: AskRequest):
    try:
        audio_path = download_audio(request.video_url)

        uploaded_file = genai.upload_file(audio_path)

        uploaded_file = wait_for_active(uploaded_file)

        response = model.generate_content(
            [
                uploaded_file,
                f"""
                Locate the FIRST timestamp where the topic is spoken:
                "{request.topic}"

                Return ONLY a timestamp in HH:MM:SS format.
                """
            ],
            generation_config={
                "response_mime_type": "application/json",
                "response_schema": {
                    "type": "object",
                    "properties": {
                        "timestamp": {
                            "type": "string",
                            "pattern": r"^\d{2}:\d{2}:\d{2}$"
                        }
                    },
                    "required": ["timestamp"]
                }
            }
        )

        timestamp = response.parsed["timestamp"]

        if not re.match(r"^\d{2}:\d{2}:\d{2}$", timestamp):
            raise Exception("Invalid timestamp format")

        os.remove(audio_path)

        return {
            "timestamp": timestamp,
            "video_url": request.video_url,
            "topic": request.topic
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
