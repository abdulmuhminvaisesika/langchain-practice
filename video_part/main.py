
from fastapi import FastAPI, UploadFile, File
import os
import tempfile
from video_text_extractor import VideoTextExtractor

app = FastAPI()
extractor = VideoTextExtractor()

@app.post("/extract/")
async def extract_text(file: UploadFile = File(...)):
    """
    Accepts a video file upload via POST and extracts relevant text
    using captions > audio > visual pipeline.
    """
    try:
        # Save uploaded file temporarily
        temp_dir = tempfile.mkdtemp()
        video_path = os.path.join(temp_dir, file.filename)

        with open(video_path, "wb") as f:
            f.write(await file.read())

        # Run extraction pipeline
        result = extractor.extract(video_path)

        return {
            "status": "success",
            "source": result["type"],
            "text": result["text"]
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }






