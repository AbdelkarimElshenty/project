from backend.pipeline import router, run_analysis
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
import math

app = FastAPI(title="CrashLens AI", version="0.1.0")
app.include_router(router)

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "best.pt"
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 100 * 1024 * 1024
MAX_TOTAL_SIZE = 200 * 1024 * 1024
MAX_CAMERAS = 4

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "application": "CrashLens AI",
        "device": "cpu",
        "model_weights_available": MODEL_PATH.is_file()
    }


@app.post("/api/analyze")
def analyze(
    videos: list[UploadFile] = File(...),
    prompt: str = Form("")
):
    if not 1 <= len(videos) <= MAX_CAMERAS:
        raise HTTPException(
            status_code=400,
            detail="Select between 1 and 4 videos."
        )

    results = []
    sources = []
    total_size = 0

    with TemporaryDirectory(dir=UPLOAD_DIR) as temp_dir:

        for index, video in enumerate(videos):

            extension = Path(video.filename or "").suffix.lower()

            if extension not in ALLOWED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported video format: {extension}"
                )

            path = Path(temp_dir) / f"camera_{index + 1}{extension}"
            sources.append(path)

            size = 0

            with path.open("wb") as target:
                while chunk := video.file.read(1024 * 1024):
                    size += len(chunk)
                    total_size += len(chunk)

                    if size > MAX_FILE_SIZE or total_size > MAX_TOTAL_SIZE:
                        raise HTTPException(
                            status_code=413,
                            detail="Video upload size limit exceeded."
                        )

                    target.write(chunk)

            capture = cv2.VideoCapture(str(path))

            try:
                if not capture.isOpened():
                    raise HTTPException(
                        status_code=422,
                        detail=f"Could not open camera {index + 1}."
                    )

                success, frame = capture.read()

                if not success:
                    raise HTTPException(
                        status_code=422,
                        detail="Could not decode video frames."
                    )

                fps = capture.get(cv2.CAP_PROP_FPS)
                frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)

                duration = None

                if math.isfinite(fps) and math.isfinite(frames):
                    if fps > 0 and frames > 0:
                        duration = round(frames / fps, 2)

                height, width = frame.shape[:2]

                results.append({
                    "camera": index + 1,
                    "filename": video.filename,
                    "duration_seconds": duration,
                    "resolution": f"{width}x{height}",
                    "fps": round(fps, 2) if math.isfinite(fps) else None,
                    "size_mb": round(size / 1024**2, 2),
                    "status": "video_readable"
                })

            finally:
                capture.release()

        return run_analysis(sources, results, prompt)


@app.get("/", include_in_schema=False)
def homepage():
    return FileResponse(BASE_DIR / "frontend" / "index.html")


@app.get("/favicon.svg", include_in_schema=False)
def favicon():
    return FileResponse(BASE_DIR / "frontend" / "favicon.svg", media_type="image/svg+xml")
