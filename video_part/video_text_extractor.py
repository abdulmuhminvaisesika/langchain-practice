import os
import tempfile
import cv2
import numpy as np
import ffmpeg
import whisper
from PIL import Image
import google.generativeai as genai
import torch
import torch.nn.functional as F
from torchvision import models, transforms

# Whisper model
print("[INIT] Loading Whisper model...")
whisper_model = whisper.load_model("base")

# Gemini setup
print("[INIT] Configuring Gemini...")
genai.configure(api_key="AIzaSyB8vMQSZ6G8GrOM3yCfY-HCXGxYU7C062g")
text_model = genai.GenerativeModel("models/gemini-2.5-flash")
vision_model = genai.GenerativeModel("models/gemini-2.5-pro")

# ResNet for frame deduplication
print("[INIT] Loading ResNet18 for deduplication...")
resnet = models.resnet18(pretrained=True)
resnet.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

class VideoTextExtractor:
    def __init__(self):
        print("[Extractor] Initializing extractor...")
        self.whisper = whisper_model
        self.text_model = text_model
        self.vision_model = vision_model

    def extract(self, video_path: str) -> dict:
        print(f"[Extractor] Extracting from video: {video_path}")
        if self._has_audio(video_path):
            print("[Audio] Audio stream found, extracting transcript...")
            transcript = self._extract_audio_text(video_path)
            print(f"[Audio] Transcript: {transcript[:100]}...")
            if self._is_transcript_meaningful(transcript):
                print("[Audio] Transcript deemed meaningful.")
                return {"type": "audio", "text": transcript}
            else:
                print("[Audio] Transcript NOT meaningful, falling back to visual.")
        else:
            print("[Audio] No audio stream found, using visual mode.")

        visual = self._extract_visual_text(video_path)
        return {"type": "visual", "text": visual}

    def _has_audio(self, video_path: str) -> bool:
        try:
            print("[Audio Check] Probing video for audio...")
            probe = ffmpeg.probe(video_path)
            has_audio = any(s["codec_type"] == "audio" for s in probe["streams"])
            print(f"[Audio Check] Audio present: {has_audio}")
            return has_audio
        except Exception as e:
            print(f"[Audio Check ERROR]: {e}")
            return False

    def _extract_audio_text(self, video_path: str) -> str:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            print(f"[Audio] Converting video to WAV: {tmp_path}")
            (
                ffmpeg.input(video_path)
                .output(tmp_path, format='wav', acodec='pcm_s16le', ac=1, ar='16000')
                .overwrite_output()
                .run(quiet=True)
            )
            print("[Audio] Running Whisper transcription...")
            result = self.whisper.transcribe(tmp_path)
            return result.get("text", "")
        except Exception as e:
            print(f"[Audio Transcription ERROR]: {e}")
            return ""
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _is_transcript_meaningful(self, transcript: str) -> bool:
        prompt = f"""
        You are a strict evaluator of video transcripts.

        Determine if the transcript below contains meaningful spoken content, such as a coherent conversation, narration, explanation, or any complete sentence that conveys useful information.

        Reject anything that:
        - Is just a single word or phrase (e.g. "you", "thanks", "hello")
        - Contains only sounds, music notations (e.g. "**music**"), or silence
        - Includes only generic YouTube phrases like "like", "share", or "subscribe"
        - Lacks grammar, context, or structure

        Transcript:
        \"\"\"{transcript}\"\"\"

        Reply with only one word: either **meaningful** or **not meaningful**.
        """

        try:
            print("[Gemini TEXT filter] Prompting Gemini for transcript meaning check...")
            response = self.text_model.generate_content(prompt)
            answer = response.text.strip().lower()
            print("[Gemini TEXT filter] Response:", answer)
            return answer == "meaningful"
        except Exception as e:
            print("[Gemini TEXT filter ERROR]:", e)
            return False

    def _extract_visual_text(self, video_path: str) -> str:
        print("[Visual] Extracting visual captions...")
        frames = self._extract_unique_frames(video_path)
        print(f"[Visual] Unique frames extracted: {len(frames)}")
        results = []

        duration = self._get_video_duration(video_path)
        print(f"[Visual] Video duration: {duration:.2f} seconds")

        if duration > 120:
            print("[Visual] Long video - grouping frames for grid processing.")
            grouped = [frames[i:i + 4] for i in range(0, len(frames), 4)]
            for group in grouped:
                grid_image = self._create_image_grid(group)
                results.append(self._caption_with_vlm(grid_image))
        else:
            for i, frame in enumerate(frames):
                print(f"[Visual] Captioning frame {i + 1}/{len(frames)}...")
                results.append(self._caption_with_vlm(frame))

        return "\n".join(filter(None, results))

    def _extract_unique_frames(self, video_path: str, fps=1) -> list:
        print("[Frames] Extracting unique frames from video...")
        cap = cv2.VideoCapture(video_path)
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[Frames] Total frames: {total_frames}, FPS: {video_fps}")
        step = int(video_fps / fps)

        frames = []
        prev_feature = None

        for idx in range(0, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            feature = self._get_feature_vector(frame)
            if prev_feature is None or self._feature_difference(prev_feature, feature) > 0.3:
                frames.append(frame)
                prev_feature = feature

        cap.release()
        print(f"[Frames] Deduplicated frame count: {len(frames)}")
        return frames

    def _get_feature_vector(self, frame: np.ndarray) -> torch.Tensor:
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        input_tensor = preprocess(image).unsqueeze(0)
        with torch.no_grad():
            feature = resnet(input_tensor).squeeze()
        return F.normalize(feature, dim=0)

    def _feature_difference(self, f1: torch.Tensor, f2: torch.Tensor) -> float:
        diff = 1 - F.cosine_similarity(f1.unsqueeze(0), f2.unsqueeze(0)).item()
        return diff

    def _caption_with_vlm(self, image: np.ndarray or Image.Image) -> str:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        try:
            print("[Gemini VISION] Generating visual caption...")
            response = self.vision_model.generate_content([
                "Describe the content of this image in one sentence.",
                image
            ])
            print("[Gemini VISION] Caption:", response.text.strip())
            return response.text.strip()
        except Exception as e:
            print("[Gemini VISION ERROR]:", e)
            return ""

    def _create_image_grid(self, frames: list) -> np.ndarray:
        h, w, _ = frames[0].shape
        grid = np.zeros((2 * h, 2 * w, 3), dtype=np.uint8)

        for i, frame in enumerate(frames):
            if i >= 4:
                break
            y = (i // 2) * h
            x = (i % 2) * w
            grid[y:y + h, x:x + w] = frame
        return grid

    def _get_video_duration(self, video_path: str) -> float:
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()
        return total_frames / fps
