"""Semantic localization on keyframes using an OpenAI-compatible endpoint."""
import base64
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
from dotenv import load_dotenv


class VisionGrounder:
    def __init__(self, mock_path=None):
        self.mock = None if mock_path is None else json.loads(Path(mock_path).read_text())
        load_dotenv(Path(__file__).with_name(".env"))
        if self.mock is None:
            self.url = os.environ["VISION_API_URL"]
            self.key = os.environ["VISION_API_KEY"]
            self.model = os.environ["VISION_MODEL"]

    def locate(self, frame, description, timestamp_ms):
        if self.mock is not None:
            candidates = [item for item in self.mock if item["at_ms"] <= timestamp_ms]
            return candidates[-1]["bbox"] if candidates else None

        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Could not encode keyframe")
        image = base64.b64encode(jpeg).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": (
                    "Locate the object specified by the user in the image. "
                    "Use visual attributes and spatial relations to select one instance. "
                    "Return only JSON: {\"bbox\":[left,top,right,bottom]} as normalized "
                    "0 to 1 coordinates from the top-left, tightly enclosing the visible "
                    "object. Return {\"bbox\":null} if absent or ambiguous."
                )},
                {"role": "user", "content": [
                    {"type": "text", "text": description},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}},
                ]},
            ],
        }
        request = Request(self.url, json.dumps(payload).encode(), headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + self.key,
        })
        with urlopen(request, timeout=15) as response:
            content = json.load(response)["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = content.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(content)["bbox"]
