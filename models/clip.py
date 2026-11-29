# using exisiting clip model for now

import torch
import clip
import torch.nn.functional as F
import cv2
from PIL import Image


class CLIP:
    def __init__(self, top_k: int = 1):
        self.model, self.preprocess = clip.load("ViT-B/32", device="cpu")
        self.model.eval()
        self.top_k = top_k
        self.text_emb = None

    def set_query(self, query: str):
        with torch.inference_mode():
            text_emb = self.model.encode_text(clip.tokenize([query]))
            self.text_emb = F.normalize(text_emb, dim=-1)

    @torch.inference_mode()
    def select_top_tracks(self, image, tracks, top_k=3, min_score=0.3):
        if self.text_emb is None:
            return {}
                
        height, width = image.shape[:2]
        crops = []
        track_ids = []

        for track_id, track in tracks.items():
            if track.missed > 0:
                continue

            x, y, w, h = track.cur_bbox

            left = round(x) - 1
            top = round(y) - 1
            right = min(width, left + round(w))
            bottom = min(height, top + round(h))
            left = max(0, left)
            top = max(0, top)

            if left >= right or top >= bottom:
                continue

            crop = image[top:bottom, left:right]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crops.append(self.preprocess(Image.fromarray(crop_rgb)))
            track_ids.append(track_id)

        if not crops or top_k <= 0:
            return {}

        image_emb = self.model.encode_image(torch.stack(crops))
        image_emb = F.normalize(image_emb, dim=-1)
        scores = (image_emb @ self.text_emb.T).squeeze(1)

        indices = scores.topk(min(top_k, len(track_ids))).indices.tolist()
        return {track_ids[i]: tracks[track_ids[i]] for i in indices if scores[i] >= min_score}
