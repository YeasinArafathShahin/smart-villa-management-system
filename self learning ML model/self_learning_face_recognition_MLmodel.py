!pip install -q --no-deps facenet-pytorch

import os
import pickle
import numpy as np
from PIL import Image
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1

device = "cuda" if torch.cuda.is_available() else "cpu"
mtcnn = MTCNN(image_size=160, margin=20, keep_all=False, post_process=True, device=device)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

# Auto-find lfw-deepfunneled inside your renamed dataset
LFW_ROOT = None
for root, dirs, _ in os.walk("/kaggle/input"):
    if "lfw-deepfunneled" in dirs:
        cand = os.path.join(root, "lfw-deepfunneled")
        if any(os.path.isdir(os.path.join(cand, d)) for d in os.listdir(cand)[:5]):
            LFW_ROOT = cand
            break
assert LFW_ROOT is not None, f"Dataset not found. Available: {os.listdir('/kaggle/input')}"
print("Using dataset:", LFW_ROOT)

def get_embedding(img_path):
    """Extract normalized 512-d embedding + face detection probability (quality gate)."""
    img = Image.open(img_path).convert("RGB")
    face, prob = mtcnn(img, return_prob=True)
    if face is None or prob is None or prob < 0.90:
        return None, 0.0
    with torch.no_grad():
        emb = resnet(face.unsqueeze(0).to(device)).cpu().numpy()[0]
    emb = emb / np.linalg.norm(emb)
    return emb, float(prob)

class SelfLearningGateML:
    def __init__(
        self,
        block_threshold=0.62,
        auto_learn_threshold=0.82,
        min_margin=0.10,
        max_samples_per_person=40,
        db_path="/kaggle/working/self_learning_face_db.pkl",
    ):
        self.block_threshold = block_threshold
        self.auto_learn_threshold = auto_learn_threshold
        self.min_margin = min_margin
        self.max_samples = max_samples_per_person
        self.db_path = db_path
        self.gallery = {}       # name -> list of unit embeddings
        self.blocked = []       # list of blocked unknown embeddings
        self.review_queue = []  # borderline cases awaiting owner approval
        self.stats = {"auto_learned": 0, "allowed": 0, "blocked": 0, "review": 0}

    def enroll(self, name, emb):
        samples = self.gallery.setdefault(name, [])
        # Keep gallery diverse: only add if not almost identical to existing sample
        if samples and max(float(np.dot(emb, s)) for s in samples) > 0.97:
            return False
        if len(samples) >= self.max_samples:
            samples.pop(0)  # drop oldest sample (sliding window)
        samples.append(emb)
        return True

    def score_person(self, name, emb):
        sims = sorted([float(np.dot(emb, s)) for s in self.gallery[name]], reverse=True)
        top_k = sims[:min(3, len(sims))]
        return float(np.mean(top_k))

    def predict(self, img_path, self_learn=True):
        emb, prob = get_embedding(img_path)
        if emb is None:
            return {"decision": "NO_FACE", "person": None, "score": 0.0, "prob": round(prob, 3)}

        # Check previously blocked visitors first
        if self.blocked:
            max_blk = max(float(np.dot(emb, b)) for b in self.blocked)
            if max_blk >= 0.78:
                self.stats["blocked"] += 1
                return {"decision": "BLOCK_KNOWN_STRANGER", "person": "BLOCKED_LIST", "score": round(max_blk, 3)}

        scores = sorted(
            [(name, self.score_person(name, emb)) for name in self.gallery],
            key=lambda x: x[1],
            reverse=True,
        )
        best_name, best_score = scores[0] if scores else ("UNKNOWN", 0.0)
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        margin = best_score - second_score

        # 1. Very confident match -> Allow + Self-learn
        if best_score >= self.auto_learn_threshold and margin >= self.min_margin:
            self.stats["allowed"] += 1
            learned = self.enroll(best_name, emb) if self_learn else False
            if learned:
                self.stats["auto_learned"] += 1
            return {
                "decision": "ALLOW",
                "person": best_name,
                "score": round(best_score, 3),
                "margin": round(margin, 3),
                "self_learned": learned,
            }

        # 2. Good match with solid margin -> Allow (no auto-learn unless verified)
        if best_score >= self.block_threshold and margin >= self.min_margin:
            self.stats["allowed"] += 1
            return {
                "decision": "ALLOW",
                "person": best_name,
                "score": round(best_score, 3),
                "margin": round(margin, 3),
                "self_learned": False,
            }

        # 3. Uncertain zone -> Keep door locked & queue for owner feedback in Flutter
        if best_score >= self.block_threshold - 0.12:
            self.stats["review"] += 1
            self.review_queue.append({"suggested": best_name, "score": round(best_score, 3), "emb": emb})
            return {
                "decision": "BLOCK_AND_ASK_OWNER",
                "person": best_name,
                "score": round(best_score, 3),
                "margin": round(margin, 3),
            }

        # 4. Clearly unknown -> Auto-block door
        self.stats["blocked"] += 1
        return {
            "decision": "BLOCK_DOOR",
            "person": "UNKNOWN",
            "score": round(best_score, 3),
            "margin": round(margin, 3),
        }

    def owner_feedback(self, review_index, approved_name=None, block=False):
        """Called when the owner taps Save Face / Allow / Keep Blocked in Flutter."""
        item = self.review_queue.pop(review_index)
        if approved_name:
            self.enroll(approved_name, item["emb"])
        elif block:
            self.blocked.append(item["emb"])
        self.save()

    def save(self):
        with open(self.db_path, "wb") as f:
            pickle.dump({"gallery": self.gallery, "blocked": self.blocked}, f)

    def load(self):
        with open(self.db_path, "rb") as f:
            data = pickle.load(f)
            self.gallery = data["gallery"]
            self.blocked = data["blocked"]

# --- Enroll 5 known identities with 8 photos each ---
people = sorted([
    p for p in os.listdir(LFW_ROOT)
    if os.path.isdir(os.path.join(LFW_ROOT, p))
    and len(os.listdir(os.path.join(LFW_ROOT, p))) >= 18
])
known = people[:5]
unknowns = people[5:12]

gate_ml = SelfLearningGateML()
for person in known:
    folder = os.path.join(LFW_ROOT, person)
    for fname in sorted(os.listdir(folder))[:8]:
        emb, _ = get_embedding(os.path.join(folder, fname))
        if emb is not None:
            gate_ml.enroll(person, emb)

# --- Evaluate on unseen photos (knowns + strangers) ---
tp = fn = tn = fp = 0
for person in known:
    folder = os.path.join(LFW_ROOT, person)
    for fname in sorted(os.listdir(folder))[8:16]:
        res = gate_ml.predict(os.path.join(folder, fname), self_learn=True)
        if res["decision"] == "NO_FACE":
            continue
        if res["decision"] == "ALLOW" and res["person"] == person:
            tp += 1
        else:
            fn += 1

for stranger in unknowns:
    folder = os.path.join(LFW_ROOT, stranger)
    for fname in sorted(os.listdir(folder))[:3]:
        res = gate_ml.predict(os.path.join(folder, fname), self_learn=True)
        if res["decision"] == "NO_FACE":
            continue
        if res["decision"].startswith("BLOCK"):
            tn += 1
        else:
            fp += 1

gate_ml.save()
total = tp + fn + tn + fp
print(f"Accuracy: {(tp + tn) / max(1, total):.1%} ({tp + tn}/{total})")
print(f"Security False Accept Rate (stranger unlocked!): {fp / max(1, fp + tn):.1%} ({fp}/{fp + tn})")
print(f"Owner Recognition Rate: {tp / max(1, tp + fn):.1%} ({tp}/{tp + fn})")
print("Self-learning stats:", gate_ml.stats)
print("Saved:", gate_ml.db_path)
