import os
import urllib.request
import cv2
import numpy as np

# Model download URLs
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

class FaceService:
    def __init__(self):
        self._ensure_models_exist()
        self.detector = None
        self.recognizer = None
        self._init_models()

    def _ensure_models_exist(self):
        """Downloads the ONNX models if they do not exist locally."""
        if not os.path.exists(MODELS_DIR):
            os.makedirs(MODELS_DIR)

        def download_progress(block_num, block_size, total_size):
            # Quiet downloader
            pass

        if not os.path.exists(YUNET_PATH):
            print(f"Downloading YuNet model from {YUNET_URL}...")
            urllib.request.urlretrieve(YUNET_URL, YUNET_PATH, download_progress)
            print("YuNet model downloaded.")

        if not os.path.exists(SFACE_PATH):
            print(f"Downloading SFace model from {SFACE_URL}...")
            urllib.request.urlretrieve(SFACE_URL, SFACE_PATH, download_progress)
            print("SFace model downloaded.")

    def _init_models(self):
        """Initializes the YuNet detector and SFace recognizer."""
        # We start with a default input size for YuNet, it will be updated dynamically during processing
        self.detector = cv2.FaceDetectorYN.create(
            model=YUNET_PATH,
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            model=SFACE_PATH,
            config="",
            backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
            target_id=cv2.dnn.DNN_TARGET_CPU
        )

    def detect_faces(self, image: np.ndarray):
        """
        Detects faces in the given image.
        Updates input size dynamically to match the image dimensions.
        Returns:
            faces: a numpy array where each row represents a face:
                   [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rc, y_rc, x_lc, y_lc, score]
        """
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        retval, faces = self.detector.detect(image)
        return faces if retval and faces is not None else []

    def get_aligned_face(self, image: np.ndarray, face_box):
        """Aligns and crops the face based on detection coordinates and landmarks."""
        return self.recognizer.alignCrop(image, face_box)

    def get_embedding(self, image: np.ndarray, face_box) -> np.ndarray:
        """Extracts the 128-dimensional embedding from the face."""
        aligned_face = self.get_aligned_face(image, face_box)
        embedding = self.recognizer.feature(aligned_face)
        return embedding[0]  # Return as 1D array

    def match_face(self, embedding: np.ndarray, enrolled_faces, threshold: float = 0.363):
        """
        Compares the face embedding against enrolled faces using Cosine Similarity.
        enrolled_faces: Dict of {name: embedding_array}
        Returns:
            name (str): The name of the matching person, or "Unknown Person"
            confidence (float): The match score (cosine similarity score)
        """
        best_name = "Unknown Person"
        best_score = -1.0

        for name, enrolled_emb in enrolled_faces.items():
            # SFace expects float32 features. Reshape to (1, 128)
            feat1 = embedding.reshape(1, -1).astype(np.float32)
            feat2 = np.array(enrolled_emb).reshape(1, -1).astype(np.float32)
            
            score = self.recognizer.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE)
            if score > best_score:
                best_score = score
                if score >= threshold:
                    best_name = name

        return best_name, float(best_score)
