from flask import Flask, jsonify
from transformers import DetrImageProcessor, DetrForObjectDetection
import torch
import cv2
from PIL import Image
import threading

app = Flask(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = DetrImageProcessor.from_pretrained("facebook/detr-resnet-50", revision="no_timm")
model = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", revision="no_timm").to(device)

video_path = "crowd_video.mp4"
cap = cv2.VideoCapture(video_path)

crowd_status = "Loading..."  # Shared status variable

def detect_crowd():
    global crowd_status
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        inputs = processor(images=img_pil, return_tensors="pt").to(device)
        outputs = model(**inputs)

        target_sizes = torch.tensor([img_pil.size[::-1]], device=device)
        results = processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.8)[0]

        num_people = sum(1 for label in results["labels"] if model.config.id2label[label.item()] == "person")

        # Determine status
        if num_people < 10:
            crowd_status = "Normal"
        elif num_people <= 20:
            crowd_status = "Crowded"
        else:
            crowd_status = "Overcrowded"

# Run the detection in a separate thread
threading.Thread(target=detect_crowd, daemon=True).start()

@app.route('/status', methods=['GET'])
def get_status():
    return jsonify({"crowd_status": crowd_status})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
