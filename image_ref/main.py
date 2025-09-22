# File: ~/projects/Multi_Disease_Pred/main.py
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import torch
import torch.nn as nn
from torchvision import models, transforms
from captum.attr import LayerGradCam
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from io import BytesIO
import base64

app = FastAPI()

# Model (loaded once at startup)
model = None
model_path = "models/pneumonia_model.pth"

@app.on_event("startup")
def load_model():
    global model
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()

# Preprocess
def preprocess_image(image: Image.Image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = image.convert('RGB')
    input_image = transform(image).unsqueeze(0)
    return input_image, image

# Grad-CAM
def compute_gradcam(model, input_image, target_class):
    grad_cam = LayerGradCam(model, model.layer4[-1])
    attributions = grad_cam.attribute(input_image, target=target_class)
    upsampled_attr = torch.nn.functional.interpolate(
        attributions, size=(224, 224), mode='bilinear', align_corners=False
    )
    return upsampled_attr.squeeze().detach().numpy()

# Visualize
def visualize_gradcam(original_image, gradcam_attr):
    gradcam_attr = (gradcam_attr - gradcam_attr.min()) / (gradcam_attr.max() - gradcam_attr.min())
    heatmap = cm.jet(gradcam_attr)[:, :, :3]
    original_image_np = np.array(original_image.resize((224, 224)))
    overlay = (0.5 * original_image_np / 255.0 + 0.5 * heatmap).clip(0, 1)
    plt.figure(figsize=(5, 5))
    plt.imshow(overlay)
    plt.axis('off')
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

# API Endpoint
@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files allowed (PNG/JPG)")
    
    # Read and process image
    contents = await file.read()
    image = Image.open(BytesIO(contents))
    input_image, original_image = preprocess_image(image)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_image)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(outputs, dim=1).item()
        confidence = probabilities[0, predicted_class].item()
    
    # Grad-CAM
    gradcam_attr = compute_gradcam(model, input_image, predicted_class)
    gradcam_base64 = visualize_gradcam(original_image, gradcam_attr)
    
    return {
        "prediction": "Pneumonia" if predicted_class == 1 else "Normal",
        "confidence": round(confidence, 4),
        "gradcam_overlay": f"data:image/png;base64,{gradcam_base64}"
    }

# Mock disease list endpoint
@app.get("/api/diseases")
async def get_diseases(modality: str):
    if modality == "image":
        return {"diseases": [
            {"id": "pneumonia", "name": "Pneumonia", "description": "Lung infection detection", "icon": "MdHealthAndSafety"}
        ]}
    return {"diseases": []}