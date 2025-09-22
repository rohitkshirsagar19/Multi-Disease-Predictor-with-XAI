# File: ~/projects/Multi_Disease_Pred/inference_gradcam.py
import torch
import torch.nn as nn
from torchvision import models, transforms
from captum.attr import LayerGradCam
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import base64
from io import BytesIO

# Preprocess image
def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    input_image = transform(image).unsqueeze(0)
    return input_image, image

# Load model
def load_model(model_path):
    model = models.resnet50(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

# Compute Grad-CAM
def compute_gradcam(model, input_image, target_class):
    grad_cam = LayerGradCam(model, model.layer4[-1])
    attributions = grad_cam.attribute(input_image, target=target_class)
    upsampled_attr = torch.nn.functional.interpolate(
        attributions, size=(224, 224), mode='bilinear', align_corners=False
    )
    return upsampled_attr.squeeze().detach().numpy()

# Visualize and encode
def visualize_gradcam(original_image, gradcam_attr):
    gradcam_attr = (gradcam_attr - gradcam_attr.min()) / (gradcam_attr.max() - gradcam_attr.min())
    heatmap = cm.jet(gradcam_attr)[:, :, :3]
    original_image_np = np.array(original_image.resize((224, 224)))
    overlay = (0.5 * original_image_np / 255.0 + 0.5 * heatmap).clip(0, 1)
    
    # Save overlay as base64 for API
    plt.figure(figsize=(5, 5))
    plt.imshow(overlay)
    plt.axis('off')
    buf = BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close()
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    return img_base64

# Main
def predict_and_explain(image_path, model_path):
    input_image, original_image = preprocess_image(image_path)
    model = load_model(model_path)
    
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
        "confidence": confidence,
        "gradcam_overlay": f"data:image/png;base64,{gradcam_base64}"
    }

# Example usage
image_path = "chest_xray/test/PNEUMONIA/person1_virus_6.jpeg"  # Replace with a test image
model_path = "models/pneumonia_model.pth"
result = predict_and_explain(image_path, model_path)
print(result)