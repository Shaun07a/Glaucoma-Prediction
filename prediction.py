import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import sys
import os

# Define the classes
classes = ['normal', 'glaucoma']

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Function to create model and load weights
def create_model(base_model_fn, path):
    model = base_model_fn(weights=None)  # no pretrained weights
    
    if hasattr(model, 'fc'):  # ResNet
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(classes))
    elif hasattr(model, 'classifier'):  # DenseNet, MobileNet
        if isinstance(model.classifier, nn.Linear):  # DenseNet
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, len(classes))
        elif isinstance(model.classifier, nn.Sequential):  # MobileNet
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, len(classes))
    else:
        raise ValueError("Unknown model type")

    model.load_state_dict(torch.load(path, map_location=torch.device('cpu')))
    model.eval()
    return model

# Majority voting for ensemble
def ensemble_predict(models, image_tensor):
    predictions = []
    with torch.no_grad():
        for model in models:
            outputs = model(image_tensor)
            _, predicted = torch.max(outputs, 1)
            predictions.append(predicted.item())

    # Majority voting
    final_prediction = max(set(predictions), key=predictions.count)
    return final_prediction

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python prediction.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"Error: Image path '{image_path}' does not exist.")
        sys.exit(1)

    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    # Model paths
    model_dir = r"C:\Users\SHAUN\OneDrive\Desktop\Glaucoma Prediction 2\saved_models"
    model_paths = [
        os.path.join(model_dir, "model_1.pth"),
        os.path.join(model_dir, "model_2.pth"),
        os.path.join(model_dir, "model_3.pth"),
    ]

    # Load models
    models_list = [
        create_model(models.resnet18, model_paths[0]),
        create_model(models.densenet121, model_paths[1]),
        create_model(models.mobilenet_v2, model_paths[2]),
    ]

    # Predict
    prediction = ensemble_predict(models_list, image_tensor)
    print(f"Predicted class: {classes[prediction]}")
