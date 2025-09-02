import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

# Paths
data_dir = "dataset"
save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)

# Filter only glaucoma and normal
selected_classes = ['glaucoma', 'normal']

# Transforms
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Dataset
full_dataset = datasets.ImageFolder(data_dir, transform=transform)

# Filter dataset
class_to_idx = {cls: idx for cls, idx in full_dataset.class_to_idx.items()
                if cls in selected_classes}
filtered_indices = [i for i, (_, label) in enumerate(full_dataset.samples)
                    if full_dataset.classes[label] in selected_classes]

filtered_dataset = torch.utils.data.Subset(full_dataset, filtered_indices)
full_dataset.classes = selected_classes
full_dataset.class_to_idx = {cls: i for i, cls in enumerate(selected_classes)}

print("Filtered class mapping:", full_dataset.class_to_idx)
print("Final classes:", full_dataset.classes)

# DataLoader
train_loader = DataLoader(filtered_dataset, batch_size=32, shuffle=True)

# Model builder
def create_model(base_model_fn):
    model = base_model_fn(pretrained=True)
    if hasattr(model, 'fc'):  # ResNet
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, len(selected_classes))
    elif hasattr(model, 'classifier'):  # DenseNet, MobileNet
        if isinstance(model.classifier, nn.Sequential):
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, len(selected_classes))
        else:
            in_features = model.classifier.in_features
            model.classifier = nn.Linear(in_features, len(selected_classes))
    return model

# Create models
models_list = [
    create_model(models.resnet18),
    create_model(models.densenet121),
    create_model(models.mobilenet_v2)
]

# Loss and optimizers
criterion = nn.CrossEntropyLoss()
optimizers = [optim.Adam(m.parameters(), lr=0.001) for m in models_list]

# Train
num_epochs = 2  # Reduced to 2 epochs for faster training

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for idx, model in enumerate(models_list):
    print(f"\nTraining Model {idx+1}")
    model = model.to(device)
    optimizer = optimizers[idx]

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        model.train()
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (i+1) % 5 == 0:
                print(f"Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    # Save model
    torch.save(model.state_dict(),
               os.path.join(save_dir, f"model_{idx+1}.pth"))
    print(f"Model {idx+1} saved to {save_dir}")
