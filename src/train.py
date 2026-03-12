import os
import torch
import albumentations as A
from torch.utils.data import DataLoader

from dataset import SegmentationDataset
from model import get_model

IMAGE_DIR = "../dataset/images"
MASK_DIR = "../dataset/masks"

device = "cuda" if torch.cuda.is_available() else "cpu"

images = sorted(os.listdir(IMAGE_DIR))
masks = sorted(os.listdir(MASK_DIR))

image_paths = [os.path.join(IMAGE_DIR,i) for i in images]
mask_paths = [os.path.join(MASK_DIR,i) for i in masks]

transform = A.Compose([
    A.Resize(256,256),
    A.HorizontalFlip(p=0.5),
])

dataset = SegmentationDataset(image_paths,mask_paths,transform)

loader = DataLoader(dataset,batch_size=4,shuffle=True)

model = get_model().to(device)

loss_fn = torch.nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(),lr=0.0001)

EPOCHS = 20

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for images,masks in loader:

        images = images.to(device)
        masks = masks.to(device)

        preds = model(images)

        loss = loss_fn(preds,masks)

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} Loss {total_loss}")

torch.save(model.state_dict(),"unet_model.pth")