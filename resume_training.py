from ultralytics import YOLO

# Load last checkpoint
model = YOLO("runs/detect/brain_tumor_detection5/weights/last.pt")

# Resume training
model.train(
    data="backend/detection/data.yaml",
    epochs=50,
    resume=True
)
