from ultralytics import YOLO

def main():
    # Load the base lightweight model
    model = YOLO("yolov8n.pt")

    # Start the custom fine-tuning process
    # epochs=10 is a quick test run. Increase to 30 or 50 later for higher accuracy!
    model.train(
        data="data.yaml", 
        epochs=10, 
        imgsz=640, 
        device="cpu"  # Change to device=0 if you have an NVIDIA GPU installed
    )

if __name__ == "__main__":
    main()