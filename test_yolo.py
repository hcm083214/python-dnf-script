from ultralytics import YOLO
def test():
    model = YOLO("yolov8n.pt")
    model('1.png', show=True, conf=0.25, save=True)
    
def test_yolo():
    model = YOLO("yolov8n.pt")
    model.train(data="data.yaml", epochs=10)    
    
if __name__ == '__main__':
    test_yolo()    