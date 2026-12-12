from src.plantguard.inference import PlantDiseasePredictor

_predictor = None

def get_predictor():
    global _predictor

    if _predictor is None:
        print("Loading ResNet50 model...")
        _predictor = PlantDiseasePredictor()
        print("ResNet50 model loaded successfully!")

    return _predictor

def predict_image(image):
    predictor = get_predictor()
    return predictor.predict(image)