import os
import torch
from transformers import ViTImageProcessor, ViTForImageClassification
from PIL import Image

class AnemiaModel:
    def __init__(self):
        # Path where the fine-tuned model should be placed by the user
        self.fine_tuned_path = os.path.join(os.path.dirname(__file__), "fine_tuned_vit")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if os.path.exists(self.fine_tuned_path):
            print(f"Loading fine-tuned model from {self.fine_tuned_path}...")
            self.processor = ViTImageProcessor.from_pretrained(self.fine_tuned_path)
            self.model = ViTForImageClassification.from_pretrained(self.fine_tuned_path)
            self.is_simulated = False
        else:
            print("Fine-tuned model not found. Falling back to generic base model simulation.")
            # Using a base pre-trained Vision Transformer model as a placeholder
            self.model_name = "google/vit-base-patch16-224"
            self.processor = ViTImageProcessor.from_pretrained(self.model_name)
            self.model = ViTForImageClassification.from_pretrained(self.model_name)
            self.is_simulated = True
        
        self.model.to(self.device)
        self.model.eval()

    def predict(self, image: Image.Image):
        # Format the image for the model
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
        
        probs = torch.nn.functional.softmax(logits, dim=-1)
        
        if self.is_simulated:
            # A mock implementation: mapping output logic to a deterministic "Anemic" vs "Non-Anemic" probability
            top_idx = probs.argmax(-1).item()
            risk_score = (top_idx % 100) / 100.0
            diagnosis = "Anemia Detected" if risk_score > 0.6 else "No Anemia Detected"
            
            return {
                "diagnosis": diagnosis,
                "confidence_score": float(risk_score),
                "simulated": True,
                "message": "Note: Using generic ViT model. Please run train_dl_model.py and move the model to api/fine_tuned_vit."
            }
        else:
            # Real implementation using the fine-tuned model
            # Based on id2label={0: "Non-Anemic", 1: "Anemic"}
            predicted_class_idx = probs.argmax(-1).item()
            confidence_score = probs[0][predicted_class_idx].item()
            
            diagnosis = "Anemia Detected" if predicted_class_idx == 1 else "No Anemia Detected"
            
            return {
                "diagnosis": diagnosis,
                "confidence_score": float(confidence_score),
                "simulated": False,
                "message": "Prediction generated using fine-tuned Vision Transformer."
            }

# Global singleton to keep model in memory
_anemia_model_instance = None

def get_model() -> AnemiaModel:
    global _anemia_model_instance
    if _anemia_model_instance is None:
        _anemia_model_instance = AnemiaModel()
    return _anemia_model_instance
