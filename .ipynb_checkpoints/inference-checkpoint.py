# inference.py
import argparse
from PIL import Image
from models.text2text import Text2TextModel
from models.image2text import Image2TextModel
from models.image_text_fusion import ImageTextFusionModel
from transformers import AutoTokenizer

def run_text2text(model_dir, findings):
    m = Text2TextModel(model_name=model_dir)
    print("OUTPUT:", m.generate(findings))

def run_image2text(model_dir, image_path):
    m = Image2TextModel(vision_model="google/vit-base-patch16-224-in21k", text_model=model_dir)
    img = Image.open(image_path).convert("RGB")
    print("OUTPUT:", m.generate(img))

def run_image_text_fusion(model_dir, image_path, findings, fusion_type="concat"):
    m = ImageTextFusionModel(model_name=model_dir, fusion_type=fusion_type)
    img = Image.open(image_path).convert("RGB")
    print("OUTPUT:", m.generate(img, findings))

# basic CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["text", "image", "fusion"], required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--image", default=None)
    parser.add_argument("--findings", default=None)
    parser.add_argument("--fusion_type", choices=["concat", "dot"], default="concat")
    args = parser.parse_args()

    if args.mode == "text":
        run_text2text(args.model_dir, args.findings)
    elif args.mode == "image":
        run_image2text(args.model_dir, args.image)
    elif args.mode == "fusion":
        run_image_text_fusion(args.model_dir, args.image, args.findings, args.fusion_type)
    else:
        print("Invalid mode selected.")
