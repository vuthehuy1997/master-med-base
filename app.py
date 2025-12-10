# app.py
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from inference import run_text2text, run_image2text
import tempfile, shutil, subprocess

app = FastAPI(title="MIMIC Impression Gen API")

@app.post("/predict/text")
async def predict_text(findings: str = Form(...), model_dir: str = Form("t5-base")):
    # call inference.run_text2text — here we simply import Text2TextModel for direct call
    from models.text2text import Text2TextModel
    model = Text2TextModel(model_name=model_dir)
    out = model.generate(findings)
    return JSONResponse({"prediction": out})

@app.post("/predict/image")
async def predict_image(file: UploadFile = File(...), model_dir: str = Form("facebook/bart-base")):
    from models.image2text import Image2TextModel
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    contents = await file.read()
    tmp.write(contents); tmp.flush()
    model = Image2TextModel(text_model=model_dir)
    from PIL import Image
    img = Image.open(tmp.name).convert("RGB")
    out = model.generate(img)
    return JSONResponse({"prediction": out})
