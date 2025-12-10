# eval_mllm.py
import argparse, os, json
from tqdm.auto import tqdm
import torch
from torch.utils.data import DataLoader
import evaluate

from data.prepare_fusion import FusionDataset
from models.med_flamingo import MedFlamingoPEFTWrapper, load_medflamingo_from_repo
from models.llava_med import LLaVAMedPEFT, load_llava_med
from models.mumc_adapter import MUMCFusionModel

def evaluate_medflamingo(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # load model
    base = load_medflamingo_from_repo(cfg['base_model'], device=str(device))
    wrapper = MedFlamingoPEFTWrapper(base, lora_r=cfg.get('lora_r',8), lora_alpha=cfg.get('lora_alpha',16), target_modules=cfg.get('target_modules'), device=str(device))
    wrapper.model.eval()

    ds = FusionDataset(cfg['test_json'], text_tokenizer_name=cfg.get('text_encoder_name'), decoder_tokenizer_name=cfg.get('decoder'), img_size=cfg.get('img_size',224), max_text=cfg.get('max_input',256), max_target=cfg.get('max_target',128))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False)

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")

    preds = []
    refs = []
    results = []

    for batch in tqdm(loader):
        pixel = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attn = batch['attention_mask'].to(device)
        # ground truth
        gt_texts = []
        for lbl in batch['labels']:
            lab_ids = [int(x) for x in lbl if int(x) != -100]
            gt = wrapper.model.tokenizer.decode(lab_ids, skip_special_tokens=True)
            gt_texts.append(gt)
        # generate
        with torch.no_grad():
            gen_texts = wrapper.generate(pixel_values=pixel, input_ids=input_ids, attention_mask=attn, max_length=cfg.get('max_target',128), num_beams=cfg.get('num_beams',4))
        for gt, pred, inp_ids in zip(gt_texts, gen_texts, batch['input_ids']):
            input_text = wrapper.model.tokenizer.decode(inp_ids, skip_special_tokens=True)
            preds.append(pred)
            refs.append(gt)
            results.append({
                "input": input_text,
                "prediction": pred,
                "ground_truth": gt
            })

    # compute metrics
    bleu_res = bleu.compute(predictions=[p.split() for p in preds], references=[[r.split()] for r in refs])
    rouge_res = rouge.compute(predictions=preds, references=refs)
    meteor_res = meteor.compute(predictions=preds, references=refs)

    print("Med-Flamingo eval:")
    print("BLEU:", bleu_res)
    print("ROUGE:", rouge_res)
    print("METEOR:", meteor_res)

    os.makedirs(cfg['eval_output'], exist_ok=True)
    out_path = os.path.join(cfg['eval_output'], "medflamingo_results.jsonl")
    with open(out_path, "w") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Saved detailed results to", out_path)


def evaluate_llava_med(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_llava_med(cfg['base_model'], device=str(device))
    wrapper = LLaVAMedPEFT(base, lora_r=cfg.get('lora_r',8), target_modules=cfg.get('target_modules'), device=str(device))
    wrapper.model.eval()

    ds = FusionDataset(cfg['test_json'], text_tokenizer_name=cfg.get('text_encoder_name'), decoder_tokenizer_name=cfg.get('decoder'), img_size=cfg.get('img_size',224), max_text=cfg.get('max_input',256), max_target=cfg.get('max_target',128))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False)

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")

    preds = []
    refs = []
    results = []

    for batch in tqdm(loader):
        pixel = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attn = batch['attention_mask'].to(device)
        gt_texts = []
        for lbl in batch['labels']:
            lab_ids = [int(x) for x in lbl if int(x) != -100]
            gt = wrapper.model.tokenizer.decode(lab_ids, skip_special_tokens=True)
            gt_texts.append(gt)
        with torch.no_grad():
            gen_texts = wrapper.generate(pixel_values=pixel, input_ids=input_ids, attention_mask=attn, max_length=cfg.get('max_target',128), num_beams=cfg.get('num_beams',4))
        for gt, pred, inp_ids in zip(gt_texts, gen_texts, batch['input_ids']):
            input_text = wrapper.model.tokenizer.decode(inp_ids, skip_special_tokens=True)
            preds.append(pred)
            refs.append(gt)
            results.append({
                "input": input_text,
                "prediction": pred,
                "ground_truth": gt
            })

    print("LLaVA-Med eval:")
    bleu_res = bleu.compute(predictions=[p.split() for p in preds], references=[[r.split()] for r in refs])
    rouge_res = rouge.compute(predictions=preds, references=refs)
    meteor_res = meteor.compute(predictions=preds, references=refs)
    print("BLEU:", bleu_res)
    print("ROUGE:", rouge_res)
    print("METEOR:", meteor_res)

    os.makedirs(cfg['eval_output'], exist_ok=True)
    out_path = os.path.join(cfg['eval_output'], "llava_med_results.jsonl")
    with open(out_path, "w") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Saved detailed results to", out_path)


def evaluate_mumc(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MUMCFusionModel(image_encoder_name=cfg.get('timm_name','resnet50'),
                            text_encoder_name=cfg.get('text_encoder_name','bert-base-uncased'),
                            decoder_name=cfg.get('decoder'),
                            d_model=cfg.get('d_model',768),
                            device=str(device))
    model.load_state_dict(torch.load(cfg['model_path']))  # path tới checkpoint
    model.to(device)
    model.eval()

    ds = FusionDataset(cfg['test_json'], text_tokenizer_name=cfg.get('text_encoder_name'), decoder_tokenizer_name=cfg.get('decoder'), img_size=cfg.get('img_size',224), max_text=cfg.get('max_input',256), max_target=cfg.get('max_target',128))
    loader = DataLoader(ds, batch_size=cfg['batch_size'], shuffle=False)

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")
    meteor = evaluate.load("meteor")

    preds = []
    refs = []
    results = []

    for batch in tqdm(loader):
        pixel = batch['pixel_values'].to(device)
        input_ids = batch['input_ids'].to(device)
        attn = batch['attention_mask'].to(device)
        gt_texts = []
        for lbl in batch['labels']:
            lab_ids = [int(x) for x in lbl if int(x) != -100]
            gt = wrapper.model.tokenizer.decode(lab_ids, skip_special_tokens=True)
            gt_texts.append(gt)
        with torch.no_grad():
            gen = model(pixel_values=pixel, input_ids=input_ids, attention_mask=attn, max_length=cfg.get('max_target',128), num_beams=cfg.get('num_beams',4))
        preds_texts = [model.decoder.tokenizer.decode(g, skip_special_tokens=True) for g in gen]
        for pred, gt, inp_ids in zip(preds_texts, gt_texts, batch['input_ids']):
            input_txt = model.decoder.tokenizer.decode(inp_ids, skip_special_tokens=True)
            preds.append(pred)
            refs.append(gt)
            results.append({
                "input": input_txt,
                "prediction": pred,
                "ground_truth": gt
            })

    print("MUMC eval:")
    bleu_res = bleu.compute(predictions=[p.split() for p in preds], references=[[r.split()] for r in refs])
    rouge_res = rouge.compute(predictions=preds, references=refs)
    meteor_res = meteor.compute(predictions=preds, references=refs)
    print("BLEU:", bleu_res)
    print("ROUGE:", rouge_res)
    print("METEOR:", meteor_res)

    os.makedirs(cfg['eval_output'], exist_ok=True)
    out_path = os.path.join(cfg['eval_output'], "mumc_results.jsonl")
    with open(out_path, "w") as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("Saved detailed results to", out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config))

    # convert numeric strings if needed
    for key in ["batch_size","max_input","max_target","img_size","num_beams"]:
        if key in cfg and isinstance(cfg[key], str):
            cfg[key] = int(cfg[key])
    if "lr" in cfg and isinstance(cfg["lr"], str):
        cfg["lr"] = float(cfg["lr"])

    if cfg['finetune_model'] == "medflamingo":
        evaluate_medflamingo(cfg)
    elif cfg['finetune_model'] == "llava_med":
        evaluate_llava_med(cfg)
    elif cfg['finetune_model'] == "mumc":
        evaluate_mumc(cfg)
    else:
        raise ValueError("Unknown model type for eval")

if __name__ == "__main__":
    main()
