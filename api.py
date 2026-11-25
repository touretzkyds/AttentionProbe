from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch

from utils import ModelManager

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_manager = ModelManager(
    "google/flan-t5-large",
    device="cuda" if torch.cuda.is_available() else "cpu"
)

model_manager.load_model()
model_manager.model.eval()
tokenizer = model_manager.tokenizer


class AttentionRequest(BaseModel):
    sentence: str


@app.post("/attention")
def get_attention(request: AttentionRequest):
    try:
        sentence = request.sentence.strip()

        inputs = tokenizer(
            sentence,
            return_tensors="pt",
            return_attention_mask=True
        ).to(model_manager.device)

        tokens = tokenizer.convert_ids_to_tokens(
            inputs.input_ids[0]
        )

        with torch.no_grad():
            encoder_outputs = model_manager.model.encoder(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                output_attentions=True,
                return_dict=True
            )

        attentions = [
            layer[0].detach().cpu().tolist()
            for layer in encoder_outputs.attentions
        ]

        return {
            "sentence": sentence,
            "tokens": tokens,
            "num_layers": len(attentions),
            "num_heads": len(attentions[0]),
            "attentions": attentions
        }

    except Exception as e:
        print(f"\n--- ERROR IN /attention ENDPOINT ---\n{e}\n")
        raise HTTPException(status_code=500, detail=str(e))
