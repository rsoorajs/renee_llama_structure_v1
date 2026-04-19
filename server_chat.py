import sys
from inference import LLaMA

if 'LLaMA' in globals():
    setattr(sys.modules['__main__'], 'LLaMA', LLaMA)
    print(f"Successfully patched __main__ module with LLaMA class: {getattr(sys.modules['__main__'], 'LLaMA', 'Not Found')}")
else:
    print("ERROR: LLaMA class not found in current script's globals. Cannot patch __main__ module. Check your import statement.")
    # You might want to raise an error here or handle this failure appropriately
from fastapi import FastAPI, Request, Body 
import os

from pydantic import BaseModel
import torch
from typing import Union, List
from renee_model import load_renee_model,get_device
import uvicorn

app = FastAPI()
model = load_renee_model()

class Message(BaseModel):
    role: str  # "user", "assistant", or "system"
    content: str

# For data Validation 
class DialogRequest(BaseModel):
    prompt: str
    messages: List[Message]

@app.get("/")
def read_root():
    return {"message": "FastAPI is working!"}

@app.post("/generate")
def generate_text(request: DialogRequest= Body(...)):
    print("Received request:", request)
    device = get_device()
    try:
        with torch.no_grad():
            dialogs = [ [msg.dict() for msg in request.messages] ]
            out_tokens, out_texts = model.chat_completion(
                dialogs=dialogs, max_gen_len=None, device=device
            )
        return {"status_code":200,"response": out_texts[0]}
    except Exception as e:
        return {"status_code":500,"response": f"An error occurred: {str(e)}"}

# def generate_text(request: PromptRequest):
#     return {"message": f"You said: {request.prompt}"}


