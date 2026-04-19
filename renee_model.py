import sys
from inference import LLaMA

if 'LLaMA' in globals():
    setattr(sys.modules['__main__'], 'LLaMA', LLaMA)
    print(f"Successfully patched __main__ module with LLaMA class: {getattr(sys.modules['__main__'], 'LLaMA', 'Not Found')}")
else:
    print("ERROR: LLaMA class not found in current script's globals. Cannot patch __main__ module. Check your import statement.")
    # You might want to raise an error here or handle this failure appropriately


import torch
import os

 
def load_renee_model():
    load_path = './renee_llm/model.pth'
   
    # Load the model
    try:
        torch.serialization.add_safe_globals([LLaMA])
        loaded_model = torch.load(load_path, weights_only=False, map_location=torch.device("cuda"))
        loaded_model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loaded_model.to(device)
        print("Custom LLaMA model loaded successfully (with weights_only=False)!")
        return loaded_model
    except Exception as e:
        print(f"An error occurred while loading the model: {e}")
        return None
    


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# model = load_renee_model()
# if model is not None:
#     device = get_device()
#     out_tokens, out_texts = (model.text_completion(["Once upon a time"], max_gen_len=32, device=device))
#     print(out_texts)


if __name__ == "__main__":
    model = load_renee_model()
    if model is not None:
        device = get_device()
        out_tokens, out_texts = (model.text_completion(["Once upon a time"], max_gen_len=32, device=device))
        print(out_texts)