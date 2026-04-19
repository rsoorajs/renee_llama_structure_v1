import torch
from inference import LLaMA

prompts = [
    "Simply put, the theory of relativity states that ",
    "If Google was an french company founded in paris, it would",
    # Few shot promt
    """Translate English to german:
    sea otter => Seeotter
    peppermint => Pfefferminze
    plush girafe => Plüschgirafe
    cheese =>""",
    # Zero shot prompt
    """Tell me if the following person is actually Doraemon disguised as human:
    Name: Umar Jamil
    Decision: 
    """
]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
# Load the model
load_path = './renee_llm/model.pth'
try:
    torch.serialization.add_safe_globals([LLaMA])
    loaded_model = torch.load(load_path, weights_only=False, map_location=torch.device("cpu") )
    loaded_model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_model.to(device)
    print("Custom LLaMA model loaded successfully (with weights_only=False)!")
except Exception as e:
    print(f"An error occurred while loading the model: {e}")


out_tokens, out_texts = (loaded_model.text_completion(prompts, max_gen_len=32, device=device))
print(out_texts)


