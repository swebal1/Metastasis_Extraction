import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor, BitsAndBytesConfig

medgemma_path = "path_to_locally_saved_model"

max_context_tokens = 4096  # reduced for memory safety
max_gen_tokens = 15        # enough for "Metastasis: YES/NO"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

tokenizer = AutoTokenizer.from_pretrained(
    medgemma_path,
    trust_remote_code=True,
    local_files_only=True
)

processor = AutoProcessor.from_pretrained(
    medgemma_path,
    trust_remote_code=True,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    medgemma_path,
    quantization_config=bnb_config,
    device_map="auto",  
    offload_folder="path_to_offload_folder",  # CPU offload folder
    trust_remote_code=True,
    local_files_only=True
)
model.eval()

# Ensure tokenizer has pad token
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

# Test Prompt (overall metastasis) on one example note
note_tokens = tokenizer(note, return_tensors="pt").input_ids
if note_tokens.shape[1] > (max_context_tokens - max_gen_tokens):
    note_tokens = note_tokens[:, -(max_context_tokens - max_gen_tokens):]
    note = tokenizer.decode(note_tokens[0], skip_special_tokens=True)
    print(f"Note truncated to last {note_tokens.shape[1]} tokens to fit context window.")


def build_prompt(note: str) -> str:
    system_prompt = """Determine whether the clinical note states that the patient has metastatic cancer.

Do not infer potential metastasis. Strictly use the context provided in the note.
Ignore metastasis in patient's medical history and focus on their present illness.

Answer only in one line:
Metastasis: YES
or
Metastasis: NO

Do not explain further.
"""
    return f"""{system_prompt}

Clinical Note:
{note}

Answer:
"""

note = "Patient presents with non-small cell lung cancer with pleural effusions. There are hepatic lesions suspicious for metastasis. Biopsy results confirm no secondary malignancies."
prompt = build_prompt(note)

inputs = tokenizer(prompt, return_tensors="pt")

device = next(model.parameters()).device

inputs = {k: v.to(device) for k, v in inputs.items()}

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_GEN_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

# Decode only generated part (after prompt)
generated_text = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
clean_text = generated_text.replace("Ġ", " ").strip()

answer_line = next((line for line in clean_text.split("\n") if line.strip()), "").strip()
print(answer_line)