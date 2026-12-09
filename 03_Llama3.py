from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from accelerate import infer_auto_device_map
import torch

llama3 = "path_to_locally_saved_model"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

max_memory = {
    0: "44GiB",
    1: "44GiB",
    "cpu": "120GiB"
}

model = AutoModelForCausalLM.from_pretrained(
    llama3,
    device_map="auto",   
    max_memory=max_memory,
    quantization_config=bnb_config,
    low_cpu_mem_usage=True,
    torch_dtype=torch.float16,
    local_files_only=True
)

tokenizer = AutoTokenizer.from_pretrained(llama3, local_files_only=True)
model.eval()

# Test Prompt (overall metastasis) on one example note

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

# Synthetic note
note = "Patient presents with non-small cell lung cancer with pleural effusions. There are hepatic lesions suspicious for metastasis. Biopsy results confirm no secondary malignancies."

max_input_tokens = 8000  
max_gen_tokens = 5       

note_tokens = tokenizer(note, return_tensors="pt").input_ids

if note_tokens.shape[1] > (max_input_tokens - max_gen_tokens):
    note_tokens = note_tokens[:, -(max_input_tokens - max_gen_tokens):]
    truncated_note = tokenizer.decode(note_tokens[0], skip_special_tokens=True)
    print(f"Note truncated to last {note_tokens.shape[1]} tokens to fit context window.")
else:
    truncated_note = note


prompt = build_prompt(truncated_note)

inputs = tokenizer(prompt, return_tensors="pt")


with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_gen_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
clean_text = generated_text.replace("Ġ", " ").strip()


answer_line = next((line for line in clean_text.split("\n") if line.strip()), "").strip()
print(answer_line)
