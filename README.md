# Metastasis_Extraction
This project sought to evaluate distinct LLM-based methods for classification of 1) overall metastasis status at any site and 2) brain/CNS metastasis in clinical notes from non-small cell lung cancer patients. This repo holds the preprocessing, training, and evaluation code used to assess three distinct LLM-based methods. 

In this repo, please find the following code files:

expanded_metastasis_terms.txt: Keywords used for text preprocessing pipeline. Derived from: https://github.com/stamang/CLEVER/tree/master

01_Preprocessing.py: The keyword-based pipeline used to filter clinical notes, used as a noise reduction strategy prior to note annotation and/or model input.

02_GatorTron_fine-tuning.py: Fine-tuning of GatorTron-base for overall metastasis classification.

03_Llama3.py: Zero-shot prompting of Llama 3.1-70B-instruct for overall metastasis classification.

04_MedGemma.py: Zero-shot prompting of MedGemma 27B-text-it for overall metastasis classification.
