import re
import medspacy
from negspacy.negation import Negex
from negspacy.termsets import termset

nlp = medspacy.load(medspacy_enable='default')
nlp.max_length=2000000

# Sentence-based filtering
nlp.add_pipe("sentencizer")
def load_metastasis_words(filepath):
    keywords = [] 
    with open(filepath, "r", encoding="utf-8") as f: 
        for line in f: 
            parts = [w.strip().lower() for w in line.split(",") if w.strip()] 
            keywords.extend(parts) 
    return keywords

mets_words = load_metastasis_words("config/expanded_metastasis_terms.txt") # specify metastasis keyword

# Negation detection
ts=termset("en_clinical") # Specify termset
patterns=ts.get_patterns() # Specify negation patterns

nlp.add_pipe("negex", config={"neg_termset":patterns, "ent_types":["METS"],"extension_name":"negex","chunk_prefix":["no"]},last=True) # Label entities as "METS"
ruler=nlp.add_pipe("entity_ruler", before="negex")

patterns = []
for w in mets_words:
    token_pattern=[{"LOWER":token} for token in w.split()]
    patterns.append({"label":"METS","pattern":token_pattern})

ruler.add_patterns(patterns)

def fix_missing_space(text):
    return re.sub(r'\.(?=[A-Za-z])', '. ', text)

def clean_text(text): 
    text=fix_missing_space(text)
    text = text.lower() 
    return text.strip()

# Define preprocessing pipeline
def preprocess_doc(doc):
    mets_sentences=[]
    contains_keyword=False
    contains_negated_keyword=False

    for sent in doc.sents:
        for ent in sent.ents:
            if ent.label_=="METS":
                contains_keyword= True
                if getattr(ent._,"negex",False):
                    contains_negated_keyword=True
                mets_sentences.append(sent.text.lower().strip())
                break #avoid duplicate append of there are multiple entities in a single sentence.
       
    #If there are not entities in the note, return the full, original note
    if not mets_sentences:
        revised_note=doc.text.lower().strip() 
        
    #If entities are detected, join the sentences (containing entities) with a space.
    else:
        revised_note=" ".join(mets_sentences)
        
    # Include a "revised_note" column with preprocesssed note, "contains_keyword" column (binary), and "contains_negated_keyword" column (binary) 
    return(revised_note, contains_keyword, contains_negated_keyword)

# Example usage of the preprocessing code
text = "CT shows that patient has several hepatic lesions demonstrating metastasis. Evidence of pleural effusions with probable malignancy."
doc = nlp(clean_text(text))
revised_note = preprocess_doc(doc)
print(revised_note)