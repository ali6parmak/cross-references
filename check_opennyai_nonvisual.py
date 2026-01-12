import json
import spacy
from pdf_features import PdfFeatures
from configuration import PDFS_DIR, VGT_JSONS_DIR

nlp = spacy.load("en_legal_ner_sm")


def check_cejil3():
    pdf_features = PdfFeatures.from_pdf_path(PDFS_DIR / "cejil3.pdf")
    if pdf_features is None:
        return
    text = " ".join([t.content for _, t in pdf_features.loop_tokens()])
    texts = text.split(".")
    entities = []
    for text in texts:
        doc = nlp(text)
        for ent in doc.ents:
            entities.append(ent)
    print("num of entities:", len(entities))


def check_cejil3_segments():
    segments = json.load(open(VGT_JSONS_DIR / "cejil3.json"))
    entities = []
    for segment in segments:
        text = segment["text"]
        doc = nlp(text)
        for ent in doc.ents:
            entities.append(ent)
    print("num of entities:", len(entities))


if __name__ == "__main__":
    check_cejil3()
    # check_cejil3_segments()
