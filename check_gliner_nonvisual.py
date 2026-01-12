from gliner import GLiNER

# Load the large model (it's about 1.5GB, runs fine on CPU if needed)
model = GLiNER.from_pretrained("urchade/gliner_large-v2.1")

text = """
Pursuant to Article 17 of the GDPR, the data subject has the right to erasure. 
This is further clarified in Art. 17(3), which provides exceptions. 
Compliance with Section 4 of the Companies Act is also required.
"""

# Define the labels you want to find
labels = ["Legal Provision", "Statute"]

# Run prediction
entities = model.predict_entities(text, labels)

for entity in entities:
    print(f"{entity['text']} => {entity['label']}")
