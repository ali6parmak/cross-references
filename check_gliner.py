from pathlib import Path
import json
from gliner import GLiNER
from pdf_features import PdfFeatures
from pdf_annotate import PdfAnnotator, Location, Appearance

from configuration import PDFS_DIR, VISUALIZATIONS_DIR, VGT_JSONS_DIR

# Load the large model (it's about 1.5GB, runs fine on CPU if needed)
model = GLiNER.from_pretrained("urchade/gliner_large-v2.1")

COLOR_BY_LABEL = {
    "Legal Provision": "#606060",
    "Statute": "#EED400",
    "ORG": "#C70039",
    "GPE": "#581845",
    "DATE": "#FF5733",
    "COURT": "#008B8B",
    "PERSON": "#FFC300",
    "PRECEDENT": "#FF8C00",
    "PROVISION": "#606060",
    "WITNESS": "#900C3F",
    "RESPONDENT": "#581845",
    "PETITIONER": "#C70039",
    "CASE_NUMBER": "#FF5733",
    "OTHER_PERSON": "#FFC300",
}


def _hex_color_to_rgb(color: str) -> tuple:
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    return (r / 255, g / 255, b / 255, 1)


def _estimate_text_width(text: str) -> float:
    """Estimate text width based on character types for proportional fonts.
    
    Narrow characters (i, l, 1, etc.) take less space.
    Wide characters (m, w, M, W, etc.) take more space.
    """
    narrow_chars = set("il1|![]tfjrtIJLT")
    wide_chars = set("mwMWQOD")
    narrow_count = sum(1 for c in text if c in narrow_chars)
    wide_count = sum(1 for c in text if c in wide_chars)
    normal_count = len(text) - narrow_count - wide_count
    # Estimates: narrow=0.65x, normal=1x, wide=1.4x
    return narrow_count * 0.65 + normal_count * 1.0 + wide_count * 1.4


def annotate_pdf_with_gliner(input_pdf: Path, labels: list[str], mode: str = "whole"):
    """
    Annotate PDF with GLiNER entity labels.
    
    Args:
        input_pdf: Path to input PDF file
        labels: List of entity labels to detect
        mode: Processing mode - "whole", "sentences", or "segments"
    """
    # Create output filename with mode suffix
    pdf_name = input_pdf.stem
    pdf_ext = input_pdf.suffix
    output_pdf = VISUALIZATIONS_DIR / f"{pdf_name}_gliner_{mode}{pdf_ext}"
    
    pdf_features = PdfFeatures.from_pdf_path(input_pdf)
    if pdf_features is None:
        print("Error: Could not load PDF")
        return

    page_heights = {}
    for page, token in pdf_features.loop_tokens():
        page_num = token.page_number
        page_heights[page_num] = page.page_height

    # Build token list and full text
    tokens_list = list(pdf_features.loop_tokens())
    full_text = " ".join([t.content for _, t in tokens_list])
    
    # Process entities based on mode
    if mode == "whole":
        entities = _process_whole_text_gliner(full_text, labels)
    elif mode == "sentences":
        entities = _process_sentences_gliner(full_text, labels)
    elif mode == "segments":
        entities = _process_segments_gliner(input_pdf.stem, labels)
    else:
        raise ValueError(f"Unknown mode: {mode}. Must be 'whole', 'sentences', or 'segments'")
    
    print(f"Found {len(entities)} entities")
    
    # Build token positions with precise character mapping
    token_positions = []
    char_pos_to_token = {}  # Maps character position in text to token index and offset
    
    char_pos = 0
    for idx, (_, token) in enumerate(tokens_list):
        token_text = token.content
        
        token_positions.append(
            {
                "text": token_text,
                "start_char": char_pos,
                "end_char": char_pos + len(token_text),
                "page": token.page_number,
                "left": token.bounding_box.left,
                "top": token.bounding_box.top,
                "bottom": token.bounding_box.bottom,
                "width": token.bounding_box.width,
                "height": token.bounding_box.height,
            }
        )
        
        # Map each character position in this token
        for i in range(len(token_text)):
            char_pos_to_token[char_pos + i] = {
                "token_idx": idx,
                "char_offset": i,
            }
        
        char_pos += len(token_text)
        
        # Add space mapping (except after last token)
        if idx < len(tokens_list) - 1:
            char_pos_to_token[char_pos] = {
                "token_idx": idx,  # Space belongs to previous token
                "char_offset": len(token_text),  # After token
            }
            char_pos += 1

    annotator = PdfAnnotator(str(input_pdf))

    # Process each entity and map it to PDF coordinates
    for entity in entities:
        # GLiNER uses 'start' and 'end' instead of 'start_char' and 'end_char'
        ent_label = entity["label"]
        ent_start = entity["start"]
        ent_end = entity["end"]
        ent_text = entity["text"].strip()
        ent_score = entity.get("score", 0.0)

        if not ent_text or ent_start not in char_pos_to_token:
            continue

        # Find all character positions that belong to this entity (excluding spaces)
        entity_segments = {}  # token_idx -> {token, char_start, char_end}
        
        for char_pos in range(ent_start, min(ent_end, len(full_text))):
            if char_pos not in char_pos_to_token:
                continue
                
            char_info = char_pos_to_token[char_pos]
            token_idx = char_info["token_idx"]
            
            if token_idx >= len(token_positions):
                continue
            
            token_info = token_positions[token_idx]
            char_offset = char_info["char_offset"]
            
            # Skip if this is a space character (spaces are after tokens)
            if char_offset >= len(token_info["text"]):
                continue
            
            # Add or update segment for this token
            if token_idx not in entity_segments:
                entity_segments[token_idx] = {
                    "token": token_info,
                    "char_start": char_offset,
                    "char_end": char_offset + 1,
                }
            else:
                # Extend segment to include this character
                segment = entity_segments[token_idx]
                segment["char_start"] = min(segment["char_start"], char_offset)
                segment["char_end"] = max(segment["char_end"], char_offset + 1)

        if not entity_segments:
            continue

        # Use the segments as-is (they're already accurately mapped)
        refined_segments = entity_segments

        # Group segments by line (same page and similar y-coordinate)
        line_groups = {}
        for token_idx, segment in refined_segments.items():
            token_info = segment["token"]
            page = token_info["page"]
            # Use more precise rounding to group tokens on the same line
            # Round to nearest 0.5 to account for slight variations
            line_key = (page, round(token_info["top"] * 2) / 2)
            
            if line_key not in line_groups:
                line_groups[line_key] = []
            line_groups[line_key].append(segment)

        # Calculate precise positions for each line segment
        for line_key, segments in line_groups.items():
            page, _ = line_key
            
            # Sort segments by left position (x-coordinate)
            segments.sort(key=lambda x: x["token"]["left"])
            
            first_segment = segments[0]
            last_segment = segments[-1]
            
            first_token = first_segment["token"]
            last_token = last_segment["token"]
            
            page_height = page_heights.get(page, first_token["bottom"])

            # Calculate left position with improved accuracy
            char_start = first_segment["char_start"]
            token_text = first_token["text"]
            
            if char_start > 0 and len(token_text) > 0:
                # Entity starts mid-token - calculate proportional width
                prefix = token_text[:char_start]
                
                prefix_width = _estimate_text_width(prefix)
                total_width = _estimate_text_width(token_text)
                
                if total_width > 0:
                    char_width_ratio = prefix_width / total_width
                    # Clamp to reasonable bounds
                    char_width_ratio = max(0.0, min(1.0, char_width_ratio))
                else:
                    # Fallback to simple character ratio
                    char_width_ratio = char_start / len(token_text)
                
                left = first_token["left"] + (first_token["width"] * char_width_ratio)
            else:
                left = first_token["left"]

            # Calculate right position with improved accuracy
            char_end = last_segment["char_end"]
            token_text = last_token["text"]
            
            if char_end < len(token_text) and len(token_text) > 0:
                # Entity ends mid-token
                prefix = token_text[:char_end]
                
                prefix_width = _estimate_text_width(prefix)
                total_width = _estimate_text_width(token_text)
                
                if total_width > 0:
                    char_width_ratio = prefix_width / total_width
                    # Clamp to reasonable bounds
                    char_width_ratio = max(0.0, min(1.0, char_width_ratio))
                else:
                    char_width_ratio = char_end / len(token_text)
                
                right = last_token["left"] + (last_token["width"] * char_width_ratio)
            else:
                right = last_token["left"] + last_token["width"]

            # Use the topmost top and bottommost bottom for multi-token entities
            pdf_bottom = page_height - max(seg["token"]["bottom"] for seg in segments)
            pdf_top = page_height - min(seg["token"]["top"] for seg in segments)

            color = COLOR_BY_LABEL.get(ent_label, "#606060")
            rgb_color = _hex_color_to_rgb(color)

            # Ensure right is always greater than left
            if right <= left:
                right = left + 1
            
            annotator.add_annotation(
                "square",
                Location(
                    x1=left,
                    y1=pdf_bottom,
                    x2=right,
                    y2=pdf_top,
                    page=page - 1,
                ),
                Appearance(stroke_color=rgb_color, stroke_width=1),
            )

            # Add label box only on the first line of multi-line entities
            if line_key == min(line_groups.keys()):
                # Include score in label if available
                label_text = ent_label
                if ent_score > 0:
                    label_text = f"{ent_label} ({ent_score:.2f})"
                
                text_box_size = len(label_text) * 7 + 10
                annotator.add_annotation(
                    "square",
                    Location(
                        x1=left,
                        y1=pdf_bottom - 14,
                        x2=left + text_box_size,
                        y2=pdf_bottom,
                        page=page - 1,
                    ),
                    Appearance(fill=rgb_color),
                )

                annotator.add_annotation(
                    "text",
                    Location(
                        x1=left,
                        y1=pdf_bottom - 12,
                        x2=left + text_box_size,
                        y2=pdf_bottom - 2,
                        page=page - 1,
                    ),
                    Appearance(content=label_text, font_size=9, fill=(1, 1, 1)),
                )

    annotator.write(str(output_pdf))
    print(f"Annotated PDF saved to {output_pdf} ({mode} mode)")


def _process_whole_text_gliner(text: str, labels: list[str]) -> list:
    """Process entire text at once with GLiNER."""
    entities = model.predict_entities(text, labels)
    # Convert GLiNER format to standard format with start/end
    result = []
    for ent in entities:
        result.append({
            "label": ent["label"],
            "start": ent["start"],
            "end": ent["end"],
            "text": ent["text"],
            "score": ent.get("score", 0.0),
        })
    return result


def _process_sentences_gliner(text: str, labels: list[str]) -> list:
    """Process text split by sentences (dots) with GLiNER."""
    # Split by dots but keep track of positions
    sentences = []
    start = 0
    
    # Find all sentence boundaries (dots followed by space or end)
    for i, char in enumerate(text):
        if char == ".":
            # Check if this is a sentence boundary (followed by space or end)
            if i + 1 >= len(text) or text[i + 1] == " ":
                sentences.append((start, i + 1))  # Include the dot
                start = i + 1
                # Skip space if present
                if i + 1 < len(text) and text[i + 1] == " ":
                    start += 1
    
    # Add remaining text if any
    if start < len(text):
        sentences.append((start, len(text)))
    
    entities = []
    for sent_start, sent_end in sentences:
        sentence = text[sent_start:sent_end]
        if not sentence.strip():
            continue
            
        # Run GLiNER on sentence
        sentence_entities = model.predict_entities(sentence, labels)
        for ent in sentence_entities:
            # Map entity positions back to full text
            entities.append({
                "label": ent["label"],
                "start": sent_start + ent["start"],
                "end": sent_start + ent["end"],
                "text": ent["text"],
                "score": ent.get("score", 0.0),
            })
    
    return entities


def _process_segments_gliner(pdf_name: str, labels: list[str]) -> list:
    """Process text using segments from JSON file with GLiNER."""
    segments_file = VGT_JSONS_DIR / f"{pdf_name}.json"
    
    if not segments_file.exists():
        print(f"Warning: Segments file not found: {segments_file}")
        return []
    
    segments = json.load(open(segments_file))
    entities = []
    
    # Load full PDF text for matching
    pdf_path = PDFS_DIR / f"{pdf_name}.pdf"
    pdf_features = PdfFeatures.from_pdf_path(pdf_path)
    if pdf_features is None:
        print(f"Error: Could not load PDF {pdf_path}")
        return []
    
    full_text = " ".join([t.content for _, t in pdf_features.loop_tokens()])
    search_offset = 0
    
    for segment in segments:
        segment_text = segment.get("text", "").strip()
        if not segment_text:
            continue
        
        # Process segment with GLiNER
        segment_entities = model.predict_entities(segment_text, labels)
        for ent in segment_entities:
            ent_text = ent["text"].strip()
            if not ent_text:
                continue
            
            # Try to find entity text in full text, starting from current search position
            # This handles cases where segments appear in order in the PDF
            search_start = full_text.find(ent_text, search_offset)
            
            if search_start == -1:
                # If not found from offset, try searching from beginning
                # (entity might appear in a different segment order)
                search_start = full_text.find(ent_text)
            
            if search_start != -1:
                entities.append({
                    "label": ent["label"],
                    "start": search_start,
                    "end": search_start + len(ent_text),
                    "text": ent_text,
                    "score": ent.get("score", 0.0),
                })
                # Update search offset to avoid finding the same entity multiple times
                search_offset = max(search_offset, search_start + len(ent_text))
    
    return entities


def check_gliner_simple():
    """Simple text example (original functionality)."""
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
        print(f"{entity['text']} => {entity['label']} (score: {entity.get('score', 0.0):.3f})")


def check_gliner_pdf():
    """Process PDF file and create visualizations for all three modes."""
    pdf_path = PDFS_DIR / "cejil3.pdf"
    
    if not pdf_path.exists():
        print(f"Error: PDF file not found: {pdf_path}")
        return
    
    # Define the labels you want to find
    labels = ["Legal Provision", "Statute"]
    
    # Generate visualizations for all three modes
    print("Processing with 'whole' mode...")
    annotate_pdf_with_gliner(pdf_path, labels, mode="whole")
    
    print("Processing with 'sentences' mode...")
    annotate_pdf_with_gliner(pdf_path, labels, mode="sentences")
    
    print("Processing with 'segments' mode...")
    annotate_pdf_with_gliner(pdf_path, labels, mode="segments")
    
    print("\nAll visualizations generated!")


if __name__ == "__main__":
    # Uncomment one of these:
    # check_gliner_simple()  # Simple text example
    check_gliner_pdf()  # PDF visualization