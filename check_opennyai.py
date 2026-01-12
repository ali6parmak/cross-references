from pathlib import Path
import spacy
from pdf_features import PdfFeatures
from pdf_annotate import PdfAnnotator, Location, Appearance

from configuration import PDFS_DIR, VISUALIZATIONS_DIR

nlp = spacy.load("en_legal_ner_sm")

COLOR_BY_LABEL = {
    "ORG": "#C70039",
    "GPE": "#581845",
    "DATE": "#FF5733",
    "COURT": "#008B8B",
    "PERSON": "#FFC300",
    "PRECEDENT": "#FF8C00",
    "PROVISION": "#606060",
    "STATUTE": "#EED400",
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


def annotate_pdf_with_labels(input_pdf: Path):
    output_pdf = VISUALIZATIONS_DIR / f"{input_pdf.name}"
    pdf_features = PdfFeatures.from_pdf_path(input_pdf)
    if pdf_features is None:
        print("Error: Could not load PDF")
        return

    page_heights = {}
    for page, token in pdf_features.loop_tokens():
        page_num = token.page_number
        page_heights[page_num] = page.page_height

    # Build token list and text for spaCy
    tokens_list = list(pdf_features.loop_tokens())
    text = " ".join([t.content for _, t in tokens_list])
    doc = nlp(text)
    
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

    for ent in doc.ents:
        ent_label = ent.label_
        ent_start = ent.start_char
        ent_end = ent.end_char
        ent_text = ent.text.strip()

        if not ent_text or ent_start not in char_pos_to_token:
            continue

        # Find all character positions that belong to this entity (excluding spaces)
        entity_segments = {}  # token_idx -> {token, char_start, char_end}
        
        for char_pos in range(ent_start, min(ent_end, len(text))):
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
                text_box_size = len(ent_label) * 7 + 10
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
                    Appearance(content=ent_label, font_size=9, fill=(1, 1, 1)),
                )

    annotator.write(str(output_pdf))
    print(f"Annotated PDF saved to {output_pdf}")


def check_cejil3():
    annotate_pdf_with_labels(PDFS_DIR / "cejil3.pdf")
    pdf_features = PdfFeatures.from_pdf_path("pdfs/cejil3.pdf")
    if pdf_features is None:
        return
    text = " ".join([t.content for _, t in pdf_features.loop_tokens()])
    doc = nlp(text)
    for ent in doc.ents:
        print(ent, ent.label_)


if __name__ == "__main__":
    check_cejil3()
