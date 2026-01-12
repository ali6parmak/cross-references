from pathlib import Path

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
PDFS_DIR = DATA_DIR / "pdfs"
VISUALIZATIONS_DIR = DATA_DIR / "visualizations"
VGT_JSONS_DIR = DATA_DIR / "vgt_jsons"

if __name__ == "__main__":
    print(DATA_DIR)
    print(PDFS_DIR)
    print(VISUALIZATIONS_DIR)
    print(VGT_JSONS_DIR)