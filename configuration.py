from pathlib import Path

ROOT_DIR = Path(__file__).parent
PDFS_DIR = ROOT_DIR / "pdfs"
VISUALIZATIONS_DIR = ROOT_DIR / "visualizations"
VGT_JSONS_DIR = ROOT_DIR / "vgt_jsons"

if __name__ == "__main__":
    print(ROOT_DIR)
    print(PDFS_DIR)
    print(VISUALIZATIONS_DIR)
    print(VGT_JSONS_DIR)