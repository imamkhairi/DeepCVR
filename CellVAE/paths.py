import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
DATA_DIR_3D = os.path.join(PROJECT_ROOT, "cell_data", "3D")
DATA_DIR_2D = os.path.join(PROJECT_ROOT, "cell_data", "2D")
E1000_DIR = os.path.join(PROJECT_ROOT, "cell_data", "e1000")
OPENSCIVIS_DIR = os.path.join(PROJECT_ROOT, "cell_data", "open_scivis")
OPENSCIVIS_DIP_DIR = os.path.join(PROJECT_ROOT, "cell_data", "open_scivis_dip")
CHECKPOINT_DIR = os.path.join(CURRENT_DIR, "checkpoints")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
