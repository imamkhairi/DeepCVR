import os
import cv2
import re
import numpy as np

def get_index(file_name: str) -> int:
    m = re.search(r"\((\d+),(\d+),(\d+)\)\.jpg$", file_name)
    idx = int(m.group(3))

    return idx

class Preprocessor:
    def __init__(self) -> None:
        self.data_dir = None

    def __call__(self, *args, **kwds) -> np.ndarray:
        self.data_dir = kwds.get("data_dir", None)
        file_name = self.data_dir.split("/")[-1]
        # print(f"Processing category: {file_name}")

        slices = [None] * 11
        for file in os.listdir(self.data_dir):
            img = cv2.imread(os.path.join(self.data_dir, file), cv2.IMREAD_GRAYSCALE)
            img = img / 255.0

            idx = get_index(file)
            slices[idx] = img

        slices = np.array(slices)
        slices = np.expand_dims(slices, axis=0)
        return file_name, slices