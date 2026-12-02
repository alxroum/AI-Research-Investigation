from pathlib import Path
from urllib.request import urlretrieve
from datasets import load_dataset
from PIL import Image
import vizualizer as vs
from uncommon_data import load_whoops

# This program is responsible for setting up the project. This includes setting up the data and model.

# common images
# flickr8k = load_dataset("jxie/flickr8k", split="train")

# common_img_visualizer = vs.Visualizer(True, flickr8k, 4, 4)

# common_img_visualizer.display()

# uncommon images

rare_species = load_dataset("imageomics/rare-species", split="train")

uncommon_img_visualizer = vs.Visualizer(False, rare_species, 4, 4)

uncommon_img_visualizer.display()

# uncommon images 2: weird images (WHOOPS!)
# whoops = load_whoops()

# whoops_visualizer = vs.Visualizer(True, whoops, 4, 4)

# whoops_visualizer.display()
