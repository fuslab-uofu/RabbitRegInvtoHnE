import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import re
import pandas as pd
import math
import ast

from TileUtils import CziScene, hne_czi_dir
from RabbitPathFinder import load_czi_path_overrides

#Now to add pointing so we can go from rabbit number and block to all of this-
rab_ID='R24-082'
block_no='block04'
# H&E labels (e.g. ["4a", "5a"]) to restrict the run to - None converts every slide in the block
ONLY_LABELS = ["4a", "5a"]

# #Path to Savepoint-
BaseSavePath="//System/Volumes/Data/ceph/hifu/users/jbonaventura/RabbitRegistrationProj/RabbitData"
# Destination folder always capitalized "Block##", independent of block_no's casing (source paths below keep using block_no as-is)
block_num_str = re.findall(r'\d+', block_no)[0]
dest_block_no = f"Block{block_num_str}"
save_dirpath=os.path.join(BaseSavePath, rab_ID, "HnE", dest_block_no)
if not os.path.exists(save_dirpath):
    os.makedirs(save_dirpath)

#With this we can do-
BaseCephPath="/System/Volumes/Data/ceph/hifu/animal_data/IACUC1800/"
#Path to CSV-
csv_dirpath=os.path.join(BaseCephPath, rab_ID, rab_ID + "_BlockFaceImages",block_no,"csv_files")
files = [f for f in os.listdir(csv_dirpath) if f.endswith('csv')]
sorted_filenames = sorted(files, key=lambda x: float(re.findall(r'\d+', x)[0]))
csv_file=sorted_filenames[-1]
csv_filepath=os.path.join(csv_dirpath, csv_file)
#Load in the csv file to get the proper term to rename czi files-
df = pd.read_csv(csv_filepath)
csv_array = df.to_numpy()
match_vals=[]
for i in range(csv_array.shape[0]):
    if not pd.isna(csv_array[i,2]):
        for val in csv_array[i, 2].split(';'):
            match_vals.append([val,ast.literal_eval(csv_array[i,0])[0].split('_')[1]])
        #Sort out which images have HnE slides and grab image number with HnE index-
        #match_vals.append([csv_array[i,2].split(';'), ast.literal_eval(csv_array[i,0])[0].split('_')[1]])
match_array = np.array(match_vals)

#Path to CZI directory-
czi_dirpath=hne_czi_dir(rab_ID, block_no)
czi_path_overrides = load_czi_path_overrides()
for file in os.listdir(czi_dirpath):
    #Can edit for funky naming stuff that may go on-
    if "_" in file:
        full_path = os.path.join(czi_dirpath, file)
        file_name = os.path.splitext(os.path.basename(full_path))[0]

        first_try = file_name.split("_")[-2]
        idx = np.where(match_array == first_try)[0]
        try:
            image_tag = str(match_array[idx, 1][0])
            HnE_Label = first_try
        except IndexError:
            second_try = file_name.split("_")[-1]
            idx = np.where(match_array == second_try)[0]
            try:
                image_tag = str(match_array[idx, 1][0])
                HnE_Label = second_try
            except IndexError:
                print(f"No CSV match found for '{file}' (tried '{first_try}' and '{second_try}'). "
                      f"Assuming clerical error, skipping.")
                continue
        if ONLY_LABELS is not None and HnE_Label not in ONLY_LABELS:
            continue
        # Compared by filename, not full path, since the pinned path's mount prefix can
        # differ from czi_dirpath's
        pinned_path = czi_path_overrides.get((rab_ID, int(block_num_str), HnE_Label))
        if pinned_path and os.path.basename(pinned_path) != file:
            print(f"Skipping '{file}': label '{HnE_Label}' is pinned to {pinned_path} in CZIPathOverrides.csv")
            continue
        print(f"Matched '{file}' -> label '{HnE_Label}', image_tag '{image_tag}'")

        czi_img = CziScene(full_path).read_downsampled(1/20)
        # plt.imshow(czi_img)
        # plt.show()

        #Save Image as Tiff-
        new_file_path = os.path.join(save_dirpath, "HnE_IMG_"+ image_tag + ".tif")
        CImage = Image.fromarray(czi_img)
        CImage.save(new_file_path, 'TIFF')


