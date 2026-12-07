import os
import re
import glob
import numpy as np
import pandas as pd
import cv2
from scipy.ndimage import label, binary_opening, binary_closing

from RabbitPathFinder import load_czi_path_overrides


def swap_channel_order(img):
    # Zeiss CZIs store brightfield RGB natively as BGR (pixel_type="bgr24"); aicspylibczi
    # returns those bytes as-is with no conversion, and pylibCZIrw always tags written
    # output as bgr24 regardless of content - so this same reversal is applied once on
    # read (BGR -> RGB) and again just before writing (RGB -> BGR) to match the fixed tag.
    return img[..., ::-1]


def downsample_tile(tile_img, scale_factor):
    # INTER_AREA is the standard choice for shrinking - area-averages rather than
    # naively sampling, avoiding aliasing when reducing by a large factor like 20x
    new_w = max(1, int(round(tile_img.shape[1] * scale_factor)))
    new_h = max(1, int(round(tile_img.shape[0] * scale_factor)))
    return cv2.resize(tile_img, (new_w, new_h), interpolation=cv2.INTER_AREA)


# Which scene (QuPath's "ScanRegion<N>") to use for each CZI that holds more than one,
# keyed by filename without .czi. There is no default: any scene can hold real tissue,
# so a multi-scene CZI missing from here raises an error instead of being guessed at.
CZI_SCENES = {
    "HnE_R24-101_H11_5a_5x": 0,
}


class CziScene:
    """Reads one scene of a mosaic CZI. Every script that turns a CZI into an image
    must go through this, so their outputs share the same origin and extent."""

    def __init__(self, path):
        # Imported here because scripts that never open a CZI also import TileUtils,
        # and their environments may not have aicspylibczi.
        from aicspylibczi import CziFile
        self.czifile = CziFile(path)
        self.meta = self.czifile.meta

        scenes = sorted({s for dims in self.czifile.get_dims_shape()
                         for s in range(*dims.get("S", (0, 1)))})
        if len(scenes) == 1:
            self.scene = None  # nothing to select between
            self.bbox = self.czifile.get_mosaic_bounding_box()
        else:
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem not in CZI_SCENES:
                raise ValueError(f"{path} has multiple scenes {scenes}: check them in QuPath and "
                                 f"add '{stem}' to CZI_SCENES in TileUtils.py")
            self.scene = CZI_SCENES[stem]
            if self.scene not in scenes:
                raise ValueError(f"{path}: CZI_SCENES selects scene {self.scene}, but it only has {scenes}")
            self.bbox = self.czifile.get_all_mosaic_scene_bounding_boxes()[self.scene]
            print(f"{os.path.basename(path)}: using scene {self.scene} of {scenes}")
        self._scene_dim = {} if self.scene is None else {"S": self.scene}

    def tile_bounding_boxes(self):
        return self.czifile.get_all_mosaic_tile_bounding_boxes(C=0, **self._scene_dim)

    def read_tile(self, m_index):
        # read_image has no scale_factor - always native/full resolution (unlike read_mosaic),
        # and reads straight from that tile's subblock, with no stitching/blending from neighbors
        tile_img, _ = self.czifile.read_image(M=m_index, C=0, **self._scene_dim)
        return swap_channel_order(np.squeeze(tile_img))

    def read_downsampled(self, scale_factor):
        """RGB image of the whole scene, with unscanned areas white."""
        bbox = self.bbox
        if self.scene is None:
            img = self.czifile.read_mosaic(
                C=0, scale_factor=scale_factor,
                region=(bbox.x, bbox.y, bbox.w, bbox.h),
                background_color=(1, 1, 1),
            )[0, :, :, :]
            return swap_channel_order(img)

        # read_mosaic can't select a scene, and cropping to this scene's bbox would still
        # include other scenes' tiles where the bboxes overlap - so place this scene's
        # tiles one by one. Size is truncated, not rounded, to match read_mosaic's.
        height, width = int(bbox.h * scale_factor), int(bbox.w * scale_factor)
        img = np.full((height, width, 3), 255, dtype=np.uint8)
        for tile_info, tile_bbox in self.tile_bounding_boxes().items():
            tile = downsample_tile(self.read_tile(tile_info.m_index), scale_factor)
            x0 = int(round((tile_bbox.x - bbox.x) * scale_factor))
            y0 = int(round((tile_bbox.y - bbox.y) * scale_factor))
            y1, x1 = min(y0 + tile.shape[0], height), min(x0 + tile.shape[1], width)
            img[y0:y1, x0:x1] = tile[:y1 - y0, :x1 - x0]
        return img


def make_tissue_mask(img_rgb, sat_threshold=30, min_component_area=500,
                     morph_open_radius=3, morph_close_radius=10):
    # Convert to HSV and pull the saturation channel — tissue is stained (high sat),
    # background and debris are near-white (low sat)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]

    # Threshold saturation to get an initial binary tissue mask
    binary = (sat > sat_threshold).astype(np.uint8)

    # Morphological opening — erode then dilate, removes small isolated noise specks
    open_struct = np.ones((morph_open_radius, morph_open_radius), dtype=bool)
    binary = binary_opening(binary, structure=open_struct).astype(np.uint8)

    # Morphological closing — dilate then erode, fills small holes within tissue regions
    close_struct = np.ones((morph_close_radius, morph_close_radius), dtype=bool)
    binary = binary_closing(binary, structure=close_struct).astype(np.uint8)

    # Label connected components and discard anything smaller than min_component_area —
    # eliminates debris and tiling artifacts that survived the morphological steps
    labeled, _ = label(binary)
    component_sizes = np.bincount(labeled.ravel())
    keep = np.where(component_sizes >= min_component_area)[0]
    keep = keep[keep != 0]  # label 0 is background
    mask = np.isin(labeled, keep).astype(np.uint8)

    return mask


def tiling_tool(twoDIm, tile_size):
    #Mask out background->
    rgbmean = np.mean(twoDIm, axis=2)
    whiteIm=np.where(rgbmean>210,0,1)
    twoDIm= twoDIm * whiteIm[:, :, np.newaxis]
    yrem= twoDIm.shape[0]%tile_size
    if yrem:
        ystart= yrem//2
        ycount=int(twoDIm.shape[0]//tile_size)
    else:
        ycount=int(twoDIm.shape[0]/tile_size)
        ystart=0
    xrem= twoDIm.shape[1]%tile_size
    if xrem:
        xstart= xrem//2
        xcount=int(twoDIm.shape[1]//tile_size)
    else:
        xcount=int(twoDIm.shape[1]/tile_size)
        xstart=0

    tilesList=[]
    for row in range(ycount):
        for col in range(xcount):
            tile = twoDIm[ystart+row*tile_size:ystart+(row+1)*tile_size, xstart+col*tile_size:xstart+(col+1)*tile_size, :]
            zero_mask = np.all(tile == 0, axis=-1)  # shape: (H, W) boolean
            zero_count = np.sum(zero_mask)
            if zero_count < (tile_size**2)/6:
                org= [ystart+row*tile_size, xstart+col*tile_size]
                tilesList.append(org)

    tilesarray=np.asarray(tilesList)
    return tilesarray


def load_landmarks(hne_path, img_number):
    """Load the landmarks .npy file containing img_number from the Landmarks folder inside hne_path."""
    landmarks_dir = os.path.join(hne_path, 'Landmarks')
    filepath = next(os.path.join(landmarks_dir, f) for f in os.listdir(landmarks_dir)
                    if img_number in f and f.endswith('.npy') and not f.startswith('._'))
    return np.load(filepath, allow_pickle=True)


def get_bf_slice_index(bf_cropped_dir, img_number):
    """Return the NIfTI slice index of the blockface image matching img_number.
    All tiffs (including _scatter_fill) are included in ordering to match NIfTI build order,
    but the match only targets _scatter.tiff files."""
    all_files = sorted(f for f in os.listdir(bf_cropped_dir)
                       if f.endswith('.tiff') and not f.startswith('._'))
    match = next(f for f in all_files if img_number in f and f.endswith('_scatter.tiff'))
    return all_files.index(match)


def hne_czi_dir(rab_ID, block, ceph_base='/System/Volumes/Data/ceph/hifu'):
    # Raw CZI folder for one rabbit block. Folder name casing isn't consistent across rabbits
    # (e.g. _HnE_5x vs _HnE_5X, block04 vs Block04), so both levels are matched ignoring case.
    rabbit_dir = os.path.join(ceph_base, 'animal_data/IACUC1800', rab_ID)
    hne_dirs = [d for d in os.listdir(rabbit_dir) if d.lower().startswith(f"{rab_ID}_hne_".lower())]
    if not hne_dirs:
        raise FileNotFoundError(f"No HnE directory found for {rab_ID} in {rabbit_dir}")
    hne_dir = os.path.join(rabbit_dir, hne_dirs[0])
    block_dirs = [d for d in os.listdir(hne_dir) if d.lower() == block.lower()]
    if not block_dirs:
        raise FileNotFoundError(f"No {block} folder found in {hne_dir}")
    return os.path.join(hne_dir, block_dirs[0])


def CSV_HnE_label_lookup(rab_ID, block, file_numb, ceph_base='/System/Volumes/Data/ceph/hifu'):
    # H&E slide label (e.g. '4a') the BlockFace CSV records for BlockFace image number file_numb
    BaseCephPath = os.path.join(ceph_base, 'animal_data/IACUC1800/')
    block_no = block.lower()
    # Path to CSV-
    bf_candidates = glob.glob(os.path.join(BaseCephPath, rab_ID, rab_ID + "_Block*"))
    csv_dirpath = os.path.join(bf_candidates[0], block_no, "csv_files")
    #Find last CSV from that directory->
    files = [f for f in os.listdir(csv_dirpath) if f.endswith('csv')]
    sorted_filenames = sorted(files, key=lambda x: float(re.findall(r'\d+', x)[0]))
    csv_file = sorted_filenames[-1]
    csv_filepath = os.path.join(csv_dirpath, csv_file)
    # Load in the csv file to get the proper term to rename czi files-
    df = pd.read_csv(csv_filepath, header=None)
    row = df[df.iloc[:, 0].str.contains(file_numb)]
    return row.iloc[0, 2].split(';')[0]


def CSV_CZI_lookup(rab_ID, block, file_numb, ceph_base='/System/Volumes/Data/ceph/hifu'):
    czi_name = CSV_HnE_label_lookup(rab_ID, block, file_numb, ceph_base=ceph_base)
    # Slides pinned in CZIPathOverrides.csv win over the folder scan below, which takes the
    # first filename match and so can't choose between competing copies of one label
    block_num = int(re.findall(r'\d+', block)[0])
    pinned_path = load_czi_path_overrides().get((rab_ID, block_num, czi_name))
    if pinned_path:
        return pinned_path
    czi_dirpath = hne_czi_dir(rab_ID, block, ceph_base=ceph_base)
    czi_file = next(f for f in os.listdir(czi_dirpath) if re.search(r'(?<!\d)' + re.escape(czi_name), f))
    czi_path = os.path.join(czi_dirpath, czi_file)
    return czi_path
