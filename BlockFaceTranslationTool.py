import os
import re
import sys
from pathlib import Path
import cv2
import numpy as np
import skimage as ski
from PIL import Image
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSlider,
                             QSpinBox, QDoubleSpinBox, QComboBox, QLabel, QGroupBox, QPushButton,
                             QFileDialog)
from PyQt5.QtCore import Qt, QPointF
import PyQt5.sip
sys.modules.setdefault('sip', PyQt5.sip)  # landmark .npy files pickle QPoint/QPointF objects,
                                           # whose unpickler does a bare `import sip`, not `PyQt5.sip`
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
import matplotlib.pyplot as plt

# Default folder the file pickers open into -- just a convenience starting
# point, any rabbit/block's CroppedImages folder can be browsed to instead.
DEFAULT_BROWSE_DIR = ('/System/Volumes/Data/ceph/hifu/users/jbonaventura/RabbitRegistrationProj/RabbitData/R24-101/HnE/Block11')

# gui_he2blk.py (the tool that produces Registered/*.png + Landmarks/*.npy)
# saves landmark points in its own downscaled display coordinates
# (image dimensions // sf1234), not full-resolution pixel space -- confirmed
# from its `sf1234 = 3` constant and the `* sf1234` rescale it applies before
# actually using the points for a warp. Must match that constant exactly.
DISPLAY_SCALE = 3

# What the moving image is and which landmark side follows it on save:
#   BLOCKFACE_MODE: moving = a BlockFace CroppedImages TIFF; its Registered PNG and the
#     BlockFace-side landmarks (landmarks[0]) move with it.
#   HNE_RESCAN_MODE: reference = a new rescan's HnE_IMG_####.tif in HnE/BlockNN, moving = the
#     old scan of the same glass slide; the H&E-side landmarks (landmarks[1]) are carried onto
#     the new scan and the Registered PNG is re-rendered from it, so the slide needs no new
#     landmarking.
BLOCKFACE_MODE = "BlockFace"
HNE_RESCAN_MODE = "H&E rescan"
ROTATION_STEPS_PER_DEGREE = 10  # rotation slider resolution: 0.1 degree


def rigid_transform_matrix(angle_deg, dx, dy, center):
    """2x3 forward map from moving-image (x, y) pixels to output pixels: rotate by angle_deg
    about center (counterclockwise as displayed, y pointing down), then shift by (dx, dy)."""
    theta = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(theta), np.sin(theta)],
                         [-np.sin(theta), np.cos(theta)]])
    center = np.asarray(center, dtype=float)
    offset = center - rotation @ center + np.array([dx, dy], dtype=float)
    return np.hstack([rotation, offset[:, None]])


def transform_points(points_xy, matrix):
    """(N, 2) (x, y) points through a 2x3 forward map."""
    points_xy = np.asarray(points_xy, dtype=float)
    return points_xy @ matrix[:, :2].T + matrix[:, 2]


def rigid_transform_image(img, angle_deg, dx, dy, out_shape=None):
    """img rotated by angle_deg about its own centre, then shifted by (dx, dy), on an output
    canvas of out_shape (rows, cols; default img's own), black where nothing maps. With no
    rotation onto its own canvas this is translate_image exactly (no resampling)."""
    h, w = img.shape[:2]
    out_h, out_w = out_shape if out_shape is not None else (h, w)
    if angle_deg == 0 and (out_h, out_w) == (h, w):
        return translate_image(img, dx, dy)
    matrix = rigid_transform_matrix(angle_deg, dx, dy, ((w - 1) / 2, (h - 1) / 2))
    # PIL's AFFINE takes the inverse map: output pixel -> moving-image pixel.
    inverse = cv2.invertAffineTransform(matrix)
    out = Image.fromarray(img).transform((out_w, out_h), Image.Transform.AFFINE,
                                         data=tuple(inverse.ravel()),
                                         resample=Image.Resampling.BILINEAR)
    return np.array(out)


def render_registered_hne(hne_tif_path, landmarks, registered_shape):
    """The Registered PNG for an H&E TIFF and its landmarks, rendered exactly as gui_he2blk.py's
    thin_plate (BGR in and out, TPS from BlockFace to H&E points, rescaled to 0-255 uint8) onto
    the BlockFace grid of registered_shape (rows, cols, channels)."""
    hne_img = cv2.imread(str(hne_tif_path))
    bf_points = np.array([[p.x(), p.y()] for p in landmarks[0]]) * DISPLAY_SCALE
    hne_points = np.array([[p.x(), p.y()] for p in landmarks[1]]) * DISPLAY_SCALE
    splines = ski.transform.ThinPlateSplineTransform()
    splines.estimate(bf_points, hne_points)
    warped = ski.transform.warp(hne_img, splines, output_shape=registered_shape)
    return (warped / np.max(warped) * 255).astype(np.uint8)


def translate_image(img, dx, dy):
    """Shifts img by (dx, dy) pixels, padding revealed edges with black (0)
    and keeping the same array shape. Black matches this pipeline's existing
    background convention in BlockFace CroppedImages TIFFs (see
    BlockFaceToNifti in IntermediateRegProcessingPipeline.py), and content
    pushed past the opposite edge is simply cropped off to preserve size."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)

    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)

    out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out


def parse_rabbit_block(path):
    """Pulls the RabbitID (e.g. R24-104) and Block label (e.g. Block06) out of
    a path under .../RabbitData/<RabbitID>/.../<BlockXX>/..., so translated
    output lands in its own per-rabbit/block subfolder instead of colliding
    with another rabbit's identically-named IMG_XXXX_scatter.tiff file."""
    parts = Path(path).parts
    rabbit_id = next((p for p in parts if re.fullmatch(r'R\d+-\d+', p)), "UnknownRabbit")
    block = next((p for p in parts if re.fullmatch(r'Block\d+', p)), "UnknownBlock")
    return rabbit_id, block


def _find_by_img_number(folder, suffix, img_int):
    """Matches on the numeric value of each filename's digits, not substring
    containment -- mirrors gui_he2blk.py's load_all_from_hne, which avoids a
    slice like 12 false-matching a file that happens to contain '112'."""
    if not folder.exists():
        return None
    candidates = sorted(
        f for f in folder.iterdir()
        if f.suffix.lower() == suffix and not f.name.startswith('._')
        and any(int(n) == img_int for n in re.findall(r'\d+', f.name))
    )
    return candidates[0] if candidates else None


def find_hne_paths(moving_path):
    """Given a BlockFace CroppedImages TIFF path, locates the matching
    Registered PNG and Landmarks .npy for the same slice (either, both, or
    neither may exist). Returns (registered_path, landmarks_path), each None
    if not found."""
    moving_path = Path(moving_path)
    parts = moving_path.parts
    try:
        block_idx = parts.index('BlockFace_RGB')
    except ValueError:
        return None, None

    rabbase = Path(*parts[:block_idx])
    block_name = parts[block_idx + 1]
    hne_block_dir = rabbase / 'HnE' / block_name

    img_int = int(re.search(r'\d+', moving_path.stem).group())
    return _find_registered_and_landmarks(hne_block_dir, img_int)


def _find_registered_and_landmarks(hne_block_dir, img_int):
    reg_path = _find_by_img_number(hne_block_dir / 'Registered', '.png', img_int)
    lm_path = _find_by_img_number(hne_block_dir / 'Landmarks', '.npy', img_int)
    return reg_path, lm_path


def img_number(path):
    """The slice number in an HnE_IMG_####.tif / IMG####Reg.png style filename."""
    return int(re.search(r'\d+', Path(path).stem).group())


def find_rescan_paths(reference_path):
    """Given a new rescan's HnE/BlockNN/HnE_IMG_####.tif, locates that slice's Registered PNG
    and Landmarks .npy in the same block folder. Returns (registered_path, landmarks_path),
    each None if not found."""
    return _find_registered_and_landmarks(Path(reference_path).parent, img_number(reference_path))


class BlockFaceTranslationTool(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BlockFace / H&E Rescan Alignment Tool")
        self.setGeometry(100, 100, 1000, 900)

        self.reference_path = None
        self.reference_arr = None
        self.moving_path = None
        self.moving_arr = None
        self.shifted_arr = None
        self.registered_path = None
        self.registered_arr = None
        self.landmarks_path = None
        self.landmarks = None

        self.init_ui()
        self.update_plot()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        self.figure = plt.figure(figsize=(9, 8))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)
        main_layout.addWidget(self.toolbar)
        main_layout.addWidget(self.canvas)

        controls_box = QGroupBox("Alignment Controls")
        controls_layout = QVBoxLayout()

        # --- Mode ---
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(f"{BLOCKFACE_MODE}: moving = BlockFace TIFF (shifts Reg.png + BlockFace landmarks)",
                                BLOCKFACE_MODE)
        self.mode_combo.addItem(f"{HNE_RESCAN_MODE}: reference = new HnE_IMG tif, moving = old scan "
                                f"(moves H&E landmarks, re-renders Reg.png)", HNE_RESCAN_MODE)
        self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)
        mode_layout.addWidget(self.mode_combo, stretch=1)
        controls_layout.addLayout(mode_layout)

        # --- File pickers ---
        file_layout = QHBoxLayout()
        self.load_ref_btn = QPushButton("Load Reference Image...")
        self.load_ref_btn.clicked.connect(self.load_reference)
        self.ref_label = QLabel("Reference: (none)")
        self.load_moving_btn = QPushButton("Load Image to Translate...")
        self.load_moving_btn.clicked.connect(self.load_moving)
        self.moving_label = QLabel("Moving: (none)")
        file_layout.addWidget(self.load_ref_btn)
        file_layout.addWidget(self.ref_label, stretch=1)
        file_layout.addWidget(self.load_moving_btn)
        file_layout.addWidget(self.moving_label, stretch=1)
        controls_layout.addLayout(file_layout)

        self.hne_status_label = QLabel("Registered H&E / landmarks: (load a moving image first)")
        controls_layout.addWidget(self.hne_status_label)

        # --- X / Y translation sliders, each paired with a spinbox for exact entry ---
        self.x_slider, self.x_spin, x_row = self._make_slider_row("X shift (px):", self.on_shift_changed)
        self.y_slider, self.y_spin, y_row = self._make_slider_row("Y shift (px):", self.on_shift_changed)
        # Counterclockwise as displayed, about the moving image's centre.
        self.rot_slider, self.rot_spin, rot_row = self._make_slider_row(
            "Rotation (deg):", self.on_shift_changed, limit=180, steps_per_unit=ROTATION_STEPS_PER_DEGREE)
        controls_layout.addLayout(x_row)
        controls_layout.addLayout(y_row)
        controls_layout.addLayout(rot_row)

        # --- Opacity slider ---
        opacity_layout = QHBoxLayout()
        self.opacity_label = QLabel("Overlay Opacity: 50%")
        self.opacity_label.setFixedWidth(150)
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setMinimum(0)
        self.opacity_slider.setMaximum(100)
        self.opacity_slider.setValue(50)
        self.opacity_slider.valueChanged.connect(self.on_opacity_changed)
        opacity_layout.addWidget(self.opacity_label)
        opacity_layout.addWidget(self.opacity_slider, stretch=1)
        controls_layout.addLayout(opacity_layout)

        # --- Save + status ---
        save_layout = QHBoxLayout()
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self.save_translated)
        self.status_label = QLabel("")
        save_layout.addWidget(self.save_btn)
        save_layout.addWidget(self.status_label, stretch=1)
        controls_layout.addLayout(save_layout)

        controls_box.setLayout(controls_layout)
        main_layout.addWidget(controls_box)

    def _make_slider_row(self, label_text, on_change, limit=500, steps_per_unit=1):
        """Slider + spinbox pair over -limit..limit. The slider moves in 1/steps_per_unit
        units (QSlider is integer-only), so the spinbox is a QDoubleSpinBox when
        steps_per_unit > 1; the spinbox always holds the value in real units."""
        row = QHBoxLayout()
        row.addWidget(QLabel(label_text))

        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(-limit * steps_per_unit)
        slider.setMaximum(limit * steps_per_unit)
        slider.setValue(0)

        if steps_per_unit == 1:
            spin = QSpinBox()
        else:
            spin = QDoubleSpinBox()
            spin.setDecimals(len(str(steps_per_unit)) - 1)
            spin.setSingleStep(1 / steps_per_unit)
        spin.setMinimum(-limit)
        spin.setMaximum(limit)
        spin.setValue(0)

        # Slider and spinbox stay in sync with each other; either one can drive
        # the value, so blockSignals prevents the mutual updates from looping.
        def slider_to_spin(value):
            spin.blockSignals(True)
            spin.setValue(value if steps_per_unit == 1 else value / steps_per_unit)
            spin.blockSignals(False)
            on_change()

        def spin_to_slider(value):
            slider.blockSignals(True)
            slider.setValue(int(round(value * steps_per_unit)))
            slider.blockSignals(False)
            on_change()

        slider.valueChanged.connect(slider_to_spin)
        spin.valueChanged.connect(spin_to_slider)

        row.addWidget(slider, stretch=1)
        row.addWidget(spin)
        return slider, spin, row

    def _set_shift_range(self, width, height):
        # Wide enough to push the moving image fully out of frame in either
        # direction, since a couple of the flipped-and-rotated slices could
        # plausibly need a shift close to the image's own dimensions.
        self.x_slider.setMinimum(-width)
        self.x_slider.setMaximum(width)
        self.x_spin.setMinimum(-width)
        self.x_spin.setMaximum(width)
        self.y_slider.setMinimum(-height)
        self.y_slider.setMaximum(height)
        self.y_spin.setMinimum(-height)
        self.y_spin.setMaximum(height)

    def load_reference(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Image", DEFAULT_BROWSE_DIR, "TIFF Images (*.tiff *.tif)")
        if not path:
            return
        self.reference_path = path
        self.reference_arr = np.array(Image.open(path))
        self.ref_label.setText(f"Reference: {os.path.basename(path)}")
        self._load_hne_pair()
        self.update_plot()

    def load_moving(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image to Translate", DEFAULT_BROWSE_DIR, "TIFF Images (*.tiff *.tif)")
        if not path:
            return
        self.moving_path = path
        self.moving_arr = np.array(Image.open(path))
        self.moving_label.setText(f"Moving: {os.path.basename(path)}")

        # Reset any shift/rotation left over from a previously loaded image, and
        # size the shift sliders to this image's own dimensions.
        h, w = self.moving_arr.shape[:2]
        self._set_shift_range(w, h)
        self.x_slider.setValue(0)
        self.y_slider.setValue(0)
        self.rot_slider.setValue(0)

        self._load_hne_pair()

        self.update_plot()

    def mode(self):
        return self.mode_combo.currentData()

    def on_mode_changed(self):
        self._load_hne_pair()
        self.update_plot()

    def _load_hne_pair(self):
        """Looks for the slice's Registered H&E PNG + Landmarks .npy: next to the
        moving BlockFace TIFF's H&E block folder in BlockFace mode, next to the
        reference (new scan) in H&E rescan mode."""
        if self.mode() == BLOCKFACE_MODE:
            source_path, needed = self.moving_path, "a moving BlockFace TIFF"
            finder = find_hne_paths
        else:
            source_path, needed = self.reference_path, "the new HnE_IMG tif as reference"
            finder = find_rescan_paths
        if source_path is None:
            self.registered_path = self.landmarks_path = None
            self.registered_arr = self.landmarks = None
            self.hne_status_label.setText(f"Registered H&E / landmarks: (load {needed} first)")
            return
        self.registered_path, self.landmarks_path = finder(source_path)

        self.registered_arr = (np.array(Image.open(self.registered_path))
                               if self.registered_path else None)
        self.landmarks = (np.load(str(self.landmarks_path), allow_pickle=True)
                          if self.landmarks_path else None)

        found = []
        found.append(f"Registered: {self.registered_path.name}" if self.registered_path
                    else "Registered: not found")
        found.append(f"Landmarks: {self.landmarks_path.name}" if self.landmarks_path
                    else "Landmarks: not found")
        self.hne_status_label.setText(" | ".join(found))

    def on_shift_changed(self):
        self.update_plot()

    def on_opacity_changed(self, value):
        self.opacity_label.setText(f"Overlay Opacity: {value}%")
        self.update_plot()

    def update_plot(self):
        self.ax.clear()

        rescan_mode = self.mode() == HNE_RESCAN_MODE
        if self.reference_arr is not None:
            if self.moving_arr is not None:
                if rescan_mode and img_number(self.reference_path) != img_number(self.moving_path):
                    self.status_label.setText(
                        "WARNING: reference and moving slice numbers differ -- not the same slide?")
                elif not rescan_mode and self.reference_arr.shape[:2] != self.moving_arr.shape[:2]:
                    self.status_label.setText(
                        "WARNING: reference and moving image sizes differ -- overlay may look misleading")
            self.ax.imshow(self.reference_arr)

        if self.moving_arr is not None:
            dx, dy, angle = self.current_transform()
            # In rescan mode the old scan is drawn onto the new scan's canvas, which
            # can be a different size; BlockFace mode keeps the moving image's own.
            out_shape = (self.reference_arr.shape[:2]
                         if rescan_mode and self.reference_arr is not None else None)
            self.shifted_arr = rigid_transform_image(self.moving_arr, angle, dx, dy, out_shape)
            opacity = self.opacity_slider.value() / 100
            self.ax.imshow(self.shifted_arr, alpha=opacity)

        if self.reference_arr is None and self.moving_arr is None:
            self.ax.text(0.5, 0.5, "Load a reference and/or moving image to begin",
                         color="gray", ha="center", va="center")

        self.ax.axis('off')
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def current_transform(self):
        """(dx, dy, angle_deg) as currently set."""
        return self.x_slider.value(), self.y_slider.value(), self.rot_slider.value() / ROTATION_STEPS_PER_DEGREE

    def moved_landmark_points(self, points, moving_shape):
        """Landmark points (gui_he2blk display coordinates) carried through the current
        rotation + shift of a moving image of moving_shape, the image they were placed on.
        Display coordinates are image pixels / DISPLAY_SCALE, so they are scaled up, moved
        and scaled back. QPointF keeps the sub-pixel positions a rotation produces."""
        dx, dy, angle = self.current_transform()
        h, w = moving_shape[:2]
        matrix = rigid_transform_matrix(angle, dx, dy, ((w - 1) / 2, (h - 1) / 2))
        xy = np.array([[p.x(), p.y()] for p in points]) * DISPLAY_SCALE
        moved = transform_points(xy, matrix) / DISPLAY_SCALE
        return [QPointF(x, y) for x, y in moved]

    def save_translated(self):
        if self.moving_path is None or self.shifted_arr is None:
            self.status_label.setText("Load an image to move first.")
            return
        if self.mode() == BLOCKFACE_MODE:
            self.save_blockface()
        else:
            self.save_hne_rescan()

    def output_dir(self, path):
        """Desktop output folder for path's rabbit/block. Saved to the Desktop rather
        than back onto ceph -- ceph is a pain to work with for repeated small writes,
        and this also keeps second copies out of the pipeline folders themselves (e.g.
        CroppedImages, which BlockFaceToNifti() globs directly -- a second file there
        would double-count this slice). Check the output, then copy it over by hand."""
        rabbit_id, block = parse_rabbit_block(path)
        out_dir = os.path.join(os.path.expanduser("~/Desktop"),
                               "BlockFaceTranslationTool_Output", rabbit_id, block)
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    def report_saved(self, out_dir, saved):
        dx, dy, angle = self.current_transform()
        message = f"Saved (dx={dx}, dy={dy}, rotation={angle} deg) -> {out_dir}: {', '.join(saved)}"
        print(message)
        self.status_label.setText(message)

    def save_blockface(self):
        moving_name = os.path.basename(self.moving_path)
        out_dir = self.output_dir(self.moving_path)
        Image.fromarray(self.shifted_arr).save(os.path.join(out_dir, moving_name))
        dx, dy, angle = self.current_transform()
        saved = [moving_name]

        # Registered H&E PNG shares the BlockFace TIFF's exact pixel grid
        # (verified: both 2150x2800 for R24-104/Block06), so the identical
        # rotation + shift keeps them aligned with each other.
        if self.registered_arr is not None:
            if self.registered_arr.shape[:2] == self.moving_arr.shape[:2]:
                moved_reg = rigid_transform_image(self.registered_arr, angle, dx, dy)
                Image.fromarray(moved_reg).save(os.path.join(out_dir, self.registered_path.name))
                saved.append(self.registered_path.name)
            else:
                self.status_label.setText(
                    "WARNING: Registered PNG size differs from moving image -- skipped, saved BlockFace only")

        # landmarks[0] is BlockFace-side (moves with the image);
        # landmarks[1] is H&E-side (unchanged -- the H&E slide didn't move).
        if self.landmarks is not None:
            moved_bf_points = self.moved_landmark_points(self.landmarks[0], self.moving_arr.shape)
            np.save(os.path.join(out_dir, self.landmarks_path.name), [moved_bf_points, list(self.landmarks[1])])
            saved.append(self.landmarks_path.name)

        self.report_saved(out_dir, saved)

    def save_hne_rescan(self):
        """New landmarks with the H&E-side points (placed on the old scan) carried onto the
        new scan, and the Registered PNG re-rendered from the new scan with them. The
        BlockFace-side points stay as they are: the BlockFace didn't change."""
        if self.reference_path is None:
            self.status_label.setText("Load the new HnE_IMG tif as the reference first.")
            return
        if self.landmarks is None or self.registered_arr is None:
            self.status_label.setText("Need both the Registered PNG and Landmarks .npy next to the "
                                      "reference -- see the line above the sliders.")
            return
        out_dir = self.output_dir(self.reference_path)

        moved_hne_points = self.moved_landmark_points(self.landmarks[1], self.moving_arr.shape)
        new_landmarks = [list(self.landmarks[0]), moved_hne_points]
        np.save(os.path.join(out_dir, self.landmarks_path.name), new_landmarks)

        registered = render_registered_hne(self.reference_path, new_landmarks, self.registered_arr.shape)
        cv2.imwrite(os.path.join(out_dir, self.registered_path.name), registered)

        self.report_saved(out_dir, [self.landmarks_path.name, self.registered_path.name])


if __name__ == '__main__':
    app = QApplication(sys.argv)
    tool = BlockFaceTranslationTool()
    tool.show()
    sys.exit(app.exec_())
