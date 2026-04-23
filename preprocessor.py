import itertools
# import json
import math
# import os
# import pickle

import monai.transforms as transforms
# import nibabel
import numpy as np
# from joblib import Parallel, delayed
from skimage.transform import resize
# from utils.utils import get_task_code, make_empty_dir

from configs import  patch_size, spacings, task


class Preprocessor:
    def __init__(self, target_spacing, image, label, image_spacings, modality= 'MR'):
        self.target_spacing = target_spacing
        self.image = image
        self.label = label
        self.image_spacings = image_spacings
        self.modality = modality
        self.patch_size = [128, 128, 128]
        nonzero = True if self.modality != "CT" else False
        self.normalize_intensity = transforms.NormalizeIntensity(nonzero=nonzero, channel_wise=True)

    def run(self):
        image, label = self.preprocess_pair(self.image, self.label, self.image_spacings)
        return image, label

    def preprocess_pair(self, image, label, image_spacings):
        orig_shape = image.shape[1:]
        bbox = transforms.utils.generate_spatial_bounding_box(image)
        image = transforms.SpatialCrop(roi_start=bbox[0], roi_end=bbox[1])(image)
        image_metadata = np.vstack([bbox, orig_shape, image.shape[1:]])
        if label is not None:
            label = transforms.SpatialCrop(roi_start=bbox[0], roi_end=bbox[1])(label)

        image, label = self.resample(image, label, image_spacings)
        # if self.modality == "CT":
        #     image = np.clip(image, self.ct_min, self.ct_max)
        image = self.normalize(image)
        image, label = self.standardize(image, label)
        return image, label

    def resample(self, image, label, image_spacings):
        if self.target_spacing != image_spacings:
            image, label = self.resample_pair(image, label, image_spacings)
        return image, label

    def standardize(self, image, label):
        pad_shape = self.calculate_pad_shape(image)
        image_shape = image.shape[1:]
        if pad_shape != image_shape:
            paddings = [(pad_sh - image_sh) / 2 for (pad_sh, image_sh) in zip(pad_shape, image_shape)]
            image = self.pad(image, paddings)
            label = self.pad(label, paddings)
        return image, label

    def normalize(self, image):
        return self.normalize_intensity(image)

    def save(self, image, label, fname, image_metadata):
        mean, std = np.round(np.mean(image, (1, 2, 3)), 2), np.round(np.std(image, (1, 2, 3)), 2)
        if self.verbose:
            print(f"Saving {fname} shape {image.shape} mean {mean} std {std}")
        self.save_npy(image, fname, "_x.npy")
        if label is not None:
            self.save_npy(label, fname, "_y.npy")
        if image_metadata is not None:
            self.save_npy(image_metadata, fname, "_meta.npy")

    def load_pair(self, pair):
        image = self.load_nifty(pair["image"] if isinstance(pair, dict) else pair)
        image_spacing = self.load_spacing(image)
        image = image.get_fdata().astype(np.float32)
        image = self.standardize_layout(image)

        if self.training:
            label = self.load_nifty(pair["label"]).get_fdata().astype(np.uint8)
            label = self.standardize_layout(label)
        else:
            label = None

        return image, label, image_spacing

    def resample_pair(self, image, label, spacing):
        shape = self.calculate_new_shape(spacing, image.shape[1:])
        if self.check_anisotrophy(spacing):
            image = self.resample_anisotrophic_image(image, shape)
            if label is not None:
                label = self.resample_anisotrophic_label(label, shape)
        else:
            image = self.resample_regular_image(image, shape)
            if label is not None:
                label = self.resample_regular_label(label, shape)
        image = image.astype(np.float32)
        if label is not None:
            label = label.astype(np.uint8)
        return image, label

    def calculate_pad_shape(self, image):
        min_shape = self.patch_size[:]
        image_shape = image.shape[1:]
        if len(min_shape) == 2:  # In 2D case we don't want to pad depth axis.
            min_shape.insert(0, image_shape[0])
        pad_shape = [max(mshape, ishape) for mshape, ishape in zip(min_shape, image_shape)]
        return pad_shape

    # def get_intensities(self, pair):
    #     image = self.load_nifty(pair["image"]).get_fdata().astype(np.float32)
    #     label = self.load_nifty(pair["label"]).get_fdata().astype(np.uint8)
    #     foreground_idx = np.where(label > 0)
    #     intensities = image[foreground_idx].tolist()
    #     return intensities

    # def collect_intensities(self):
    #     intensities = self.run_parallel(self.get_intensities, "training")
    #     intensities = list(itertools.chain(*intensities))
    #     self.ct_min, self.ct_max = np.percentile(intensities, [0.5, 99.5])
    #     self.ct_mean, self.ct_std = np.mean(intensities), np.std(intensities)

    # def get_spacing(self, pair):
    #     image = nibabel.load(os.path.join(self.data_path, pair["image"]))
    #     spacing = self.load_spacing(image)
    #     return spacing

    # def collect_spacings(self):
    #     spacing = self.run_parallel(self.get_spacing, "training")
    #     spacing = np.array(spacing)
    #     target_spacing = np.median(spacing, axis=0)
    #     if max(target_spacing) / min(target_spacing) >= 3:
    #         lowres_axis = np.argmin(target_spacing)
    #         target_spacing[lowres_axis] = np.percentile(spacing[:, lowres_axis], 10)
    #     self.target_spacing = list(target_spacing)

    def check_anisotrophy(self, spacing):
        def check(spacing):
            return np.max(spacing) / np.min(spacing) >= 3

        return check(spacing) or check(self.target_spacing)

    def calculate_new_shape(self, spacing, shape):
        spacing_ratio = np.array(spacing) / np.array(self.target_spacing)
        new_shape = (spacing_ratio * np.array(shape)).astype(int).tolist()
        return new_shape

    # def save_npy(self, image, fname, suffix):
    #     np.save(os.path.join(self.results, fname.replace(".nii.gz", suffix)), image, allow_pickle=False)

    # def run_parallel(self, func, exec_mode):
    #     return Parallel(n_jobs=self.args.n_jobs)(delayed(func)(pair) for pair in self.metadata[exec_mode])

    # def load_nifty(self, fname):
    #     return nibabel.load(os.path.join(self.data_path, fname))

    # @staticmethod
    # def load_spacing(image):
    #     return image.header["pixdim"][1:4].tolist()[::-1]

    @staticmethod
    def pad(image, padding):
        pad_d, pad_w, pad_h = padding
        return np.pad(
            image,
            (
                (0, 0),
                (math.floor(pad_d), math.ceil(pad_d)),
                (math.floor(pad_w), math.ceil(pad_w)),
                (math.floor(pad_h), math.ceil(pad_h)),
            ),
        )

    # @staticmethod
    # def standardize_layout(data):
    #     if len(data.shape) == 3:
    #         data = np.expand_dims(data, 3)
        return np.transpose(data, (3, 2, 1, 0))

    @staticmethod
    def resize_fn(image, shape, order, mode):
        return resize(image, shape, order=order, mode=mode, cval=0, clip=True, anti_aliasing=False)

    def resample_anisotrophic_image(self, image, shape):
        resized_channels = []
        for image_c in image:
            resized = [self.resize_fn(i, shape[1:], 3, "edge") for i in image_c]
            resized = np.stack(resized, axis=0)
            resized = self.resize_fn(resized, shape, 0, "constant")
            resized_channels.append(resized)
        resized = np.stack(resized_channels, axis=0)
        return resized

    def resample_regular_image(self, image, shape):
        resized_channels = []
        for image_c in image:
            resized_channels.append(self.resize_fn(image_c, shape, 3, "edge"))
        resized = np.stack(resized_channels, axis=0)
        return resized

    def resample_anisotrophic_label(self, label, shape):
        depth = label.shape[1]
        reshaped = np.zeros(shape, dtype=np.uint8)
        shape_2d = shape[1:]
        reshaped_2d = np.zeros((depth, *shape_2d), dtype=np.uint8)
        n_class = np.max(label)
        for class_ in range(1, n_class + 1):
            for depth_ in range(depth):
                mask = label[0, depth_] == class_
                resized_2d = self.resize_fn(mask.astype(float), shape_2d, 1, "edge")
                reshaped_2d[depth_][resized_2d >= 0.5] = class_

        for class_ in range(1, n_class + 1):
            mask = reshaped_2d == class_
            resized = self.resize_fn(mask.astype(float), shape, 0, "constant")
            reshaped[resized >= 0.5] = class_
        reshaped = np.expand_dims(reshaped, 0)
        return reshaped

    def resample_regular_label(self, label, shape):
        reshaped = np.zeros(shape, dtype=np.uint8)
        n_class = np.max(label)
        for class_ in range(1, n_class + 1):
            mask = label[0] == class_
            resized = self.resize_fn(mask.astype(float), shape, 1, "edge")
            reshaped[resized >= 0.5] = class_
        reshaped = np.expand_dims(reshaped, 0)
        return reshaped