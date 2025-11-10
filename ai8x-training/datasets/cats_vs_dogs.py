###################################################################################################
#
# Copyright (C) 2022 Maxim Integrated Products, Inc. All Rights Reserved.
#
# Maxim Integrated Products, Inc. Default Copyright Notice:
# https://www.maximintegrated.com/en/aboutus/legal/copyrights.html
#
###################################################################################################
"""
Cats and Dogs Datasets
"""

# ===== Essential Imports =====
import os
import errno
import shutil
import sys

import torch
import torchvision
from torchvision import transforms

import ai8x
import numpy  # kept for parity with original file

# ===== PIL setup (robustness to truncated/corrupt images) =====
from PIL import Image, ImageFile, UnidentifiedImageError
ImageFile.LOAD_TRUNCATED_IMAGES = True  # allow reading slightly corrupted JPGs

# ===== Torch 2.x-only import guarded for Torch 1.x =====
# FIX: guard torch._dynamo so code runs on torch==1.8.x
try:
    import torch._dynamo as dynamo  # type: ignore[attr-defined]
    try:
        dynamo.config.suppress_errors = True  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        dynamo.disable()
    except Exception:
        pass
except ModuleNotFoundError:
    pass

torch.manual_seed(0)

# Accept common image extensions (case-insensitive)
_IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')


def _is_image_file(filename: str) -> bool:
    return filename.lower().endswith(_IMG_EXTS)


def _verify_image(path: str) -> bool:
    """Return True if PIL can identify the image; otherwise False."""
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def augment_affine_jitter_blur(orig_img: Image.Image) -> Image.Image:
    """
    Augment with multiple transformations
    """
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), shear=5),
        transforms.RandomPerspective(distortion_scale=0.3, p=0.2),
        transforms.CenterCrop((180, 180)),
        transforms.ColorJitter(brightness=.7),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5)),
        transforms.RandomHorizontalFlip(),
    ])
    return train_transform(orig_img)


def augment_blur(orig_img: Image.Image) -> Image.Image:
    """
    Augment with center crop and blurring
    """
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((220, 220)),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5)),
    ])
    return train_transform(orig_img)


def catsdogs_get_datasets(data, load_train: bool = True, load_test: bool = True, aug: int = 2):
    """
    Load Cats & Dogs dataset.

    Expected structure (under <data_dir>/cats_vs_dogs):
        train/
          cats/*.jpg
          dogs/*.jpg
        test/
          cats/*.jpg
          dogs/*.jpg

    First run creates:
        augmented/
          train/<class>/*.jpg (+augmented variants)
          test/<class>/*.jpg (verified copies)
    """
    (data_dir, args) = data
    dataset_path = os.path.join(data_dir, "cats_vs_dogs")
    if not os.path.isdir(dataset_path):
        print("******************************************")
        print("Please follow the instructions below:")
        print("Download the dataset to the 'data' folder by visiting this link: "
              "'https://www.kaggle.com/datasets/salader/dogs-vs-cats'")
        print("If you do not have a Kaggle account, sign up first.")
        print("Unzip the downloaded file and find 'test' and 'train' folders "
              "and copy them into 'data/cats_vs_dogs'. ")
        print("Make sure that images are in the following directory structure:")
        print("  'data/cats_vs_dogs/train/cats'")
        print("  'data/cats_vs_dogs/train/dogs'")
        print("  'data/cats_vs_dogs/test/cats'")
        print("  'data/cats_vs_dogs/test/dogs'")
        print("Re-run the script. The script will create an 'augmented' folder")
        print("with all the original and augmented images. Remove this folder if you want")
        print("to change the augmentation and to recreate the dataset.")
        print("******************************************")
        sys.exit("Dataset not found!")

    processed_dataset_path = os.path.join(dataset_path, "augmented")
    train_path = os.path.join(dataset_path, "train")
    test_path = os.path.join(dataset_path, "test")
    processed_train_path = os.path.join(processed_dataset_path, "train")
    processed_test_path = os.path.join(processed_dataset_path, "test")

    # If augmented exists, we re-use it (user can delete it to regenerate)
    if os.path.isdir(processed_dataset_path):
        print("augmented folder exists. Remove if you want to regenerate")

    # Build augmented dataset if missing
    if not os.path.isdir(processed_dataset_path):
        os.makedirs(processed_dataset_path, exist_ok=True)
        os.makedirs(processed_test_path, exist_ok=True)
        os.makedirs(processed_train_path, exist_ok=True)

        # create label folders mirroring source structure
        for d in os.listdir(train_path):
            mk = os.path.join(processed_train_path, d)
            try:
                os.mkdir(mk)
            except OSError as e:
                if e.errno == errno.EEXIST:
                    print(f'{mk} already exists!')
                else:
                    raise

        for d in os.listdir(test_path):
            mk = os.path.join(processed_test_path, d)
            try:
                os.mkdir(mk)
            except OSError as e:
                if e.errno == errno.EEXIST:
                    print(f'{mk} already exists!')
                else:
                    raise

        # copy test folder files (verify; skip unreadable)
        test_cnt = 0
        for (dirpath, _, filenames) in os.walk(test_path):
            print(f'copying {dirpath} -> {processed_test_path}')
            for filename in filenames:
                if not _is_image_file(filename):
                    continue
                relsourcepath = os.path.relpath(dirpath, test_path)
                destpath = os.path.join(processed_test_path, relsourcepath)
                os.makedirs(destpath, exist_ok=True)

                src = os.path.join(dirpath, filename)
                destfile = os.path.join(destpath, filename)
                if _verify_image(src):
                    try:
                        shutil.copyfile(src, destfile)
                        test_cnt += 1
                    except Exception as e:
                        print(f"skipping (copy error): {src}  ({e})")
                else:
                    print(f"skipping bad test file: {src}")

        # copy and augment train folder files (convert to RGB to avoid mode errors)
        train_cnt = 0
        for (dirpath, _, filenames) in os.walk(train_path):
            print(f'copying and augmenting {dirpath} -> {processed_train_path}')
            for filename in filenames:
                if not _is_image_file(filename):
                    continue

                relsourcepath = os.path.relpath(dirpath, train_path)
                destpath = os.path.join(processed_train_path, relsourcepath)
                os.makedirs(destpath, exist_ok=True)

                srcfile = os.path.join(dirpath, filename)
                destfile = os.path.join(destpath, filename)

                # verify original before using it
                if not _verify_image(srcfile):
                    print(f"skipping bad train file: {srcfile}")
                    continue

                try:
                    # original file (as-is)
                    shutil.copyfile(srcfile, destfile)
                    train_cnt += 1

                    # open + ensure RGB for PIL transforms
                    orig_img = Image.open(srcfile).convert("RGB")

                    # crop center & blur only
                    aug_img = augment_blur(orig_img)
                    augfile = destfile[:-4] + '_ab0.jpg'
                    aug_img.save(augfile)
                    train_cnt += 1

                    # random jitter, affine, brightness & blur
                    for i in range(aug):
                        aug_img = augment_affine_jitter_blur(orig_img)
                        augfile = f"{destfile[:-4]}_aj{i}.jpg"
                        aug_img.save(augfile)
                        train_cnt += 1
                except UnidentifiedImageError:
                    print(f"skipping unreadable image during augment: {srcfile}")
                except Exception as e:
                    print(f"skipping (augment/save error): {srcfile}  ({e})")

        print(f'Augmented dataset: {test_cnt} test, {train_cnt} train samples')

    # ===== Build torchvision datasets from the processed paths =====
    # Loading and normalizing train dataset
    if load_train:
        train_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            ai8x.normalize(args=args),
        ])
        train_dataset = torchvision.datasets.ImageFolder(
            root=processed_train_path,
            transform=train_transform
        )
    else:
        train_dataset = None

    # Loading and normalizing test dataset
    if load_test:
        test_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            ai8x.normalize(args=args),
        ])
        test_dataset = torchvision.datasets.ImageFolder(
            root=processed_test_path,
            transform=test_transform
        )
        # NOTE: ImageFolder doesn't have .data, but keeping parity with original code path:
        if hasattr(test_dataset, "data") and getattr(args, "truncate_testset", False):
            test_dataset.data = test_dataset.data[:1]
    else:
        test_dataset = None

    return train_dataset, test_dataset


datasets = [
    {
        'name': 'cats_vs_dogs',
        'input': (3, 128, 128),
        'output': ('cat', 'dog'),
        'loader': catsdogs_get_datasets,
    },
]
