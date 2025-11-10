###################################################################################################
#
# Emotion Dataset (angry, fear, happy, sad, surprise)
#
###################################################################################################
import os
import errno
import shutil
import sys

import torch
import torchvision
from torchvision import transforms

import ai8x
import numpy  # kept for parity with original file

from PIL import Image, ImageFile, UnidentifiedImageError
ImageFile.LOAD_TRUNCATED_IMAGES = True

# torch._dynamo guard (for torch 1.x)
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

_IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')


def _is_image_file(filename: str) -> bool:
    return filename.lower().endswith(_IMG_EXTS)


def _verify_image(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def augment_affine_jitter_blur(orig_img: Image.Image) -> Image.Image:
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
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop((220, 220)),
        transforms.GaussianBlur(kernel_size=(5, 5), sigma=(0.1, 5)),
    ])
    return train_transform(orig_img)


def emotion_get_datasets(data, load_train: bool = True, load_test: bool = True, aug: int = 0):
    """
    Load Emotion dataset.

    Expected structure (under <data_dir>/emotion):
        train/
          angry/*.jpg
          fear/*.jpg
          happy/*.jpg
          sad/*.jpg
          surprise/*.jpg
        test/
          angry/*.jpg
          fear/*.jpg
          happy/*.jpg
          sad/*.jpg
          surprise/*.jpg

    First run creates:
        emotion/augmented/train/...
        emotion/augmented/test/...
    """
    (data_dir, args) = data
    dataset_path = os.path.join(data_dir, "emotion")
    if not os.path.isdir(dataset_path):
        print("******************************************")
        print("Emotion dataset not found at:", dataset_path)
        print("Create this structure:")
        print("  data/emotion/train/angry")
        print("  data/emotion/train/fear")
        print("  data/emotion/train/happy")
        print("  data/emotion/train/sad")
        print("  data/emotion/train/surprise")
        print("  data/emotion/test/angry  ... (same 5 labels)")
        print("Put images there and re-run.")
        print("******************************************")
        sys.exit("Dataset not found!")

    processed_dataset_path = os.path.join(dataset_path, "augmented")
    train_path = os.path.join(dataset_path, "train")
    test_path = os.path.join(dataset_path, "test")
    processed_train_path = os.path.join(processed_dataset_path, "train")
    processed_test_path = os.path.join(processed_dataset_path, "test")

    if os.path.isdir(processed_dataset_path):
        print("augmented folder exists. Remove if you want to regenerate")

    if not os.path.isdir(processed_dataset_path):
        os.makedirs(processed_dataset_path, exist_ok=True)
        os.makedirs(processed_test_path, exist_ok=True)
        os.makedirs(processed_train_path, exist_ok=True)

        # mirror train labels
        for d in os.listdir(train_path):
            mk = os.path.join(processed_train_path, d)
            try:
                os.mkdir(mk)
            except OSError as e:
                if e.errno == errno.EEXIST:
                    print(f'{mk} already exists!')
                else:
                    raise

        # mirror test labels
        for d in os.listdir(test_path):
            mk = os.path.join(processed_test_path, d)
            try:
                os.mkdir(mk)
            except OSError as e:
                if e.errno == errno.EEXIST:
                    print(f'{mk} already exists!')
                else:
                    raise

        # copy test (just verify)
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

        # copy + (optionally) augment train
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

                if not _verify_image(srcfile):
                    print(f"skipping bad train file: {srcfile}")
                    continue

                try:
                    # original
                    shutil.copyfile(srcfile, destfile)
                    train_cnt += 1

                    # if aug > 0, make extra versions
                    if aug > 0:
                        orig_img = Image.open(srcfile).convert("RGB")

                        # simple blur/crop version
                        aug_img = augment_blur(orig_img)
                        augfile = destfile[:-4] + '_ab0.jpg'
                        aug_img.save(augfile)
                        train_cnt += 1

                        # heavier aug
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

    # build TorchVision datasets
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
        if hasattr(test_dataset, "data") and getattr(args, "truncate_testset", False):
            test_dataset.data = test_dataset.data[:1]
    else:
        test_dataset = None

    return train_dataset, test_dataset


datasets = [
    {
        'name': 'emotion',
        'input': (3, 128, 128),
        'output': ('angry', 'fear', 'happy', 'sad', 'surprise'),
        'loader': emotion_get_datasets,
    },
]
