# experiments/dem_yolo/test_dataset_exdark.py

from torch.utils.data import DataLoader

from dataset_exdark import ExDarkYOLODataset, yolo_collate_fn


def main():
    images_dir = "data/ExDark_yolo/images/train"
    labels_dir = "data/ExDark_yolo/labels/train"

    ds = ExDarkYOLODataset(images_dir=images_dir,
                           labels_dir=labels_dir,
                           img_size=640)

    print("Dataset size:", len(ds))

    loader = DataLoader(
        ds,
        batch_size=4,
        shuffle=True,
        num_workers=0,  # set >0 later if you want
        collate_fn=yolo_collate_fn,
    )

    for i, (imgs, targets) in enumerate(loader):
        print(f"Batch {i}:")
        print("  imgs.shape   :", imgs.shape)      # [B, 3, 640, 640]
        print("  targets.shape:", targets.shape)   # [M, 6]
        if targets.numel() > 0:
            print("  first target:", targets[0])   # [b_idx, cls, x, y, w, h]
        if i == 2:
            break


if __name__ == "__main__":
    main()
