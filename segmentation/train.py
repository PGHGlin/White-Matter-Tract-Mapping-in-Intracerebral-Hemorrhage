import os
import argparse
import logging
import torch
import torchio as tio
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from monai.losses import DiceLoss, TverskyLoss
from monai.metrics import DiceMetric
from monai.utils.enums import MetricReduction
from monai.transforms import AsDiscrete, Activations
from monai.networks.nets import SwinUNETR
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler

from data.data_loader import (
    get_patient_ids,
    create_segmentation_data_list,
    get_segmentation_transforms,
)
from segmentation.utilities import AverageMeter


def parse_args():
    parser = argparse.ArgumentParser(description="SwinUNETR Training for 3D Segmentation")

    parser.add_argument("--save_path", type=str, help="Path to save logs and models")
    parser.add_argument("--train_dir", type=str, help="Directory for training data")
    parser.add_argument("--val_dir", type=str, help="Directory for validation data")

    parser.add_argument("--gpu", type=str, default="3", help="GPU ID to use")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patch_size", type=int, default=128)

    parser.add_argument("--test_id", type=str, help="Patient ID for slice visualization")
    parser.add_argument("--val_interval", type=int, default=1)

    return parser.parse_args()


def plot_test_patient(args, model, device, sampler, aggregator, subject, epoch, avg_dice, post_sigmoid, post_pred):
    model.eval()
    fig_save_dir = os.path.join(args.save_path, "Picture")
    os.makedirs(fig_save_dir, exist_ok=True)

    with torch.no_grad():
        for patch in sampler:
            ct_patch = patch['CT'][tio.DATA].to(device).unsqueeze(0)
            logits = model(ct_patch)
            binary_mask = post_pred(post_sigmoid(logits))
            aggregator.add_batch(binary_mask.cpu(), patch[tio.LOCATION].unsqueeze(0))

    reconstructed_mask = aggregator.get_output_tensor()

    _, d, h, w = reconstructed_mask.shape
    indices = [d // 2, h // 2, w // 2 - 10]

    original_ct = subject['CT'].data.numpy()[0]
    original_gt = subject['mask_0'].data.numpy()[0]

    fig, axs = plt.subplots(3, 3, figsize=(20, 15))
    titles = ['Depth', 'Height', 'Width']

    for i in range(3):
        ct_slice = original_ct[:, :, indices[0]] if i == 0 else (
            original_ct[:, indices[1], :] if i == 1 else original_ct[indices[2], :, :])
        axs[i, 0].imshow(ct_slice, cmap='gray')
        axs[i, 0].set_title(f"CT {titles[i]} ({args.test_id})")

        pred_slice = reconstructed_mask[0, :, :, indices[0]] if i == 0 else (
            reconstructed_mask[0, :, indices[1], :] if i == 1 else reconstructed_mask[0, indices[2], :, :])
        axs[i, 1].imshow(pred_slice, cmap='gray')
        axs[i, 1].set_title(f"Predicted Mask\nDice: {avg_dice:.4f}")

        gt_slice = original_gt[:, :, indices[0]] if i == 0 else (
            original_gt[:, indices[1], :] if i == 1 else original_gt[indices[2], :, :])
        axs[i, 2].imshow(gt_slice, cmap='gray')
        axs[i, 2].set_title("Ground Truth")

        for j in range(3):
            axs[i, j].axis('off')

    plt.tight_layout()
    save_name = os.path.join(fig_save_dir, f"epoch_{epoch}_patient_{args.test_id}.png")
    plt.savefig(save_name)
    plt.close()
    print(f"Visualization saved to {save_name}")


def main():
    args = parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    log_dir = os.path.join(args.save_path, "Logs")
    model_dir = os.path.join(args.save_path, "Model")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    logging.basicConfig(level=logging.INFO,
                        filename=os.path.join(log_dir, 'training.log'),
                        filemode='a',
                        format='%(asctime)s - %(levelname)s - %(message)s')

    transforms_for_train, transforms_for_val = get_segmentation_transforms()

    tom_types = ['CST']
    train_ids = get_patient_ids(args.train_dir)
    train_list = create_segmentation_data_list(Path(args.train_dir), train_ids, tom_types=tom_types)
    train_ds = tio.SubjectsDataset(train_list, transform=transforms_for_train)

    train_queue = tio.Queue(train_ds, max_length=50, samples_per_volume=5,
                            sampler=tio.UniformSampler(args.patch_size), shuffle_subjects=True)
    train_loader = tio.SubjectsLoader(train_queue, batch_size=args.batch_size, num_workers=0, shuffle=True)

    val_ids = get_patient_ids(args.val_dir)
    val_list = create_segmentation_data_list(Path(args.val_dir), val_ids, tom_types=tom_types)
    val_ds = tio.SubjectsDataset(val_list, transform=transforms_for_val)
    val_loader = tio.SubjectsLoader(val_ds, batch_size=1, num_workers=0)

    model = SwinUNETR(
        img_size=(args.patch_size, args.patch_size, args.patch_size),
        in_channels=1,
        out_channels=1,
        feature_size=48,
        use_checkpoint=True,
    ).to(device)

    dice_loss_fn = DiceLoss(sigmoid=True, to_onehot_y=False).to(device)
    tversky_loss_fn = TverskyLoss(alpha=0.5, beta=0.7, sigmoid=True).to(device)

    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(threshold=0.5)
    dice_metric = DiceMetric(include_background=True, reduction=MetricReduction.MEAN_BATCH)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()

    # Visualization subject
    ct_test_path = os.path.join(args.val_dir, 'CT', f'{args.test_id}.nii.gz')
    gt_test_path = os.path.join(args.val_dir, 'TOM_mask/CST', f'{args.test_id}.nii.gz')
    subj_test = tio.Subject(CT=tio.ScalarImage(ct_test_path), mask=tio.LabelMap(gt_test_path))
    subj_test = transforms_for_val(subj_test)
    test_sampler = tio.GridSampler(subj_test, patch_size=args.patch_size, patch_overlap=64)
    test_aggregator = tio.GridAggregator(test_sampler)

    best_dice = 0.0

    for epoch in range(args.epochs):
        model.train()
        step_loss = AverageMeter()
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}", ncols=110)

        for step, batch in pbar:
            inputs = batch['CT'][tio.DATA].to(device)
            targets = batch['mask'][tio.DATA].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast():
                outputs = model(inputs)
                loss = 0.7 * dice_loss_fn(outputs, targets) + 0.3 * tversky_loss_fn(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            step_loss.update(loss.item(), n=args.batch_size)
            pbar.set_postfix({"loss": f"{step_loss.avg:.4f}"})

        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            dice_metric.reset()
            with torch.no_grad():
                for val_batch in val_loader:
                    v_inputs = val_batch['CT'][tio.DATA].to(device)
                    v_targets = val_batch['mask'][tio.DATA].to(device)
                    v_outputs = post_pred(post_sigmoid(model(v_inputs)))
                    dice_metric(y_pred=v_outputs, y=v_targets)

                avg_dice = dice_metric.aggregate().item()

                if avg_dice > best_dice:
                    best_dice = avg_dice
                    ckpt_path = os.path.join(model_dir, "best_model.pth")
                    torch.save(model.state_dict(), ckpt_path)
                    print(f"New Best Dice: {best_dice:.4f} - Saved to {ckpt_path}")

                logging.info(f"Epoch {epoch} - Val Dice: {avg_dice:.4f}")
                plot_test_patient(args, model, device, test_sampler, test_aggregator,
                                  subj_test, epoch, avg_dice, post_sigmoid, post_pred)

        scheduler.step()


if __name__ == "__main__":
    main()
