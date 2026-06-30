import os
import argparse
import logging
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
from torch.nn import L1Loss
import torchio as tio

from generative.losses import PatchAdversarialLoss, PerceptualLoss
from generative.networks.nets import PatchDiscriminator
from monai.networks.nets import AttentionUnet

from data.data_loader import (
    get_patient_ids,
    create_prediction_data_list,
    get_prediction_transforms,
)
from prediction.utilities import plot_test_patient


def parse_args():
    parser = argparse.ArgumentParser(description="GAN Training for 3D CT/TOM Reconstruction")

    parser.add_argument("--base_dir", type=str, help="data root directory")
    parser.add_argument("--output_dir", type=str, help="output save relative path")
    parser.add_argument("--train_data_path", type=str, help="train data relative path")
    parser.add_argument("--val_data_path", type=str, help="validation data relative path")

    parser.add_argument("--gpu", type=str, default="1", help="GPU id to use")
    parser.add_argument("--epochs", type=int, default=200, help="number of training epochs")
    parser.add_argument("--batch_size", type=int, default=3, help="Batch Size")
    parser.add_argument("--lr_g", type=float, default=1e-4, help="Generator learning rate")
    parser.add_argument("--lr_d", type=float, default=5e-4, help="Discriminator learning rate")
    parser.add_argument("--patch_size", type=int, default=80, help="Patch size")
    parser.add_argument("--samples_per_vol", type=int, default=10, help="Number of patches sampled per volume during training")

    parser.add_argument("--adv_weight", type=float, default=0.01, help="Adversarial loss weight")
    parser.add_argument("--perceptual_weight", type=float, default=0.0001, help="Perceptual loss weight")

    parser.add_argument("--test_id", type=str, help="Patient ID for visualization testing")
    parser.add_argument("--val_interval", type=int, default=1, help="Validation frequency (in epochs)")

    return parser.parse_args()


def main():
    args = parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    full_model_dir = os.path.join(args.base_dir, args.output_dir)
    model_subdir = os.path.join(full_model_dir, 'Model')
    plot_subdir = os.path.join(full_model_dir, 'Picture')
    os.makedirs(model_subdir, exist_ok=True)
    os.makedirs(plot_subdir, exist_ok=True)

    logging.basicConfig(level=logging.INFO,
                        filename=os.path.join(full_model_dir, 'logfile.log'),
                        filemode='a',
                        format='%(asctime)s - %(levelname)s - %(message)s')

    transforms_for_train, transforms_for_val = get_prediction_transforms()

    train_path = os.path.join(args.base_dir, args.train_data_path)
    val_path = os.path.join(args.base_dir, args.val_data_path)
    tom_types = ["CST"]

    train_ids = get_patient_ids(train_path)
    train_list = create_prediction_data_list(Path(train_path), train_ids, tom_types=tom_types)
    train_ds = tio.SubjectsDataset(train_list, transform=transforms_for_train)
    train_queue = tio.Queue(train_ds, max_length=50, samples_per_volume=args.samples_per_vol,
                            sampler=tio.UniformSampler(args.patch_size), shuffle_subjects=True)
    train_loader = tio.SubjectsLoader(train_queue, batch_size=args.batch_size, num_workers=0)

    val_ids = get_patient_ids(val_path)
    val_list = create_prediction_data_list(Path(val_path), val_ids, tom_types=tom_types)
    val_ds = tio.SubjectsDataset(val_list, transform=transforms_for_val)
    val_queue = tio.Queue(val_ds, max_length=50, samples_per_volume=args.samples_per_vol,
                          sampler=tio.UniformSampler(args.patch_size), shuffle_subjects=False)
    val_loader = tio.SubjectsLoader(val_queue, batch_size=args.batch_size, num_workers=0)

    model = AttentionUnet(spatial_dims=3, in_channels=2, out_channels=3,
                          channels=(128, 256, 512, 1024), strides=(2, 2, 2, 2)).to(device)
    discriminator = PatchDiscriminator(spatial_dims=3, in_channels=3, num_layers_d=3, num_channels=64).to(device)

    perceptual_loss_fn = PerceptualLoss(spatial_dims=3).to(device)
    l1_loss = L1Loss().to(device)
    adv_criterion = PatchAdversarialLoss(criterion="least_squares")

    optimizer_g = torch.optim.AdamW(model.parameters(), lr=args.lr_g)
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=args.lr_d)

    # Visualization setup
    test_ct = os.path.join(val_path, 'CT', f'{args.test_id}.nii.gz')
    test_tom = os.path.join(val_path, 'TOM', 'CST', f'{args.test_id}.nii.gz')
    test_mask = os.path.join(val_path, 'TOM_mask', 'CST', f'{args.test_id}.nii.gz')

    subj_test = tio.Subject(CT=tio.ScalarImage(test_ct), tom=tio.ScalarImage(test_tom), mask_tom=tio.LabelMap(test_mask))
    subj_test = transforms_for_val(subj_test)
    test_sampler = tio.GridSampler(subj_test, patch_size=args.patch_size, patch_overlap=20)
    test_aggregator = tio.GridAggregator(test_sampler)

    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        model.train()
        discriminator.train()

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), ncols=110, desc=f"Epoch {epoch}")
        for step, batch in pbar:
            CT, tom, tom_mask = batch["CT"][tio.DATA].to(device), batch["tom"][tio.DATA].to(device), batch["mask_tom"][tio.DATA].to(device)
            cond_input = torch.cat([CT, tom_mask], dim=1)

            # Generator step
            optimizer_g.zero_grad(set_to_none=True)
            reconstruction = model(cond_input)
            logits_fake = discriminator(reconstruction.contiguous().float())[-1]

            recon_loss_val = l1_loss(reconstruction, tom) + args.perceptual_weight * perceptual_loss_fn(reconstruction, tom)
            g_adv_loss = adv_criterion(logits_fake, target_is_real=True, for_discriminator=False)
            loss_g = recon_loss_val + args.adv_weight * g_adv_loss
            loss_g.backward()
            optimizer_g.step()

            # Discriminator step
            optimizer_d.zero_grad(set_to_none=True)
            logits_fake_d = discriminator(reconstruction.detach())[-1]
            loss_d_fake = adv_criterion(logits_fake_d, target_is_real=False, for_discriminator=True)
            logits_real_d = discriminator(tom.detach())[-1]
            loss_d_real = adv_criterion(logits_real_d, target_is_real=True, for_discriminator=True)
            loss_d = args.adv_weight * (loss_d_fake + loss_d_real) * 0.5
            loss_d.backward()
            optimizer_d.step()

            pbar.set_postfix({"L1": f"{recon_loss_val.item():.4f}", "G_adv": f"{g_adv_loss.item():.4f}", "D": f"{loss_d.item():.4f}"})

        # Validation
        if (epoch + 1) % args.val_interval == 0:
            model.eval()
            val_loss_accum = 0
            with torch.no_grad():
                for batch in val_loader:
                    v_ct, v_tom, v_mask = batch["CT"][tio.DATA].to(device), batch["tom"][tio.DATA].to(device), batch["mask_tom"][tio.DATA].to(device)
                    v_recon = model(torch.cat([v_ct, v_mask], dim=1))
                    val_loss_accum += l1_loss(v_recon, v_tom).item()

            avg_val_loss = val_loss_accum / len(val_loader)
            plot_test_patient(model, test_sampler, test_aggregator, subj_test, device, epoch, args.test_id, plot_subdir)

            log_msg = f"Epoch {epoch} | Val Loss: {avg_val_loss:.6f}"
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                log_msg += " [Best Model Saved]"
                torch.save(model.state_dict(), os.path.join(model_subdir, 'best_generator.pth'))
                torch.save(discriminator.state_dict(), os.path.join(model_subdir, 'best_discriminator.pth'))

            print(log_msg)
            logging.info(log_msg)


if __name__ == "__main__":
    main()
