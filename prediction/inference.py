import os
import argparse
import torch
import torchio as tio
import nibabel as nib
from monai.networks.nets import AttentionUnet

from data.data_loader import get_prediction_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Inference script for 3D CT to TOM reconstruction using GAN.")

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the trained model weight (.pth)")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory for validation data")
    parser.add_argument("--mask_root", type=str, required=True,
                        help="Directory where predicted masks are stored")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save the reconstructed NIfTI files")
    parser.add_argument("--test_ids", type=str, nargs='+', required=True,
                        help="List of patient IDs for inference")

    parser.add_argument("--gpu", type=str, default="3", help="GPU ID to use")
    parser.add_argument("--patch_size", type=int, default=80, help="Patch size for GridSampler")
    parser.add_argument("--overlap", type=int, default=20, help="Patch overlap for GridSampler")

    return parser.parse_args()


def run_inference():
    args = parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = AttentionUnet(
        spatial_dims=3,
        in_channels=2,
        out_channels=3,
        channels=(128, 256, 512, 1024),
        strides=(2, 2, 2, 2),
    ).to(device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at: {args.checkpoint}")

    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()
    print(f"Model loaded successfully from {args.checkpoint}")

    _, transforms_for_val = get_prediction_transforms()

    os.makedirs(args.output_dir, exist_ok=True)

    for test_id in args.test_ids:
        print(f"Processing Subject: {test_id}...")

        ct_path = os.path.join(args.data_root, 'CT', f'{test_id}.nii.gz')
        tom_path = os.path.join(args.data_root, 'TOM/CST', f'{test_id}.nii.gz')
        mask_ct_path = os.path.join(args.data_root, 'CT_mask', f'{test_id}.nii.gz')
        mask_tom_path = os.path.join(args.mask_root, f'{test_id}_pred_mask.nii.gz')

        subject = tio.Subject(
            CT=tio.ScalarImage(ct_path),
            tom=tio.ScalarImage(tom_path),
            mask_CT=tio.LabelMap(mask_ct_path),
            mask_tom=tio.LabelMap(mask_tom_path),
        )

        subject = transforms_for_val(subject)

        sampler = tio.GridSampler(subject, patch_size=args.patch_size, patch_overlap=args.overlap)
        aggregator = tio.GridAggregator(sampler)
        loader = torch.utils.data.DataLoader(sampler, batch_size=1)

        with torch.no_grad():
            for patch_batch in loader:
                ct_patch = patch_batch['CT'][tio.DATA].to(device)
                mask_patch = patch_batch['mask_tom'][tio.DATA].to(device)
                locations = patch_batch[tio.LOCATION]

                conditional_input = torch.cat([ct_patch, mask_patch], dim=1)
                output_patch = model(conditional_input)
                aggregator.add_batch(output_patch.cpu(), locations)

        reconstructed_volume = aggregator.get_output_tensor()
        reconstructed_volume_np = reconstructed_volume.permute(1, 2, 3, 0).numpy()

        affine = subject['CT'].affine
        output_filename = os.path.join(args.output_dir, f"{test_id}_pred_CST.nii.gz")
        nib.save(nib.Nifti1Image(reconstructed_volume_np, affine), output_filename)

        print(f"Result saved to: {output_filename}")


if __name__ == "__main__":
    run_inference()
