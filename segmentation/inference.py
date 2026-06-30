import os
import argparse
import torch
import torchio as tio
import nibabel as nib
import numpy as np
from tqdm import tqdm

from monai.transforms import Activations, AsDiscrete
from monai.networks.nets import SwinUNETR

from data.data_loader import get_segmentation_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="SwinUNETR Inference Script for 3D Mask Generation")

    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the trained SwinUNETR checkpoint")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory for CT images")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save predicted masks")
    parser.add_argument("--test_ids", type=str, nargs='+', required=True,
                        help="List of patient IDs for inference")

    parser.add_argument("--gpu", type=str, default="3", help="GPU device ID")
    parser.add_argument("--patch_size", type=int, default=128, help="Patch size for GridSampler")
    parser.add_argument("--overlap", type=int, default=64, help="Overlap between patches")

    return parser.parse_args()


def main():
    args = parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    model = SwinUNETR(
        img_size=(128, 128, 128),
        in_channels=1,
        out_channels=1,
        feature_size=48,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        dropout_path_rate=0.1,
        use_checkpoint=True,
    ).to(device)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    print(f"Model loaded successfully from {args.checkpoint}")

    post_sigmoid = Activations(sigmoid=True)
    post_pred = AsDiscrete(threshold=0.5)

    _, transforms_for_val = get_segmentation_transforms()

    for test_id in tqdm(args.test_ids, desc="Running Inference"):
        ct_path = os.path.join(args.data_root, 'CT', f'{test_id}.nii.gz')
        mask_path = os.path.join(args.data_root, 'CT_mask', f'{test_id}.nii.gz')

        subject = tio.Subject(
            CT=tio.ScalarImage(ct_path),
            mask_CT=tio.LabelMap(mask_path)
        )
        subject = transforms_for_val(subject)

        sampler = tio.GridSampler(subject, patch_size=args.patch_size, patch_overlap=args.overlap)
        aggregator = tio.GridAggregator(sampler)

        with torch.no_grad():
            for patch in sampler:
                ct_patch = patch['CT'][tio.DATA].to(device).float().unsqueeze(0)
                logits = model(ct_patch)
                binary_output = post_pred(post_sigmoid(logits))
                aggregator.add_batch(binary_output.cpu(), patch[tio.LOCATION].unsqueeze(0))

        output_mask = aggregator.get_output_tensor()
        output_mask_np = output_mask.squeeze(0).numpy().astype(np.uint8)

        affine = subject['CT'].affine
        save_filename = os.path.join(args.output_dir, f"{test_id}_pred_mask.nii.gz")
        nib.save(nib.Nifti1Image(output_mask_np, affine), save_filename)

    print(f"Inference complete. Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
