import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torchio as tio


def plot_test_patient(model_generator, sampler, aggregator, subj_for_test, device, epoch, test_id, fig_save_dir):
    model_generator.eval()
    with torch.no_grad():
        for patch in sampler:
            ct_patch = patch['CT'][tio.DATA].to(device).unsqueeze(0)
            mask_patch = patch['mask_tom'][tio.DATA].to(device).unsqueeze(0)

            conditional_input = torch.cat([ct_patch, mask_patch], dim=1)
            tom_output_patch = model_generator(conditional_input)
            aggregator.add_batch(tom_output_patch.cpu(), patch[tio.LOCATION].unsqueeze(0))

    reconstructed_volume = aggregator.get_output_tensor()
    original_tom = subj_for_test['tom'].data
    mse_metric = torch.mean((reconstructed_volume - original_tom) ** 2)

    _, d, h, w = reconstructed_volume.shape
    slices = [d // 2, h // 2, w // 2 - 10]

    original_CT = subj_for_test['CT'].data.numpy()[0]

    fig, axs = plt.subplots(3, 3, figsize=(20, 15))
    titles = ['dim2', 'dim1', 'dim0']

    for i in range(3):
        # CT
        slice_ct = original_CT[:, :, slices[0]] if i == 0 else (
            original_CT[:, slices[1], :] if i == 1 else original_CT[slices[2], :, :])
        axs[i, 0].imshow(slice_ct, cmap='gray', vmax=2.5)
        axs[i, 0].set_title(f'CT ({titles[i]})\n{test_id}')

        # Generated
        slice_gen = reconstructed_volume[0, :, :, slices[0]] if i == 0 else (
            reconstructed_volume[0, :, slices[1], :] if i == 1 else reconstructed_volume[0, slices[2], :, :])
        axs[i, 1].imshow(slice_gen, cmap='gray')
        axs[i, 1].set_title(f'Generated\nMSE: {mse_metric:.4f}')

        # GT
        slice_gt = original_tom[0, :, :, slices[0]] if i == 0 else (
            original_tom[0, :, slices[1], :] if i == 1 else original_tom[0, slices[2], :, :])
        axs[i, 2].imshow(slice_gt, cmap='gray')
        axs[i, 2].set_title(f'Ground Truth')

        for j in range(3):
            axs[i, j].axis('off')

    plt.tight_layout()
    save_path = os.path.join(fig_save_dir, f"epoch_{epoch}_patient_{test_id}.png")
    plt.savefig(save_path)
    plt.close()
    return mse_metric
