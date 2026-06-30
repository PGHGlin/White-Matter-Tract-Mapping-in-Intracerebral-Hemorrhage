import os
import torchio as tio
from pathlib import Path


def get_patient_ids(directory):
    if not os.path.exists(directory):
        print("Directory does not exist:", directory)
        return []
    ct_dir = os.path.join(directory, "CT")
    if not os.path.exists(ct_dir):
        print("CT directory does not exist:", ct_dir)
        return []
    patient_ids = []
    for item in os.listdir(ct_dir):
        patient_ids.append(item.split('/')[-1].split('.')[0])
    return patient_ids


def process_CT(tensor):
    return tensor.unsqueeze(0)


def process_tom(tensor):
    return tensor.permute(3, 0, 1, 2).contiguous()


# ── Segmentation data list ────────────────────────────────────────────

def create_segmentation_data_list(base_dir, patient_ids, tom_types=None):
    if tom_types is None:
        tom_types = ['CC']
    base_dir = Path(base_dir)
    data_list = []
    for pid in patient_ids:
        CT_path = base_dir / 'CT' / (pid + '.nii.gz')
        CT_mask_path = base_dir / 'CT_mask' / (pid + '.nii.gz')

        if not CT_path.exists() or not CT_mask_path.exists():
            print(f"Missing CT or brain mask for patient {pid}")
            continue

        tom_masks = {}
        for tom_type in tom_types:
            tom_mask_path = base_dir / 'TOM_mask' / tom_type / (pid + '.nii.gz')
            if not tom_mask_path.exists():
                print(f"Missing tom mask file for patient {pid} with type {tom_type}")
                break
            tom_masks[tom_type] = tio.LabelMap(str(tom_mask_path))

        if len(tom_masks) == len(tom_types):
            subject = tio.Subject(
                CT=tio.ScalarImage(str(CT_path)),
                mask_CT=tio.LabelMap(str(CT_mask_path)),
                **{f'mask_{i}': tom_masks[tom_type] for i, tom_type in enumerate(tom_types)},
                patient_id=pid
            )
            data_list.append(subject)

    return data_list


def get_segmentation_transforms():
    transforms_for_train = tio.Compose([
        tio.Mask(masking_method='mask_CT', include=['CT']),
        tio.ZNormalization(masking_method='mask_CT', include=['CT']),
        tio.Lambda(process_CT, types_to_apply=['CT']),
        tio.RandomNoise(mean=0, std=(0, 0.05), include=['CT']),
        tio.RandomGamma(log_gamma=(0.8, 1.2), include=['CT']),
    ])

    transforms_for_val = tio.Compose([
        tio.Mask(masking_method='mask_CT', include=['CT']),
        tio.ZNormalization(masking_method='mask_CT', include=['CT']),
        tio.Lambda(process_CT, types_to_apply=['CT']),
    ])

    return transforms_for_train, transforms_for_val


# ── Prediction (TOM) data list ────────────────────────────────────────

def create_prediction_data_list(base_dir, patient_ids, tom_types=None):
    if tom_types is None:
        tom_types = ["CST"]
    base_dir = Path(base_dir)
    data_list = []
    for pid in patient_ids:
        CT_path = base_dir / 'CT' / (pid + '.nii.gz')
        CT_mask_path = base_dir / 'CT_mask' / (pid + '.nii.gz')

        for tom_type in tom_types:
            tom_path = base_dir / 'TOM' / tom_type / (pid + '.nii.gz')
            tom_mask_path = base_dir / 'TOM_mask' / tom_type / (pid + '.nii.gz')

            if not tom_path.exists():
                print(f"Missing TOM file for patient {pid} with TOM type {tom_type}")
                continue

            data_list.append(tio.Subject(
                CT=tio.ScalarImage(str(CT_path)),
                tom=tio.ScalarImage(str(tom_path)),
                mask_CT=tio.LabelMap(str(CT_mask_path)),
                mask_tom=tio.LabelMap(str(tom_mask_path)),
                tom_type=tom_type,
                patient_id=pid,
                path_CT=str(CT_path)
            ))

    return data_list


def get_prediction_transforms():
    transforms_for_train = tio.Compose([
        tio.Mask(masking_method='mask_CT', include=['CT']),
        tio.ZNormalization(masking_method='mask_CT', include=['CT']),
        tio.Lambda(process_CT, types_to_apply=['CT']),
        tio.Lambda(process_tom, types_to_apply=['tom']),
        tio.RandomNoise(mean=0, std=(0, 0.05), include=['CT']),
        tio.RandomGamma(log_gamma=(0.8, 1.2), include=['CT']),
    ])

    transforms_for_val = tio.Compose([
        tio.Mask(masking_method='mask_CT', include=['CT']),
        tio.ZNormalization(masking_method='mask_CT', include=['CT']),
        tio.Lambda(process_CT, types_to_apply=['CT']),
        tio.Lambda(process_tom, types_to_apply=['tom']),
    ])

    return transforms_for_train, transforms_for_val
