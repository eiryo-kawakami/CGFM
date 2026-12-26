import os
import h5py
import argparse

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold

from model import Downstream_Model
from data_loader import Dataset_Downstream
from utils import find_all_suffix, del_hidden, seed_everything, evaluation_2_class



def get_label(file_path, task):
    file_name = os.path.basename(file_path)
    stem = os.path.splitext(file_name)[0]
    parts = stem.split('_')

    if task == '1vs2':
        value = parts[-4]
        mapping = {'0': 0, '1': 1}
    elif task == 'com':
        value = parts[-3]
        mapping = {'0': 0, '1': 1}
    elif task == 'mac':
        value = parts[-2]
        mapping = {'0': 0, '1': 1}
    elif task == 'mic':
        value = parts[-1]
        mapping = {'0': 0, '1': 1}
    elif task == 't2d':
        value = parts[-2]
        mapping = {'FALSE': 0, 'TRUE': 1}
    else:
        raise ValueError('Task Error.')

    if value not in mapping:
        raise ValueError(
            'Cannot parse label from {} for task {}'.format(file_name, task)
        )

    return mapping[value]


def get_patient_id(file_path, dataset):
    """
    Parse patient ID from feature H5 filename.

    Shanghai example:
        1001_0_20210730_(4)_0_0_1_1.h5
        -> patient_id = 1001

    Colas example:
        105_1_59_27.1_105_6.3_1168_FALSE_0.h5
        -> patient_id = 105

    For both datasets, the first underscore-separated field is the
    patient identifier used for patient-level cross-validation.
    """
    file_name = os.path.basename(file_path)
    stem = os.path.splitext(file_name)[0]
    parts = stem.split('_')

    if len(parts) == 0 or parts[0] == '':
        raise ValueError(
            'Cannot parse patient ID from {}'.format(file_name)
        )

    if dataset not in ['shanghai', 'colas']:
        raise ValueError('Unknown dataset: {}'.format(dataset))

    return parts[0]



def check_n_splits_possible(labels, n_splits, split_name):
    labels = np.asarray(labels)
    unique, counts = np.unique(labels, return_counts=True)
    count_dict = dict(zip(unique.tolist(), counts.tolist()))

    for cls in [0, 1]:
        count = count_dict.get(cls, 0)
        if count < n_splits:
            raise ValueError(
                '{} cannot use {} stratified folds because class {} contains only {} samples.'.format(
                    split_name, n_splits, cls, count
                )
            )



def run_epoch(loader, model, criterion, device, optimizer=None, scheduler=None, desc=''):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_num = 0
    targets_all = []
    outputs_all = []

    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        bar = tqdm(loader, desc=desc)

        for data, target in bar:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True).long()

            if is_train:
                optimizer.zero_grad()

            out = model(data)
            loss = criterion(out, target)

            if is_train:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_num += data.size(0)
            total_loss += loss.item() * data.size(0)

            targets_all.append(target.detach())
            outputs_all.append(out.detach())

            bar.set_postfix(loss='{:.4f}'.format(total_loss / max(total_num, 1)))

    targets = torch.cat(targets_all, dim=0)
    outputs = torch.cat(outputs_all, dim=0)
    predicted = outputs.argmax(dim=1)

    result = evaluation_2_class(targets, predicted, outputs)
    mean_loss = total_loss / max(total_num, 1)

    return mean_loss, result, targets.cpu().numpy(), outputs.cpu().numpy()



def print_metrics(name, loss, result):
    tn, fp, fn, tp, acc, pre, rec, spe, f1, auc = result
    print(
        '{} | Loss {:.4f} | Acc {:.2f} | Pre {:.2f} | Rec {:.2f} | '
        'Spe {:.2f} | F1 {:.2f} | AUC {:.2f}'.format(
            name, loss, acc, pre, rec, spe, f1, auc
        )
    )



def run_fold(args, fold):
    args.k_folder = fold

    seed_everything(args.seed)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('\n==> Device:', device)

    result_dir = os.path.join(args.save_dir, 'result')
    model_dir = os.path.join(args.save_dir, 'model_save')
    split_dir = os.path.join(args.save_dir, 'split')
    for directory in (result_dir, model_dir, split_dir):
        os.makedirs(directory, exist_ok=True)

    all_list = find_all_suffix(args.feature_path, '.h5')
    all_list = del_hidden(all_list)
    all_list.sort()

    if len(all_list) == 0:
        raise ValueError('No feature H5 files found: {}'.format(args.feature_path))

    all_label = np.asarray(
        [get_label(x, args.task) for x in all_list],
        dtype=np.int64
    )

    with h5py.File(all_list[0], 'r') as f:
        first_feature = np.asarray(f['feature'][()]).reshape(-1)

    input_dim = int(first_feature.shape[0])

    print('==> Feature Path:', args.feature_path)
    print('==> Samples:', len(all_list))
    print('==> Feature Dim:', input_dim)
    print('==> Total Class Distribution: 0 = {}, 1 = {}'.format(
        int(np.sum(all_label == 0)),
        int(np.sum(all_label == 1))
    ))

    # ------------------------------------------------------------
    # Patient-level representation following the CGMFormer paper:
    # average all daily/sample features belonging to the same patient.
    # After aggregation, one patient = one feature vector = one label.
    # ------------------------------------------------------------

    n_splits = 5

    all_patient_id = np.asarray(
        [get_patient_id(x, args.dataset) for x in all_list],
        dtype=object
    )

    unique_patients = np.unique(all_patient_id)

    patient_features = []
    patient_labels = []
    patient_sample_counts = []
    patient_source_files = []

    for patient_id in unique_patients:
        idx = np.where(all_patient_id == patient_id)[0]
        labels_this_patient = np.unique(all_label[idx])

        if len(labels_this_patient) != 1:
            raise ValueError(
                'Patient {} has inconsistent labels for task {}: {}'.format(
                    patient_id,
                    args.task,
                    labels_this_patient.tolist()
                )
            )

        features_this_patient = []

        for sample_idx in idx:
            feature_path = all_list[sample_idx]

            with h5py.File(feature_path, 'r') as f:
                if 'feature' not in f:
                    raise KeyError(
                        "Missing key 'feature' in {}".format(feature_path)
                    )

                feature = np.asarray(
                    f['feature'][()],
                    dtype=np.float32
                ).reshape(-1)

            if feature.shape[0] != input_dim:
                raise ValueError(
                    'Feature dimension mismatch for {}: expected {}, got {}'.format(
                        feature_path,
                        input_dim,
                        feature.shape[0]
                    )
                )

            if not np.all(np.isfinite(feature)):
                raise ValueError(
                    'NaN/Inf found in feature: {}'.format(feature_path)
                )

            features_this_patient.append(feature)

        features_this_patient = np.stack(
            features_this_patient,
            axis=0
        )

        patient_feature = np.mean(
            features_this_patient,
            axis=0
        ).astype(np.float32)

        patient_features.append(patient_feature)
        patient_labels.append(int(labels_this_patient[0]))
        patient_sample_counts.append(int(len(idx)))
        patient_source_files.append(
            [os.path.basename(all_list[i]) for i in idx]
        )

    patient_features = np.stack(
        patient_features,
        axis=0
    ).astype(np.float32)

    patient_labels = np.asarray(
        patient_labels,
        dtype=np.int64
    )

    patient_sample_counts = np.asarray(
        patient_sample_counts,
        dtype=np.int64
    )

    print()
    print('==> Patient-level Mean Aggregation')
    print('==> Unique Patients:', len(unique_patients))
    print('==> Patient Feature Shape:', patient_features.shape)
    print('==> Patient Class Distribution: 0 = {}, 1 = {}'.format(
        int(np.sum(patient_labels == 0)),
        int(np.sum(patient_labels == 1))
    ))
    print(
        '==> Original Samples per Patient: min = {}, median = {:.1f}, max = {}'.format(
            int(np.min(patient_sample_counts)),
            float(np.median(patient_sample_counts)),
            int(np.max(patient_sample_counts))
        )
    )

    check_n_splits_possible(
        patient_labels,
        n_splits,
        'patient-level 5-fold split'
    )

    patient_cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=args.seed
    )

    patient_dummy = np.zeros(
        (len(unique_patients), 1),
        dtype=np.float32
    )

    patient_splits = list(
        patient_cv.split(patient_dummy, patient_labels)
    )

    train_patient_idx, test_patient_idx = patient_splits[args.k_folder]

    train_patient_idx = np.asarray(train_patient_idx, dtype=np.int64)
    test_patient_idx = np.asarray(test_patient_idx, dtype=np.int64)

    train_patients = unique_patients[train_patient_idx]
    test_patients = unique_patients[test_patient_idx]

    train_patient_set = set(train_patients.tolist())
    test_patient_set = set(test_patients.tolist())

    assert train_patient_set.isdisjoint(test_patient_set)

    x_train = patient_features[train_patient_idx]
    y_train = patient_labels[train_patient_idx]
    x_test = patient_features[test_patient_idx]
    y_test = patient_labels[test_patient_idx]

    print()
    print(
        '==> Train Patients: {} | Class 0: {} | Class 1: {}'.format(
            len(train_patient_idx),
            int(np.sum(y_train == 0)),
            int(np.sum(y_train == 1))
        )
    )
    print(
        '==> Test Patients:  {} | Class 0: {} | Class 1: {}'.format(
            len(test_patient_idx),
            int(np.sum(y_test == 0)),
            int(np.sum(y_test == 1))
        )
    )
    print(
        '==> Train-Test Patient Overlap:',
        len(train_patient_set & test_patient_set)
    )

    if len(np.unique(y_train)) < 2:
        raise ValueError('Training set contains only one class.')
    if len(np.unique(y_test)) < 2:
        raise ValueError(
            'Test set contains only one class after patient-level stratification.'
        )

    split_rows = []

    for patient_array_idx in train_patient_idx:
        split_rows.append({
            'patient_id': str(unique_patients[patient_array_idx]),
            'label': int(patient_labels[patient_array_idx]),
            'num_original_samples': int(patient_sample_counts[patient_array_idx]),
            'source_samples': '|'.join(patient_source_files[patient_array_idx]),
            'split': 'train'
        })

    for patient_array_idx in test_patient_idx:
        split_rows.append({
            'patient_id': str(unique_patients[patient_array_idx]),
            'label': int(patient_labels[patient_array_idx]),
            'num_original_samples': int(patient_sample_counts[patient_array_idx]),
            'source_samples': '|'.join(patient_source_files[patient_array_idx]),
            'split': 'test'
        })

    split_name = '{}_{}_fold{}_patient_mean_split.csv'.format(
        args.dataset,
        args.task,
        args.k_folder
    )
    split_path = os.path.join(split_dir, split_name)

    pd.DataFrame(split_rows).to_csv(split_path, index=False)
    print('==> Split saved:', split_path)

    train_dataset = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train)
    )
    test_dataset = TensorDataset(
        torch.from_numpy(x_test),
        torch.from_numpy(y_test)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    net = Downstream_Model(
        input_dim=input_dim,
        num_class=2
    ).to(device)

    optimizer = optim.AdamW(
        net.parameters(),
        lr=args.learn_rate,
        weight_decay=args.weight_decay
    )

    # Standard cross-entropy on patient-level labels.
    # Class weights calculated from TRAINING PATIENTS only.
    class_counts = np.bincount(
        y_train.astype(np.int64),
        minlength=2
    )

    if np.any(class_counts == 0):
        raise ValueError(
            'Cannot calculate class weights because one training class is empty: {}'.format(
                class_counts.tolist()
            )
        )

    class_weights = len(y_train) / (
        class_counts.astype(np.float64)
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print(
        '==> Patient-level Class Weights: class 0 = {:.6f}, class 1 = {:.6f}'.format(
            class_weights[0].item(),
            class_weights[1].item()
        )
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    steps_per_epoch = len(train_loader)
    total_steps = max(1, steps_per_epoch * args.epoch)
    warmup_steps = min(args.warmup_steps, max(0, total_steps - 1))

    def lr_lambda(current_step):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)

        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)

        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lr_lambda
    )

    save_name = 'FeaturePatientMean_{}_{}_fold{}'.format(
        args.dataset, args.task, args.k_folder
    )

    model_path = os.path.join(
        model_dir,
        save_name + '_final.pth'
    )

    history = []

    # ------------------------------------------------------------
    # Early stopping based ONLY on TRAINING LOSS.
    # No validation split is created. All training patients are used.
    # This is convergence-based stopping, not validation-based model selection.
    # ------------------------------------------------------------
    best_train_loss = float('inf')
    best_epoch = 0
    patience_counter = 0

    best_model_path = os.path.join(
        model_dir,
        save_name + '_best_train_loss.pth'
    )

    stopped_epoch = args.epoch

    for epoch in range(args.epoch):
        print('\n========== Epoch {}/{} =========='.format(
            epoch + 1, args.epoch
        ))

        train_loss, train_result, _, _ = run_epoch(
            train_loader,
            net,
            criterion,
            device,
            optimizer=optimizer,
            scheduler=scheduler,
            desc='Train'
        )

        print_metrics('Train', train_loss, train_result)

        improved = (best_train_loss - train_loss) > args.early_stop_min_delta

        if improved:
            best_train_loss = train_loss
            best_epoch = epoch + 1
            patience_counter = 0

            torch.save(
                {
                    'model_state_dict': net.state_dict(),
                    'input_dim': input_dim,
                    'epoch': epoch + 1,
                    'dataset': args.dataset,
                    'task': args.task,
                    'fold': args.k_folder,
                    'split_level': 'patient_mean_feature',
                    'class_weighted_loss': True,
                    'class_weights': class_weights.detach().cpu().numpy().tolist(),
                    'early_stopping_metric': 'train_loss',
                    'best_train_loss': float(best_train_loss),
                    'early_stop_patience': args.early_stop_patience,
                    'early_stop_min_delta': args.early_stop_min_delta
                },
                best_model_path
            )

            print(
                '==> Train loss improved to {:.6f}. Saved best model.'.format(
                    best_train_loss
                )
            )
        else:
            patience_counter += 1
            print(
                '==> No sufficient train-loss improvement. Patience: {}/{}'.format(
                    patience_counter,
                    args.early_stop_patience
                )
            )

        history.append({
            'Epoch': epoch + 1,
            'LR': optimizer.param_groups[0]['lr'],
            'Train Loss': train_loss,
            'Train Acc': train_result[4],
            'Train Pre': train_result[5],
            'Train Rec': train_result[6],
            'Train Spe': train_result[7],
            'Train F1': train_result[8],
            'Train AUC': train_result[9],
            'Best Train Loss': best_train_loss,
            'Best Epoch': best_epoch,
            'Patience Counter': patience_counter
        })

        pd.DataFrame(history).to_csv(
            os.path.join(result_dir, save_name + '_history.csv'),
            index=False
        )

        if patience_counter >= args.early_stop_patience:
            stopped_epoch = epoch + 1
            print()
            print(
                '==> Early stopping triggered at epoch {}.'.format(
                    stopped_epoch
                )
            )
            print(
                '==> Best epoch: {} | Best Train Loss: {:.6f}'.format(
                    best_epoch,
                    best_train_loss
                )
            )
            break

    best_checkpoint = torch.load(
        best_model_path,
        map_location=device
    )
    net.load_state_dict(best_checkpoint['model_state_dict'])

    print()
    print(
        '==> Restored best train-loss model from epoch {}.'.format(
            best_epoch
        )
    )

    torch.save(
        {
            'model_state_dict': net.state_dict(),
            'input_dim': input_dim,
            'epoch': best_epoch,
            'stopped_epoch': stopped_epoch,
            'dataset': args.dataset,
            'task': args.task,
            'fold': args.k_folder,
            'split_level': 'patient_mean_feature',
            'class_weighted_loss': True,
            'class_weights': class_weights.detach().cpu().numpy().tolist(),
            'early_stopping_metric': 'train_loss',
            'best_train_loss': float(best_train_loss),
            'early_stop_patience': args.early_stop_patience,
            'early_stop_min_delta': args.early_stop_min_delta
        },
        model_path
    )

    print()
    print('==> Saved final checkpoint:', model_path)

    print()
    print('========================================')
    print('Split Level: Patient Mean Feature')
    print('Validation: None')
    print('Max Training Epochs:', args.epoch)
    print('Early Stopping Metric: Train Loss')
    print('Early Stop Patience:', args.early_stop_patience)
    print('Early Stop Min Delta:', args.early_stop_min_delta)
    print('Best Epoch:', best_epoch)
    print('Stopped Epoch:', stopped_epoch)
    print('Now evaluating TEST exactly once.')
    print('========================================')
    print()

    test_loss, test_result, test_targets, test_outputs = run_epoch(
        test_loader,
        net,
        criterion,
        device,
        optimizer=None,
        scheduler=None,
        desc='Test'
    )

    print_metrics('TEST ', test_loss, test_result)

    tn, fp, fn, tp, acc, pre, rec, spe, f1, auc = test_result

    final_result = pd.DataFrame([{
        'Dataset': args.dataset,
        'Task': args.task,
        'Fold': args.k_folder,
        'Split Level': 'patient_mean_feature',
        'Input Dim': input_dim,
        'Train Patients': len(train_patient_idx),
        'Test Patients': len(test_patient_idx),
        'Train Original Samples': int(np.sum(patient_sample_counts[train_patient_idx])),
        'Test Original Samples': int(np.sum(patient_sample_counts[test_patient_idx])),
        'Max Epochs': args.epoch,
        'Best Epoch': best_epoch,
        'Stopped Epoch': stopped_epoch,
        'Best Train Loss': float(best_train_loss),
        'Early Stop Patience': args.early_stop_patience,
        'Early Stop Min Delta': args.early_stop_min_delta,
        'Class Weight 0': float(class_weights[0].item()),
        'Class Weight 1': float(class_weights[1].item()),
        'Test Loss': test_loss,
        'Test TN': tn,
        'Test FP': fp,
        'Test FN': fn,
        'Test TP': tp,
        'Test Acc': acc,
        'Test Pre': pre,
        'Test Rec': rec,
        'Test Spe': spe,
        'Test F1': f1,
        'Test AUC': auc
    }])

    result_path = os.path.join(
        result_dir,
        save_name + '_test.csv'
    )

    final_result.to_csv(result_path, index=False)

    np.savez(
        os.path.join(
            result_dir,
            save_name + '_test_outputs.npz'
        ),
        targets=test_targets,
        outputs=test_outputs
    )

    print()
    print('==> Result saved:', result_path)



def main():
    parser = argparse.ArgumentParser(
        description='Patient-mean feature classification - patient-level 5-fold CV with train-loss early stopping and no validation split'
    )
    parser.add_argument('--dataset',      type=str, required=True, choices=['shanghai', 'colas'])
    parser.add_argument('--task',         type=str, required=True, choices=['1vs2', 'com', 'mac', 'mic', 't2d'])
    parser.add_argument('--feature_path', type=str, required=True)
    parser.add_argument('--save_dir', type=str, default='./output',
                        help='Root directory containing result, split, and model_save folders.')
    parser.add_argument('--batch_size',   type=int, default=48)
    parser.add_argument('--epoch',        type=int, default=20)
    parser.add_argument('--learn_rate',   type=float, default=4e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_steps', type=int, default=100)
    parser.add_argument('--early_stop_patience', type=int, default=10,
                        help='Stop if training loss does not improve for this many consecutive epochs.')
    parser.add_argument('--early_stop_min_delta', type=float, default=1e-4,
                        help='Minimum decrease in training loss required to count as an improvement.')
    parser.add_argument('--seed',         type=int, default=999)
    parser.add_argument('--num_workers',  type=int, default=8)
    args = parser.parse_args()
    args.save_dir = os.path.abspath(os.path.expanduser(args.save_dir))
    os.makedirs(args.save_dir, exist_ok=True)
    result_dir = os.path.join(args.save_dir, 'result')


    # Run patient-mean-feature 5-fold CV: 4 folds train, 1 fold test. No validation set.
    for fold in range(5):
        print('\n\n' + '=' * 70)
        print('FOLD {}/5'.format(fold + 1))
        print('=' * 70)
        run_fold(args, fold)


    # Aggregate the five test results.
    rows = []
    for fold in range(5):
        result_path = os.path.join(
            result_dir,
            'FeaturePatientMean_{}_{}_fold{}_test.csv'.format(
                args.dataset, args.task, fold
            )
        )
        rows.append(pd.read_csv(result_path).iloc[0])

    fold_df = pd.DataFrame(rows)

    metric_columns = [
        'Test Loss', 'Test Acc', 'Test Pre', 'Test Rec',
        'Test Spe', 'Test F1', 'Test AUC'
    ]

    print('\n\n' + '=' * 70)
    print('FINAL 5-FOLD RESULTS: MEAN +/- SD')
    print('=' * 70)


    summary = []
    for metric in metric_columns:
        values = pd.to_numeric(fold_df[metric], errors='coerce').to_numpy(dtype=float)
        mean = np.nanmean(values)
        sd = np.nanstd(values, ddof=1)

        print('{:<12s}: {:.4f} +/- {:.4f}'.format(metric, mean, sd))

        summary.append({
            'Metric': metric,
            'Mean': mean,
            'SD': sd
        })

    fold_df.to_csv(
        os.path.join(
            result_dir,
            'FeaturePatientMean_{}_{}_5fold_results.csv'.format(
                args.dataset, args.task
            )
        ),
        index=False
    )

    pd.DataFrame(summary).to_csv(
        os.path.join(
            result_dir,
            'FeaturePatientMean_{}_{}_5fold_mean_sd.csv'.format(
                args.dataset, args.task
            )
        ),
        index=False
    )



if __name__ == '__main__':
    main()


