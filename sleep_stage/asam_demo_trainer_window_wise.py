import torch
import torch.nn as nn
import numpy as np
import pickle
import os
import natsort
import argparse
import random
import datetime
import csv
import torch.utils.tensorboard as tb

from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from .models.cnn_encoders import *
from torch.nn.utils.rnn import pad_sequence
from .utils.losses import *
from .utils.transforms import *
from .utils.asam import *
    
def str2bool(v):
    if isinstance(v, bool):
       return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

import torch

class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, data_list, label_list, num_channels=9, target_labels=[], permute=False, n=2, fs=50, transforms=None):
        self.data_list = [torch.tensor(data[:, :, :num_channels], dtype=torch.float32) for data in data_list]
        self.label_list = [torch.tensor(labels, dtype=torch.long) for labels in label_list]
        self.data_list = torch.concat(self.data_list, dim=0).unsqueeze(1)  # (Total_windows, 1, Length, Channels)
        self.label_list = torch.concat(self.label_list, dim=0)
        self.fs = fs
        
        self.augmented_data = []
        self.augmented_labels = []
        self.group_size = n
        self.transform = transforms
        self.num_channels = num_channels

        for target_label in target_labels:
            self._augment_data(target_label)

        if len(self.augmented_data) > 0:
            self.augmented_data = torch.stack(self.augmented_data)
            self.augmented_labels = torch.tensor(self.augmented_labels, dtype=torch.long)

        # Apply the grouping transformation to both original and augmented data
        self.data_list, self.label_list = self._group_data(self.data_list, self.label_list, n)

        if len(self.augmented_data) > 0:
            self.augmented_data, self.augmented_labels = self._group_data(self.augmented_data, self.augmented_labels, n)

        if permute:
            self.permute_data()

    def permute_data(self):
        self.data_list = self.data_list.reshape(-1, self.group_size, self.data_list.size(3), self.data_list.size(4))
        self.data_list = self.data_list.permute(0, 3, 1, 2)

        if len(self.augmented_data) > 0:
            self.augmented_data = self.augmented_data.reshape(-1, self.group_size, self.augmented_data.size(3), self.augmented_data.size(4))
            self.augmented_data = self.augmented_data.permute(0, 3, 1, 2)

    def _augment_data(self, target_label):
        m = self.fs // 50
        for idx in range(1, len(self.label_list) - 1):  # Skip first and last index for boundary safety
            if self.label_list[idx] == target_label:
                data_prev = self.data_list[idx - 1]
                data_curr = self.data_list[idx]
                data_next = self.data_list[idx + 1]

                new_data_1 = torch.cat((data_prev[:, 1000*m:, :], data_curr[:, :1000*m, :]), dim=1)
                new_data_2 = torch.cat((data_curr[:, 500*m:, :], data_next[:, :500*m, :]), dim=1)

                self.augmented_data.append(new_data_1)
                self.augmented_data.append(new_data_2)
                self.augmented_labels.append(target_label)
                self.augmented_labels.append(target_label)

    def _group_data(self, data, labels, n):
        grouped_data = []
        grouped_labels = []
        for idx in range(0, len(data) - n + 1):
            grouped_data.append(data[idx:idx+n]) 
            grouped_labels.append(labels[idx+n-1])  # Label for the last item in the group
        
        grouped_data = torch.stack(grouped_data)
        grouped_labels = torch.tensor(grouped_labels, dtype=torch.long)
        
        return grouped_data, grouped_labels

    def __len__(self):
        return len(self.data_list) + len(self.augmented_data)

    def __getitem__(self, idx):
        if idx < len(self.data_list):
            data, label = self.data_list[idx], self.label_list[idx]
        else:
            aug_idx = idx - len(self.data_list)
            data, label = self.augmented_data[aug_idx], self.augmented_labels[aug_idx]
        
        if self.transform:
            # data = data.squeeze(1)
            orignal_shape = data.shape
            data = data.reshape(self.num_channels, -1)
            data, label = self.transform(data, label)
            # data = data.unsqueeze(1)
            data = data.reshape(orignal_shape)

        return data, label


def build_transforms(transforms = ["MagScale, RandShuffle"], n_channels = 9, noise_minmax = None):
    train_transforms_list = [ToTensor()]

    for transform in transforms:
        if transform == 'MagScale':
            train_transforms_list.append(MagScale())
        if transform == 'MagScaleRandCh':
            train_transforms_list.append(MagScaleRandCh(n_channels=n_channels))        
        if transform == 'TimeScale':
            train_transforms_list.append(TimeScale(n_channels=n_channels))
        if transform == 'RandShuffle':
            train_transforms_list.append(RandShuffle())
        if transform == 'AddRandGaussian2All':
            train_transforms_list.append(AddRandGaussian2All())
        if transform == 'InjectRandGaussian':
            train_transforms_list.append(InjectRandGaussian(n_channels=n_channels))
        if transform == 'NormaliseAndAddRandNoise':
            if noise_minmax:
                noise_min, noise_max = noise_minmax.split('_')
                noise_min, noise_max = float(noise_min), float(noise_max)
            else:
                noise_min, noise_max = 0.8, 1.3
            train_transforms_list.append(NormaliseAndAddRandNoise(noise_min=noise_min, noise_max=noise_max))
        if transform == 'SelectOne':
            train_transforms_list.append(SelectOne(n_channels=n_channels))
        if transform == 'SelectOneEval':
            train_transforms_list.append(SelectOneEval(n_channels=n_channels))
        if transform == 'NormaliseOnly':
            train_transforms_list.append(NormaliseOnly())
        
    
    train_transforms = Compose(train_transforms_list)
    return train_transforms


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='resnet18', help='Model name')
    parser.add_argument('--gpu', type=int, default=0, help='GPU number')
    parser.add_argument('--seed', type=int, default=5, help='Random seed')
    parser.add_argument('--use_tb', type=str2bool, default=False, help='Use tensorboard')
    parser.add_argument("--lr", type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--split_ratio', type=float, default=0.8)
    parser.add_argument('--num_channels', type=int, default=9)
    parser.add_argument('--group_size', type=int, default=1)
    parser.add_argument('--loss_weight', type=str, default='dynamic', choices=['dynamic', 'default'])
    parser.add_argument('--reshape', type=int, default=1)
    parser.add_argument('--fs', type=int, default=50)
    parser.add_argument('--mix_db', type=str2bool, default=False)
    parser.add_argument('--target_db', type=str, default='3', choices=['1', '2', 'mixed'])
    parser.add_argument('--aug_labels', type=str, default='')
    parser.add_argument('--nofill', type=str2bool, default=True)
    parser.add_argument('--no_norm', type=str2bool, default=False)
    parser.add_argument('--noise_minmax', type=str, default='0.2_0.5')
    parser.add_argument('--tag', type=str, default='')

    args = parser.parse_args()

    transforms = ["NormaliseOnly"]
    val_transforms = ["NormaliseOnly"]
    tf_str = "_".join(transforms)
    transforms = build_transforms(transforms, n_channels = args.num_channels, noise_minmax=args.noise_minmax)
    val_transforms = build_transforms(val_transforms, n_channels = args.num_channels, noise_minmax=args.noise_minmax)

    # aug_labels = [2, 4] # 4만 augmentation하고 resnet 같은거 돌렸을떄가 train_acc는 제일 높았음. 여전히 test acc는 80
    aug_labels = []
    aug_labels = [] if len(args.aug_labels) == 0 else [int(a) for a in args.aug_labels.split(',')]
    use_tb = args.use_tb
    norm_text = '' if not args.no_norm else '_NONORM'
    settings = f'ASAM_WINDOW_WISE_Seed{args.seed}_{args.model}{norm_text}_{tf_str}_LR{args.lr}_BS{args.batch_size}' + \
              f'_{args.loss_weight}_FS{args.fs}_MIX{args.mix_db}_{args.noise_minmax}_tag_{args.tag}'
    tb_name = f'{str(datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S"))}_'+ settings
    
    if args.nofill:
        tb_name += '_NOFILL'
    
    if len(aug_labels) > 0:
        tb_name += '_AUG' + ','.join([str(a) for a in aug_labels])
    if len(args.tag) > 0:
        tb_name += '_' + args.tag

    if use_tb:
        TB_WRITER = tb.SummaryWriter(f'/home/honeynaps/data/tensorboards/{tb_name}')
        
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.mix_db:
        dataset_dirs = [f'/home/honeynaps/data/dataset/PICKLE/SLEEP_{args.fs}',
                        f'/home/honeynaps/data/dataset2/PICKLE/SLEEP_{args.fs}']
    else:
        db_option = ''

        if args.target_db == '2':
            db_option = '2'
        elif args.target_db == 'mixed':
            db_option = '_mixed'
        elif args.target_db == '3':
            db_option = '3'
        dataset_dirs = [f'/home/honeynaps/data/dataset{db_option}/PICKLE/SLEEP_{args.fs}']
        
    for i in range(len(dataset_dirs)):
        if args.nofill:
            dataset_dirs[i] += '_NOFILL'

        if args.no_norm:
            dataset_dirs[i] = f'/home/honeynaps/data/dataset/PICKLE/SLEEP_50_NO_NORM_NOFILL'

    train_data_list  = []
    train_label_list = []
    val_data_list    = []
    val_label_list   = []

    all_paths = []
    for dataset_dir in dataset_dirs:
        all_paths.extend([os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) if f.endswith('.pickle')])

    not_in_files =  ['SCH-190703R2_M-70-OB-SE.pickle', 'SCH-180821R2_M-70-OB-MO.pickle', 'AJD-130916R1_M-10-OV-MO.pickle'] + \
                    ['SCH-180823R2_F-20-OB-SE.pickle', 'SCH-180720R1_M-10-NW-SE.pickle']
    not_in_files_str = ' '.join(not_in_files)

    with open(f'/home/honeynaps/data/eis/resnet/tbs/{settings}.txt', 'w') as f:
        f.write(f"Settings:{settings}\n")
        f.write(f"Seed:{args.seed}\n")
        f.write(f"Excluded files:{not_in_files_str}\n")

    for no_fn in not_in_files:
        no_path = os.path.join(dataset_dirs[0], no_fn)
        if no_path not in all_paths:
            print(f'{no_fn} not in file_names')
            continue
        all_paths.remove(no_path)

    print(f'Number of files: {len(all_paths)}')

    file_paths = natsort.natsorted(all_paths)
    random_indices = np.random.permutation(len(file_paths))
    file_paths = [file_paths[i] for i in random_indices]

    train_set_ratio = args.split_ratio
    train_paths = file_paths[:]
    val_dir = "/home/honeynaps/data/GOLDEN/PICKLE/SLEEP_50_NOFILL"
    val_paths = [os.path.join(val_dir, f) for f in os.listdir(val_dir) if f.endswith('.pickle')]

    for file_path in train_paths:
        if file_path.endswith('.pickle'):
            with open(file_path, 'rb') as f:
                data_dict = pickle.load(f)
                train_data_list.append(data_dict['x'])
                train_label_list.append(data_dict['y'])
    
    for file_path in val_paths:
        if file_path.endswith('.pickle'):
            with open(file_path, 'rb') as f:
                data_dict = pickle.load(f)
                val_data_list.append(data_dict['x'])
                val_label_list.append(data_dict['y'])
                
    pretrained = True
    pin_memory = True
    drop_last = True if args.model == 'attn_lstm' else False
    reshape_factor = args.reshape
    num_channels = args.num_channels
    # Dataset and DataLoader
    train_dataset = CustomDataset(train_data_list, train_label_list, num_channels, aug_labels, permute=pretrained, n=args.group_size, transforms=transforms)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, pin_memory=pin_memory, shuffle=True, drop_last=drop_last)
    
    test_dataset = CustomDataset(val_data_list, val_label_list, num_channels, permute=pretrained, n=args.group_size, transforms=val_transforms)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=args.batch_size, pin_memory=pin_memory, shuffle=False, drop_last=drop_last)

    # Initialize model
    if args.model == 'resnet18':
        model = resnet18(num_channels=num_channels, pretrained=pretrained)
    elif args.model == 'resnet50':
        model = resnet50(num_channels=num_channels, pretrained=pretrained)
    elif args.model == 'regnet128':
        model = regnet128(num_channels=num_channels, pretrained=pretrained)
    elif args.model == 'regnet16':
        model = regnet16(num_channels=num_channels, pretrained=pretrained)
    elif args.model == 'swin':
        model = swin_transformer(num_channels=num_channels)
    elif args.model == 'convnext':
        model = conv_next(num_channels=num_channels)
    elif args.model == "attn_lstm":
        model = AttenLSTMFCN(args.batch_size, 30 * args.fs, input_channels=num_channels)
        

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    num_signals = 1500 * (args.fs // 50)

    if args.loss_weight == 'default':
        class_weights = [1.0, 1.0, 1.0, 1.0, 1.0]
    else:
        vals_dict = {}
        for i in train_dataset.label_list.tolist():
            label = i
            if label in vals_dict.keys():
                vals_dict[label] += 1
            else:
                vals_dict[label] = 1
        total = sum(vals_dict.values())
        weight_dict = {k: (1 - (v / total)) for k, v in vals_dict.items()}
        class_weights = [weight_dict[i] for i in range(5)]

    # criterion = nn.CrossEntropyLoss(ignore_index=-1, weight=torch.tensor(class_weights).to(device))
    criterion = ASLSingleLabel()
    optimizer = torch.optim.Adam(
        params       = model.parameters(), 
        lr           = args.lr,
        weight_decay = 0.0001,
        amsgrad      = False)
    minimizer = ASAM(optimizer, model, rho=0.5, eta=0.001)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(minimizer.optimizer, 200)

    best_val_acc = 0.0
    num_epochs = 300
    for epoch in range(num_epochs):  # Number of epochs
        print(tb_name)
        model.train()
        running_loss = 0.0
        acc_mean = 0.0
        for data, labels in train_loader:
            data = data.to(device)  
            labels = labels.to(device)

            data = data.reshape(-1, num_channels, args.group_size * reshape_factor, num_signals // reshape_factor)
            
            outputs = model(data)  # Outputs shape: (Batch, Max_Time_steps, num_classes)
            outputs = outputs.reshape(-1, outputs.size(-1))  # Flatten to (Total_windows, num_classes)
            labels = labels.reshape(-1)  # Flatten to (Total_windows,)
            loss = criterion(outputs, labels)
            loss.mean().backward()
            minimizer.ascent_step()

            outputs = model(data)  # Outputs shape: (Batch, Max_Time_steps, num_classes)
            outputs = outputs.reshape(-1, outputs.size(-1))  # Flatten to (Total_windows, num_classes)
            labels = labels.reshape(-1)  # Flatten to (Total_windows,)
            loss = criterion(outputs, labels)
            loss.mean().backward()
            minimizer.descent_step()
            
            acc_mean += (outputs.argmax(dim=-1) == labels).float().mean().item()
            running_loss += loss.item()
        
        # scheduler.step()

        y_true, y_pred = [], []
        with torch.no_grad():
            model.eval()
            val_loss = 0.0
            val_acc_mean = 0.0
            for data, labels in test_loader:
                data = data.to(device)
                labels = labels.to(device)
                data = data.reshape(-1, num_channels, args.group_size * reshape_factor, num_signals // reshape_factor)
                
                outputs = model(data)
                outputs = outputs.reshape(-1, outputs.size(-1))
                labels = labels.reshape(-1)
                
                loss = criterion(outputs, labels)
                val_acc_mean += (outputs.argmax(dim=-1) == labels).float().mean().item()
                val_loss += loss.item()

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(outputs.argmax(dim=-1).cpu().numpy())

        print(f"Weights: {class_weights}")
        print(f'Epoch {epoch+1}/{num_epochs}, Train Loss: {running_loss/len(train_loader):.4f}, Train Acc: {acc_mean/len(train_loader):.4f}, Val Acc: {val_acc_mean/len(test_loader):.4f}')
        cm = confusion_matrix(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
        print(f'Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}')
        labels_wise_acc = cm.diagonal()/cm.sum(axis=1)
        print(labels_wise_acc)
        print(cm)

        train_acc = acc_mean/len(train_loader)
        val_acc = val_acc_mean/len(test_loader)
        if val_acc > best_val_acc and val_acc >= 0.87:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'/home/honeynaps/data/saved_models/{val_acc:.4f}_{settings}_ep{epoch}.pt')
            print(f'Saved {val_acc:.4f}_{settings}.pt with val acc: {val_acc:.4f}')

        if use_tb:
            TB_WRITER.add_scalar('Loss/Train', running_loss/len(train_loader), epoch)
            TB_WRITER.add_scalar('Loss/Val', val_loss/len(test_loader), epoch)
            TB_WRITER.add_scalar('Acc/Train', acc_mean/len(train_loader), epoch)
            TB_WRITER.add_scalar('Acc/Val', val_acc_mean/len(test_loader), epoch)
        