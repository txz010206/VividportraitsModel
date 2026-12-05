import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import DataLoader
import yaml
import time
import os
import argparse
from src.dataset.e_id_dataset import ImageDataset
from src.models.id_encoder import VisualTransformer


def compute_loss(ids1, ids2):
    loss1 = 0
    id1 = torch.stack(ids1, dim=1)  # [bs, n, 512]
    mean1 = torch.mean(id1, dim=1)  # [bs, 512]
    # loss1 = F.pairwise_distance(id1.reshape(-1, 512), mean1.repeat(id1.shape[1], 1).view(-1, 512), p=2).mean()
    for id in ids1:
        loss1 += F.pairwise_distance(id, mean1, p=2).mean()
        # loss1 += torch.abs(id1 - mean1).mean()
    loss1 /= len(ids1)

    loss2 = 0
    id2 = torch.stack(ids2, dim=1)
    mean2 = torch.mean(id2, dim=1)
    # loss2 = F.pairwise_distance(id2.reshape(-1, 512), mean2.repeat(id2.shape[1], 1).view(-1, 512), p=2).mean()
    for id in ids2:
        loss2 += F.pairwise_distance(id, mean2, p=2).mean()
        # loss2 += torch.abs(id2 - mean2).mean()
    loss2 /= len(ids2)

    loss3 = F.pairwise_distance(mean1, mean2, p=2).mean()
    # loss3 = torch.abs(mean1 - mean2).mean()

    return loss1, loss2, loss3

def prints(strs: str, file_path: str):
    print(strs)
    with open(file_path, 'a') as f:
        f.write(strs + '\n')
    f.close()

def evaluate(model, val_dataloader):
    model.eval()
    same_loss, diff_loss = 0, 0
    with torch.no_grad():
        for data in val_dataloader:
            ids1, ids2 = [], []
            for image in data['images1']:
                ids1.append(model(image.to(device)))
            for image in data['images2']:
                ids2.append(model(image.to(device)))
            loss1, loss2, loss3 = compute_loss(ids1, ids2)
            same_loss += (loss1 + loss2) / 2
            diff_loss += loss3
    same_loss /= len(val_dataloader)
    diff_loss /= len(val_dataloader)
    return same_loss, diff_loss

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--from_ckpt', default=False)
    args = parser.parse_args()

    try_times = 2

    device = torch.device('cuda')
    with open('configs/train/e_id.yaml') as f:
        config = yaml.safe_load(f)
    f.close()
    model = VisualTransformer(**config['model']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['train']['lr'])
    dataset = ImageDataset(**config['dataset'])
    dataloader = DataLoader(dataset, batch_size=config['train']['batch_size'], shuffle=True, drop_last=True)

    val_dataset = ImageDataset(**config['val_dataset'])
    val_dataloader = DataLoader(val_dataset, batch_size=config['train']['val_batch_size'], shuffle=False)


    if args.from_ckpt:
        resume_dir = os.path.join('exp_output', 'id_encoder', str(try_times).zfill(3))
        dirs = sorted(os.listdir(resume_dir))
        path = dirs[-1]
        ckpt = torch.load(resume_dir, path)
        model.load_state_dict(ckpt)

    start_time = time.time()
    start_epoch = 0
    num_epoch = config['train']['epoch']
    log_path = os.path.join('log', 'id_' + str(try_times).zfill(3) + '.txt')
    save_folder = os.path.join('exp_output', 'id_encoder', str(try_times).zfill(3))
    os.makedirs(save_folder, exist_ok=True)

    for epoch in range(start_epoch, num_epoch):
        model.train()
        epoch_loss = 0
        same_loss, diff_loss = 0, 0
        prints('epoch {} start'.format(epoch), log_path)
        for i, data in enumerate(dataloader):
            # for key in data:
            #     data[key] = data[key].to(device)
            ids1 = []
            ids2 = []
            for image in data['images1']:
                ids1.append(model(image))
            for image in data['images2']:
                ids2.append(model(image))
            loss1, loss2, loss3 = compute_loss(ids1, ids2)
            # loss = (loss1 + loss2) * config['train']['weight']['same'] - loss3 * config['train']['weight']['diff']
            # loss = (loss1 + loss2) / 2 - config['train']['weight']['diff'] * loss3
            loss = (loss1 + loss2) / 2 + torch.relu((loss1 + loss2) / 2 - loss3 + config['train']['weight']['margin'])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss
            same_loss += (loss1 + loss2) / 2
            diff_loss += loss3

            if (i + 1) % 100 == 0:
                prints('  {} batch finish, same_loss: {}, diff_loss: {} loss: {}'.format(
                    i + 1, same_loss / (i + 1), diff_loss / (i + 1), epoch_loss / (i + 1)), log_path)
        prints('{}'.format(epoch_loss.item() / len(dataloader)), log_path)
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(save_folder, str(epoch).zfill(3) + '.pth'))
            prints('start_validate', log_path)
            val_same_loss, val_diff_loss = evaluate(model, val_dataloader)
            prints(f'  Validation - same_loss: {val_same_loss}, diff_loss: {val_diff_loss}', log_path)
