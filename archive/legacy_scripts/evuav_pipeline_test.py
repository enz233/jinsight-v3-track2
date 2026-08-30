import torch
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet

print('cfg.root =', cfg.root)
ds = EvUAV(cfg, mode='val')
ds.file_list = sorted(ds.file_list)
print('val sequences:', len(ds))
ev = ds.custom_collate([ds[0]])
net = evspsegnet(cfg).eval().cuda()
with torch.no_grad():
    preds, voxel = net(ev['voxel_ev'])
preds = preds[ev['p2v_map']].reshape(-1).cpu()
label = ev['seg_label']
print('events:', label.shape[0], 'preds:', preds.shape[0])
assert label.shape[0] == preds.shape[0]
print('gt positives:', int((label == 1).sum()), 'pred>=0.9:', int((preds >= 0.9).sum()))
print('PIPELINE_OK')
