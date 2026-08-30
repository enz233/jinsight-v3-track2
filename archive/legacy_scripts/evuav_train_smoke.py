import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':16:8'
import torch, random, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.stcloss import STCLoss
import torch.optim as optim

torch.use_deterministic_algorithms(True, warn_only=True)
torch.manual_seed(37); np.random.seed(37); random.seed(37)

net = evspsegnet(cfg).train().cuda()
ds = EvUAV(cfg, mode='train')
dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, collate_fn=ds.custom_collate)
stc = STCLoss(k=cfg.k, t=cfg.t, cfg=cfg).cuda()
opt = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()), lr=cfg.lr)

ev = next(iter(dl))
x = ev['voxel_ev']; label = ev['seg_label'].float().cuda()
p2v_map = ev['p2v_map'].long().cuda(); ev_locs = ev['locs'].float().requires_grad_()
preds, voxel = net(x)
loss = stc(voxel, p2v_map, preds, label)
opt.zero_grad(); loss.backward(); opt.step()
print('loss=', float(loss))
print('TRAIN_STEP_OK')
