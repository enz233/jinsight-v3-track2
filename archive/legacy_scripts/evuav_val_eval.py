import torch
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load(cfg.model_path, map_location='cuda:0'))
print('loaded:', cfg.model_path)

ds = EvUAV(cfg, mode='val')
ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, collate_fn=ds.custom_collate)

evalu = evalute(cfg)
for sample, ev in enumerate(tqdm(dl, desc='val', unit='seq')):
    with torch.no_grad():
        x = ev['voxel_ev']; label = ev['seg_label'].float().cuda()
        p2v_map = ev['p2v_map'].long().cuda(); ev_locs = ev['locs'].float()
        idx = ev['idx_label']; ts = ev_locs[:, 3]
        preds, voxel = net(x)
        preds = preds[p2v_map].squeeze().cpu()
        evalu.matches[str(sample)] = {}
        evalu.matches[str(sample)]['seg_pred'] = preds
        evalu.matches[str(sample)]['seg_gt'] = label
        evalu.roc_update(ts, preds, idx, label.cpu(), ev_locs)

iou   = evalu.evaluate_semantic_segmantation_miou()
acc   = evalu.evaluate_semantic_segmantation_accuracy()
pd, fa = evalu.cal_roc()

print(f'\n=== VAL RESULTS (best_loss_seed37.pt) ===')
print(f'IoU  = {iou:.6f}')
print(f'Acc  = {acc:.6f}')
print(f'Pd   = {pd:.6f}')
print(f'Fa   = {fa:.10f}')
