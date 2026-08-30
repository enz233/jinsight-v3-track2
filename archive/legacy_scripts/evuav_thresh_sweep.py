import torch, numpy as np
from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet
from utils.eval import evalute
from tqdm import tqdm

net = evspsegnet(cfg).eval().cuda()
net.load_state_dict(torch.load(cfg.model_path, map_location='cuda:0'))

ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)
dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, collate_fn=ds.custom_collate)

# 前向一次,保存原始预测(logits/概率),之后只改阈值
data = []
for ev in tqdm(dl, desc='forward', leave=False):
    with torch.no_grad():
        x = ev['voxel_ev']; label = ev['seg_label'].float().cuda()
        p2v_map = ev['p2v_map'].long().cuda(); ev_locs = ev['locs'].float()
        idx = ev['idx_label']; ts = ev_locs[:, 3]
        preds, voxel = net(x)
        preds = preds[p2v_map].squeeze().cpu()
        data.append(dict(preds=preds, label=label, ts=ts, idx=idx, ev_locs=ev_locs))

def eval_at(thresh):
    ev = evalute(cfg)
    for i, d in enumerate(data):
        ev.matches[str(i)] = {'seg_pred': d['preds'], 'seg_gt': d['label']}
        ev.roc_update(d['ts'], d['preds'], d['idx'], d['label'].cpu(), d['ev_locs'], thresh=thresh)
    iou = float(ev.evaluate_semantic_segmantation_miou(thresh))
    acc = float(ev.evaluate_semantic_segmantation_accuracy(thresh))
    pd, fa = ev.cal_roc()
    score = 0.4*pd + 0.3*np.exp(-10000*fa) + 0.2*iou + 0.1*acc
    return iou, acc, pd, fa, score

print(f"{'thresh':>7} | {'IoU':>7} {'Acc':>7} {'Pd':>7} {'Fa':>11} {'Score':>7}")
best = None
for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99]:
    iou, acc, pd, fa, score = eval_at(t)
    print(f"{t:>7.2f} | {iou:>7.4f} {acc:>7.4f} {pd:>7.4f} {fa:>11.2e} {score:>7.4f}")
    if best is None or score > best[1]:
        best = (t, score)
print(f"\n最优阈值: {best[0]:.2f}, Score={best[1]:.4f}")
