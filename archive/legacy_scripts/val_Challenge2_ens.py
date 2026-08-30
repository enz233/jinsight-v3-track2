"""最终提交:新模型+旧模型+x镜像TTA 集成,再轨迹传播 (conf_hi=0.75, conf_lo=0.1, R=4)"""
from pathlib import Path
import numpy as np
import torch
import tqdm

from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet

NEW_W = Path("/home/enz/EV-UAV/log/model/best_iou_seed37.pt")
OLD_W = Path("/home/enz/EV-UAV/log/model/best_iou_seed37_epoch41_backup.pt")
OUTPUT_DIR = Path("/home/enz/EV-UAV-dataset/val-pred-ens")
PREDICTION_THRESHOLD = 0.75
CONF_LO = 0.1
R = 4.0
MIN_ANCHOR = 4


def make_net(wpath):
    net = evspsegnet(cfg).eval().cuda()
    net.load_state_dict(torch.load(wpath, map_location='cuda:0'))
    return net


def collate_raw(ds, raw):
    return ds.custom_collate([raw])


def flip_x_raw(raw, res):
    r = {}
    for k, v in raw.items():
        r[k] = v.copy() if isinstance(v, np.ndarray) else v
    loc = r['ev_loc'].copy(); loc[:, 0] = (res[0] - 1) - loc[:, 0]
    norm = r['evs_norm'].copy(); norm[:, 0] = 1.0 - norm[:, 0]
    r['ev_loc'] = loc; r['evs_norm'] = norm
    return r


def forward_one(net, ev):
    with torch.no_grad():
        p2v = ev['p2v_map'].long().cuda()
        preds, _ = net(ev['voxel_ev'])
        return preds[p2v].squeeze().cpu()


def trajectory_post(x, y, t, pred, conf_hi=PREDICTION_THRESHOLD, conf_lo=CONF_LO, R=R, ma=MIN_ANCHOR):
    x = x.float(); y = y.float(); t = t.float()
    out = pred.clone(); nwin = int((t.max() - t.min()) / 50) + 1; centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50); hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= ma:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    keys = sorted(centers.keys())
    if not keys: return out
    def pos_at(i):
        b = [k for k in keys if k <= i]; a = [k for k in keys if k >= i]
        if b and a:
            p, q = b[-1], a[0]
            if p == q: return centers[p]
            f = (i - p) / (q - p)
            return (centers[p][0] * (1 - f) + centers[q][0] * f, centers[p][1] * (1 - f) + centers[q][1] * f)
        return centers[b[-1]] if b else centers[a[0]]
    for i in range(nwin):
        p = pos_at(i); m = (t >= i * 50) & (t < (i + 1) * 50); sel = m & (pred >= conf_lo)
        if sel.any():
            dist = torch.sqrt((x[sel] - p[0]) ** 2 + (y[sel] - p[1]) ** 2)
            out[sel] = torch.where(dist < R, torch.ones_like(out[sel]), out[sel])
    return out


def save_prediction(source_path, output_path, prediction):
    with np.load(source_path) as data:
        source_ev = data["ev"]
        if len(source_ev) != len(prediction):
            raise ValueError(f"{source_path.name}: event count mismatch")
        predicted_ev = np.empty(len(source_ev), dtype=[
            ("x", source_ev.dtype["x"]), ("y", source_ev.dtype["y"]),
            ("t", source_ev.dtype["t"]), ("p", source_ev.dtype["p"]), ("label", np.int64)])
        for field in ("x", "y", "t", "p"):
            predicted_ev[field] = source_ev[field]
        predicted_ev["label"] = prediction
    np.savetxt(output_path, predicted_ev, fmt=["%d", "%d", "%.9f", "%d", "%d"], delimiter=" ")


if __name__ == "__main__":
    net_new = make_net(NEW_W)
    net_old = make_net(OLD_W)
    print("loaded ensemble: new + old")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    ds = EvUAV(cfg, mode='val'); ds.file_list = sorted(ds.file_list)
    pbar = tqdm.tqdm(total=len(ds), desc='video', unit='video', position=0, leave=True)
    for i in range(len(ds)):
        raw = ds[i]
        ev = collate_raw(ds, raw)
        ev_flip = collate_raw(ds, flip_x_raw(raw, cfg.res))
        with torch.no_grad():
            p = (forward_one(net_new, ev) + forward_one(net_old, ev) + forward_one(net_new, ev_flip)) / 3
            loc = ev['locs']
            x = loc[:, 1].float(); y = loc[:, 2].float(); t = loc[:, 3].float()
            p = trajectory_post(x, y, t, p)
            prediction = (p >= PREDICTION_THRESHOLD).to(torch.int64).numpy()

        fname = ds.file_list[i]
        source_path = Path(ds.root) / fname
        output_path = OUTPUT_DIR / f"{Path(fname).stem}.txt"
        save_prediction(source_path, output_path, prediction)
        pbar.update(1)
    pbar.close()
    print(f"prediction txt saved to: {OUTPUT_DIR}")
