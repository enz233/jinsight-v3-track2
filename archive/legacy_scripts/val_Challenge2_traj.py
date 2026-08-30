"""基于 val_Challenge2.py 的提交生成: 加入轨迹传播后处理 (conf_lo=0.2, R=8, min_anchor=4)"""
from pathlib import Path
import numpy as np
import torch
import tqdm

from configs.configs import cfg
from dataset.ev_uav import EvUAV
from model.evspsegnet import evspsegnet

MODEL_PATH = Path(cfg.model_path)
OUTPUT_DIR = Path("/home/enz/EV-UAV-dataset/val-pred-txt-traj")
PREDICTION_THRESHOLD = 0.9
CONF_LO = 0.2
R = 8.0
MIN_ANCHOR = 4


def trajectory_post(x, y, t, pred, conf_hi=0.9, conf_lo=CONF_LO, R=R, min_anchor=MIN_ANCHOR):
    out = pred.clone()
    nwin = int((t.max() - t.min()) / 50) + 1
    centers = {}
    for i in range(nwin):
        m = (t >= i * 50) & (t < (i + 1) * 50)
        hi = m & (pred >= conf_hi)
        if int(hi.sum()) >= min_anchor:
            centers[i] = (float(x[hi].mean()), float(y[hi].mean()))
    keys = sorted(centers.keys())
    if not keys:
        return out
    def pos_at(i):
        b = [k for k in keys if k <= i]; a = [k for k in keys if k >= i]
        if b and a:
            p, q = b[-1], a[0]
            if p == q:
                return centers[p]
            f = (i - p) / (q - p)
            return (centers[p][0] * (1 - f) + centers[q][0] * f, centers[p][1] * (1 - f) + centers[q][1] * f)
        return centers[b[-1]] if b else centers[a[0]]
    for i in range(nwin):
        p = pos_at(i)
        m = (t >= i * 50) & (t < (i + 1) * 50)
        sel = m & (pred >= conf_lo)
        if sel.any():
            d = torch.sqrt((x[sel] - p[0]) ** 2 + (y[sel] - p[1]) ** 2)
            out[sel] = torch.where(d < R, torch.ones_like(out[sel]), out[sel])
    return out


def save_prediction(source_path, output_path, prediction):
    with np.load(source_path) as data:
        source_ev = data["ev"]
        if len(source_ev) != len(prediction):
            raise ValueError(
                f"{source_path.name}: event count {len(source_ev)} does not "
                f"match prediction count {len(prediction)}"
            )
        predicted_ev = np.empty(
            len(source_ev),
            dtype=[
                ("x", source_ev.dtype["x"]),
                ("y", source_ev.dtype["y"]),
                ("t", source_ev.dtype["t"]),
                ("p", source_ev.dtype["p"]),
                ("label", np.int64),
            ],
        )
        for field in ("x", "y", "t", "p"):
            predicted_ev[field] = source_ev[field]
        predicted_ev["label"] = prediction
    np.savetxt(output_path, predicted_ev, fmt=["%d", "%d", "%.9f", "%d", "%d"], delimiter=" ")


if __name__ == "__main__":
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weight not found: {MODEL_PATH}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    net = evspsegnet(cfg).eval().cuda()
    net.load_state_dict(torch.load(MODEL_PATH, map_location="cuda:0"))
    print("dict load: ", MODEL_PATH)

    dataset = EvUAV(cfg, mode="val")
    dataset.file_list = sorted(dataset.file_list)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=cfg.batch_size, collate_fn=dataset.custom_collate, shuffle=False,
    )

    pbar = tqdm.tqdm(total=len(dataloader), desc="video", unit="video", unit_scale=True, position=0, leave=True)
    for batch_index, ev in enumerate(dataloader):
        with torch.no_grad():
            p2v_map = ev["p2v_map"].long().cuda()
            ev_locs = ev["locs"]

            preds, _ = net(ev["voxel_ev"])
            preds = preds[p2v_map].reshape(-1).cpu()

            first_sample = batch_index * cfg.batch_size
            for local_index in ev_locs[:, 0].long().unique(sorted=True).tolist():
                sample_index = first_sample + local_index
                file_name = dataset.file_list[sample_index]
                source_path = Path(dataset.root) / file_name
                output_path = OUTPUT_DIR / f"{Path(file_name).stem}.txt"
                sample_mask = ev_locs[:, 0].long() == local_index
                pred = preds[sample_mask]
                # 轨迹传播后处理(在事件坐标上做)
                x = ev_locs[:, 1][sample_mask].float()
                y = ev_locs[:, 2][sample_mask].float()
                t = ev_locs[:, 3][sample_mask].float()
                pred = trajectory_post(x, y, t, pred)
                prediction = (pred >= PREDICTION_THRESHOLD).to(torch.int64).numpy()
                save_prediction(source_path, output_path, prediction)

        pbar.update(1)
    pbar.close()
    print(f"prediction txt files saved to: {OUTPUT_DIR}")
