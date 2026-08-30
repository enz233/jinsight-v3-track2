import torch, numpy as np
import spconv.pytorch as spconv
from configs.configs import cfg
from model.evspsegnet import evspsegnet

torch.manual_seed(0)
dev = 'cuda'
net = evspsegnet(cfg).to(dev).eval()
print('model created, params=', sum(p.numel() for p in net.parameters()))

spatial_shape = np.array([11*32, 9*32, 256*32])  # [352,288,8192]
N = 50000
xs = np.random.randint(0, int(spatial_shape[0]), N)
ys = np.random.randint(0, int(spatial_shape[1]), N)
ts = np.random.randint(0, int(spatial_shape[2]), N)
coords = np.concatenate([np.zeros((N,1), dtype=np.int64), xs[:,None], ys[:,None], ts[:,None]], axis=1)
indices = torch.from_numpy(coords).int().to(dev)
features = torch.rand(N, cfg.input_channel).to(dev)
x = spconv.SparseConvTensor(features, indices, spatial_shape, batch_size=1)
with torch.no_grad():
    output, voxel = net(x)
print('FORWARD_OK output', tuple(output.shape))
