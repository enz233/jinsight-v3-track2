#!/usr/bin/env python
"""集群环境验证脚本(自动装依赖+编译HAIS):Web表单跑这个即可。
用法: python cluster_check.py --config <集群yaml路径>
"""
import os, sys, subprocess, glob

def run(cmd, shell=True):
    print(f"\n>> {cmd}")
    r = subprocess.run(cmd, shell=shell, capture_output=True, text=True)
    if r.returncode != 0:
        print("!! 返回码", r.returncode)
        print(r.stderr[-1500:] if r.stderr else r.stdout[-1500:])
    return r.returncode == 0

def setup_deps():
    """装 spconv/cumm(cp38 cu118),编译 HAIS。若已装则跳过。"""
    # 1) 检查 spconv 是否可用
    try:
        import spconv.pytorch as spconv
        print("[OK] spconv 已可用")
    except Exception:
        print("[..] 安装 spconv-cu118 ...")
        wheels = sorted(glob.glob("./wheels/cumm_cu118*.whl") + glob.glob("./wheels/spconv_cu118*.whl"))
        # 若 wheels 不在 ./wheels,尝试常见位置
        if not wheels:
            for pat in ["**/wheels/*cu118*.whl", "*cu118*.whl"]:
                wheels = sorted(glob.glob(pat, recursive=True))
                if wheels:
                    break
        if not wheels:
            print("!! 找不到 spconv wheel,尝试在线安装")
            run("pip install spconv-cu118 cumm-cu118 -i https://pypi.tuna.tsinghua.edu.cn/simple")
        else:
            for w in wheels:
                run(f"pip install {w}")
    # 2) 检查 HAIS_OP 是否可导入,不可则编译
    try:
        import HAIS_OP
        print("[OK] HAIS_OP 已可用")
    except Exception:
        print("[..] 编译 HAIS_OP ...")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        cuda_home = os.environ.get("CUDA_HOME", "")
        # 推断 CUDA_HOME
        if not cuda_home:
            for cand in ["/usr/local/cuda", "/public/software/cuda", "/opt/cuda"]:
                if os.path.exists(cand):
                    cuda_home = cand
                    break
        if cuda_home:
            os.environ["CUDA_HOME"] = cuda_home
            os.environ["CPLUS_INCLUDE_PATH"] = f"{cuda_home}/include:{os.environ.get('CPLUS_INCLUDE_PATH','')}"
        ok = run("cd lib/hais_ops && python setup.py build_ext develop && cd ../..")
        if not ok:
            print("!! HAIS 编译失败,检查 gcc/nvcc")
            run("which gcc g++ nvcc")

def main():
    print("========== EV-UAV 集群环境验证 ==========")
    setup_deps()

    import torch
    print(f"\n[OK] torch {torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"     device={torch.cuda.get_device_name(0)} mem={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GB")
    print(f"     cudnn={torch.backends.cudnn.is_available()}")

    import spconv.pytorch as spconv
    print("[OK] spconv import")

    import HAIS_OP
    print("[OK] HAIS_OP import")

    # 数据
    from configs.configs import cfg
    from dataset.ev_uav import EvUAV
    print(f"\n[OK] cfg.root = {cfg.root}")
    ds = EvUAV(cfg, mode="val")
    ds.file_list = sorted(ds.file_list)
    print(f"[OK] val 序列数 = {len(ds)}")

    # 前向
    from model.evspsegnet import evspsegnet
    net = evspsegnet(cfg).eval().cuda()
    print(f"[OK] 模型参数 = {sum(p.numel() for p in net.parameters())}")
    ev = ds.custom_collate([ds[0]])
    with torch.no_grad():
        preds, _ = net(ev["voxel_ev"])
        p2v = ev["p2v_map"].long().cuda()
        preds = preds[p2v].reshape(-1).cpu()
    print(f"[OK] 前向输出 {tuple(preds.shape)} on {len(ev['locs'])} events")
    print("========== 全部通过,可以正式训练 ==========")

if __name__ == "__main__":
    main()
