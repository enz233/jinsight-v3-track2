import os
import zipfile

txt_dir = '/home/enz/EV-UAV-dataset/val-pred-txt'
out_zip = '/home/enz/EV-UAV-dataset/submission_val.zip'
files = sorted(f for f in os.listdir(txt_dir) if f.endswith('.txt'))
with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(os.path.join(txt_dir, f), f)  # 不带子目录,直接平铺
print('zipped', len(files), 'txt ->', out_zip, os.path.getsize(out_zip), 'bytes')
