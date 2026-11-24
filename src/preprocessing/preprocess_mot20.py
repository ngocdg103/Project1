import cv2
import os
import glob
import pandas as pd
import configparser

RAW_MOT_DIR = "C:/Users/ThinkPad/Desktop/dataProject1/MOT20/train"
OUT_VIDEO_DIR = "data/evidences/MOT20"
OUT_GT_DIR = "data/ground_truth/MOT20"

os.makedirs(OUT_VIDEO_DIR, exist_ok=True)
os.makedirs(OUT_GT_DIR, exist_ok=True)

def processing (seq_name):
    seq_path = os.path.join(RAW_MOT_DIR, seq_name) 
    print (f"\n Processing sequence: {seq_name}")

    # chuyen anh thanh video
    # trich xuat thong so fps (frame per sec):
    config = configparser.ConfigParser()
    config.read(os.path.join(seq_path, 'seqinfo.ini'))
    fps = config.getfloat('Sequence', 'frameRate')
    # lay tat ca anh trong sequence
    img_dir = os.path.join(seq_path, 'img1')
    images = sorted(glob.glob(f"{img_dir}/*.jpg")) # xep theo thu tu frame

    if not images:
        print(f"Bỏ qua {seq_name} vì không tìm thấy ảnh.")
        return

    # doc tung frame anh
    frame = cv2.imread(images[0])
    height, width, _ = frame.shape 

    video_out = os.path.join(OUT_VIDEO_DIR, f"{seq_name}.mp4")
    out = cv2.VideoWriter(video_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    for i in images: 
        out.write(cv2.imread(i))
    out.release() # đóng và hoàn tất video

    # read file gt
    gt_path = os.path.join(seq_path, 'gt', 'gt.txt')
    if os.path.exists(gt_path):
        print("Dang chuan hoa file Ground Truth")
        columns = [
            'frame', 'track_id', 'bb_left', 'bb_top',
            'bb_width', 'bb_height', 'conf',
            'class', 'visibility'
        ]    
        df = pd.read_csv(gt_path, names=columns)

        # chi giu lai class == 1 (nguoi di bo), visibility > 0
        df_clean = df[
            (df['class'] == 1) &
            (df['visibility'] > 0.0)
        ].copy() 

        # xuat gt ra file csv 
        gt_out_path = os.path.join(OUT_GT_DIR, f"{seq_name}_gt.csv")
        df_clean.to_csv(gt_out_path, index=False)


sequences_to_process = os.listdir(RAW_MOT_DIR)

for seq in sequences_to_process:
    processing(seq)
    