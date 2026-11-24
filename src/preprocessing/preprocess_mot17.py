import argparse
import cv2
import os
import glob
import pandas as pd
import configparser

RAW_MOT_DIR = "datasets/MOT17/train"
OUT_VIDEO_DIR = "data/evidences/MOT17"
OUT_GT_DIR = "data/ground_truth/MOT17"

def processing(seq_name, root=RAW_MOT_DIR, video_dir=OUT_VIDEO_DIR, gt_dir=OUT_GT_DIR):
    seq_path = os.path.join(root, seq_name)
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

    os.makedirs(video_dir, exist_ok=True)
    video_out = os.path.join(video_dir, f"{seq_name}.mp4")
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
        os.makedirs(gt_dir, exist_ok=True)
        gt_out_path = os.path.join(gt_dir, f"{seq_name}_gt.csv")
        df_clean.to_csv(gt_out_path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Prepare MOT17 videos and evaluation CSVs")
    parser.add_argument("--root", default=RAW_MOT_DIR, help="Directory containing raw MOT17 sequences")
    parser.add_argument("--video-dir", default=OUT_VIDEO_DIR)
    parser.add_argument("--gt-dir", default=OUT_GT_DIR)
    parser.add_argument("--sequence", action="append")
    args = parser.parse_args()
    if not os.path.isdir(args.root):
        parser.error(f"MOT17 input directory not found: {args.root}")
    sequences = args.sequence or ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-09-FRCNN"]
    for sequence in sequences:
        processing(sequence, args.root, args.video_dir, args.gt_dir)


if __name__ == "__main__":
    main()
