# 无人机与鸟类干扰识别

《深度学习实践》大作业 · 基础题 1：鸟类与无人机干扰识别
## 目录

```
deeplearningFN/
├── data/
│   ├── raw_dvb/valid/          # 原始 COCO 数据
│   └── dvb/                    # YOLO 格式 + 划分（images/ labels/ dvb.yaml stats.json）
├── src/
│   ├── prepare_data.py         # COCO→YOLO + dHash 分组划分
│   ├── train_detector.py       # YOLOv8 迁移学习
│   ├── evaluate.py             # 自研统一评测（AP@0.5 / FPPI / 小目标召回）
│   ├── val_official.py         # Ultralytics 官方验证（mAP@0.5:0.95）
│   ├── cascade.py              # 第二级分类器 + 分数融合
│   ├── temporal_vote.py        # 时序一致性投票
│   ├── predict.py              # 推理入口（图片/文件夹/视频）
│   ├── figures.py              # 生成报告图表
│   └── gen_numbers.py          # 指标 → numbers.tex
├── runs/                       # 训练、评测输出
├── figures/                    # 报告图片
└── report/report.tex           # 实验报告（xelatex 编译）
```

## 复现

```bash
# 环境：Python 3.12 + PyTorch 2.5.1(cu124) + ultralytics
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 -f https://mirrors.aliyun.com/pytorch-wheels/cu124/
pip install ultralytics
python src/prepare_data.py
python src/train_detector.py --model weights/yolov8n.pt --epochs 30 --imgsz 640 --name n_640_s0
python src/evaluate.py --weights runs/detect/n_640_s0/weights/best.pt --tag n_640_s0
python src/val_official.py --weights runs/detect/n_640_s0/weights/best.pt --tag n_640_s0
python src/cascade.py --det runs/detect/n_640_s0/weights/best.pt --tag n_640_s0
python src/temporal_vote.py --tag n_640_s0
python src/figures.py --tag n_640_s0
python src/gen_numbers.py
cd report && xelatex report.tex && xelatex report.tex
```
