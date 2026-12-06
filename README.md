# 无人机与鸟类干扰识别

《深度学习实践》大作业 · 基础题 1：鸟类与无人机干扰识别（区分无人机与鸟类目标）

## 任务与方案

把"区分无人机与鸟类"拆成三级：

1. **检测**：YOLOv8n/s（COCO 预训练迁移）定位飞行物并给出粗类别；
2. **判别**：对检测框裁剪块用 ResNet18 二次判别无人机/鸟，与第一级分数融合；
3. **时序确认**：近似重复帧构成伪序列，用 IoU 关联 + k-of-n 投票抑制瞬时虚警。

数据集来自 HuggingFace 公开数据集 `matisdsp/drone-bird-detection-dataset`（799 幅、844 个框），
采用 **dHash 近似重复分组划分** 避免同源帧泄漏。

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

## 结果摘要

| 方案 | mAP@0.5 | mAP@0.5:0.95 | AP(drone) | AP(bird) |
|---|---|---|---|---|
| YOLOv8n @640（30 epoch） | 0.646 | 0.366 | 0.705 | 0.587 |
| YOLOv8s @640（30 epoch） | 0.579 | 0.319 | 0.720 | 0.438 |
| + 第二级裁剪分类器（级联） | 0.648（自研口径 +0.022） | — | 0.713 | 0.584 |

- 工作点 conf=0.25：P 0.712 / R 0.661 / F1 0.686 / 每图虚警 0.283。
- 小目标（<32² px）召回仅 0.440，大目标 0.942 —— 主要瓶颈是漏检而非虚警。
- 时序投票模块因数据中缺少连续视频，只在 2 个伪序列（16 幅）上验证，召回损失过大，作为负结果如实报告。

## 引用与原创声明

- 检测框架：[Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0）。本项目在其基础上完成了数据转换、
  分组划分、统一评测、第二级分类器与时序投票模块，并修改了训练数据管线与超参数。
- 分类器使用 torchvision ResNet18 ImageNet 预训练权重。
- 数据集：[matisdsp/drone-bird-detection-dataset](https://huggingface.co/datasets/matisdsp/drone-bird-detection-dataset)，
  标注未做人工修改。
