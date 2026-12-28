# YOLOv8 菜品识别与 D435 相机坐标项目流程

这个项目的最终目标是：

1. 用 YOLOv8 区分识别图像中的不同菜品。
2. 用 Intel RealSense D435 的深度图计算菜相对于相机坐标系的三维坐标。
3. 在实时窗口中显示识别框、类别、置信度和 `XYZ` 坐标。

当前项目路径：

```text
/home/peng/yolov8_project/path01_vision
```

使用的 Python 环境：

```bash
conda activate admittance_env
```

## 1. 当前目录说明

```text
path01_vision
  ├── dataset
  │   └── dish
  │       ├── images
  │       │   ├── train           # 训练集图片，脚本自动生成
  │       │   └── val             # 验证集图片，脚本自动生成
  │       ├── labels
  │       │   ├── train           # 训练集标签，脚本自动生成
  │       │   └── val             # 验证集标签，脚本自动生成
  │       └── data.yaml           # YOLOv8 数据集配置,目前 3 个菜品类别
  ├── models
  │   └── best.pt                 # 训练完成后把最佳模型复制到这里
  ├── raw_d435
  │   ├── images                  # 原始采集图片，目前已有 120 张
  │   ├── labels                  # 手工标注后的 YOLO 标签放这里
  │   └── depth_npy               # 预留目录，可存深度数据
  ├── runs                        # yolov8训练生成文件
  ├── scripts
  │   ├── capture_d435_images.py  # D435 彩色图采集脚本
  │   ├── prepare_dataset.py      # 检查标注并划分训练/验证集
  │   ├── realsense_dish_pose.py  # 实时识别并输出相机坐标
  │   └── train.py                # 训练 YOLOv8 模型
  ├── classes.txt                 # 类别名称，标注工具按这个顺序使用
  └── README.md                   # 当前流程文档
```

## 2. 总体流程

完整流程按下面顺序做：

1. 确认环境可用。
2. 继续采集或检查已有图片。
3. 标注图片中的菜。
4. 用脚本检查三类菜品标注并划分训练集、验证集。
5. 训练 YOLOv8 模型。
6. 复制训练好的 `best.pt` 到 `models` 目录。
7. 连接 D435，运行实时识别和三维坐标输出。
8. 做坐标精度测试。
9. 如果效果不好，继续补采图片、补标注、重新训练。

## 3. 第一步：进入环境

打开终端，执行：

```bash
conda activate admittance_env
hash -r
export PATH="$CONDA_PREFIX/bin:$PATH"
unset PYTHONPATH
cd /home/peng/yolov8_project/path01_vision
```

检查关键依赖是否能导入：

```bash
python -c "import ultralytics, pyrealsense2, cv2; print('environment ok')"
```

如果输出：

```text
environment ok
```

说明环境基本可用。

## 4. 第二步：检查或继续采集图片

当前已有图片在：

```text
/home/peng/yolov8_project/path01_vision/raw_d435/images
```

如果要继续采集彩色图：

```bash
python scripts/capture_d435_images.py
```

按键说明：

```text
s  保存当前画面
q  退出采集
```

采集建议：

- 菜距离相机远近都要有。
- 菜在画面中间、左边、右边、靠上、靠下都要有。
- 光线强、光线弱、不同背景都要有。
- 不要所有图片都长得几乎一样，否则模型学不到稳定特征。
- 120 张可以做第一版验证，但正式使用建议继续增加到 300 张以上。

## 5. 第三步：标注图片

这是现在最重要的一步。

需要用标注工具打开：

```text
/home/peng/yolov8_project/path01_vision/raw_d435/images
```

推荐工具：

- LabelImg
- Labelme
- Roboflow

标注格式选择：

```text
YOLO
```

当前项目要区分 3 种菜，标注类别先使用下面 3 个拼音名称：

```text
hongshaorou
xihongshi_chaojidan
baochao_qingcai
```

它们对应的中文菜名是：

```text
0: hongshaorou           -> 红烧肉
1: xihongshi_chaojidan   -> 西红柿炒鸡蛋
2: baochao_qingcai       -> 爆炒青菜
```

也就是说，图片里如果是红烧肉，就用矩形框框住红烧肉，类别选 `hongshaorou`；如果是西红柿炒鸡蛋，类别选 `xihongshi_chaojidan`；如果是爆炒青菜，类别选 `baochao_qingcai`。

建议训练类别名使用拼音，不直接使用中文。原因是部分标注工具、YOLO 输出图和 OpenCV 实时显示窗口对中文字体支持不好，容易出现乱码。README 里保留中文对应关系即可。

每一张图片都应该有一个同名 `.txt` 标签文件。例如：

```text
raw_d435/images/d435_000001.png
raw_d435/labels/d435_000001.txt
```

YOLO 标签文件内容格式类似：

```text
0 0.5123 0.4875 0.2500 0.1800
```

含义是：

```text
class_id x_center y_center width height
```

这里的坐标都是归一化坐标，不是像素坐标。用标注工具保存 YOLO 格式即可，不需要手写。

如果某张图里没有菜，也可以保留一个空的同名 `.txt` 文件。但如果当前目标是简单训练第一版，建议先只保留有菜的图片。

## 6. 当前类别和以后新增菜品的方法

当前项目默认识别 3 个类别：

```text
0: hongshaorou           -> 红烧肉
1: xihongshi_chaojidan   -> 西红柿炒鸡蛋
2: baochao_qingcai       -> 爆炒青菜
```

如果以后要增加更多菜，比如：

```text
mapo_doufu       -> 麻婆豆腐
tudou_si         -> 土豆丝
gongbao_jiding   -> 宫保鸡丁
```

需要同时修改两个地方。

第一个文件：

```text
/home/peng/yolov8_project/path01_vision/classes.txt
```

示例：

```text
hongshaorou
xihongshi_chaojidan
baochao_qingcai
mapo_doufu
tudou_si
gongbao_jiding
```

第二个文件：

```text
/home/peng/yolov8_project/path01_vision/dataset/dish/data.yaml
```

示例：

```yaml
path: /home/peng/yolov8_project/path01_vision/dataset/dish
train: images/train
val: images/val
test:
nc: 6
names:
  0: hongshaorou
  1: xihongshi_chaojidan
  2: baochao_qingcai
  3: mapo_doufu
  4: tudou_si
  5: gongbao_jiding
```

注意：标注工具里的类别名称必须和 `data.yaml` 里的类别顺序一致。YOLO 标签文件里只保存数字类别 ID，所以类别顺序非常重要。

当前第一版先做这 3 类，把“能区分红烧肉、西红柿炒鸡蛋、爆炒青菜，并输出坐标”跑通。后续新增菜品时，新增类别最好追加在已有类别后面，不要随意改变旧类别顺序。

## 7. 第四步：检查标注并划分训练集

标注完成后运行：

```bash
cd /home/peng/yolov8_project/path01_vision
python scripts/prepare_dataset.py
```

如果还有图片没有对应标签，会看到类似：

```text
120 label files are missing. First missing: d435_000001.png
```

这说明还没有完成标注，或者标签文件没有放到：

```text
raw_d435/labels
```

如果标注齐全，会看到类似：

```text
Prepared 120 images: 96 train, 24 val
Dataset YAML: /home/peng/yolov8_project/path01_vision/dataset/dish/data.yaml
```

脚本会自动把数据复制到：

```text
dataset/dish/images/train
dataset/dish/images/val
dataset/dish/labels/train
dataset/dish/labels/val
```

## 8. 第五步：训练 YOLOv8

确认已经激活环境：

```bash
conda activate admittance_env
```

进入项目目录：

```bash
cd /home/peng/yolov8_project/path01_vision
```

开始训练：

```bash
python scripts/train.py
```

训练脚本会使用：

```text
dataset/dish/data.yaml
```

训练结果会保存到：

```text
runs/dish_detect
```

重点关注训练结果中的：

```text
runs/dish_detect/weights/best.pt
runs/dish_detect/weights/last.pt
```

一般使用 `best.pt`。

## 9. 第六步：复制最佳模型

训练完成后，把：

```text
/home/peng/yolov8_project/path01_vision/runs/dish_detect/weights/best.pt
```

复制到：

```text
/home/peng/yolov8_project/path01_vision/models/best.pt
```

Ubuntu 命令：

```bash
cp -f runs/dish_detect/weights/best.pt models/best.pt
```

## 10. 第七步：运行实时识别和坐标输出

连接 D435 相机。

确认环境：

```bash
conda activate admittance_env
cd /home/peng/yolov8_project/path01_vision
```

运行：

```bash
python scripts/realsense_dish_pose.py
```

如果 Ubuntu 报告 `could not initialize udev monitor`，先确认系统的 librealsense、USB udev 规则和 D435 设备访问权限，再运行 `realsense-viewer` 检查相机是否能被系统发现。

窗口中会显示：

```text
类别 置信度 XYZ=(x, y, z)m
```

例如：

```text
xihongshi_chaojidan 0.87 XYZ=(0.035, -0.012, 0.524)m
```

含义：

- `xihongshi_chaojidan`：识别类别，这里表示西红柿炒鸡蛋。
- `0.87`：YOLO 置信度。
- `X=0.035m`：目标点在相机右侧约 3.5 cm。
- `Y=-0.012m`：目标点在相机坐标系竖直方向的位置。
- `Z=0.524m`：目标点距离相机前方约 52.4 cm。

RealSense 常用相机坐标系可以理解为：

```text
X：向右
Y：向下
Z：向前，沿相机光轴
```

当前脚本的坐标点不是整个菜的完整三维中心，而是：

```text
检测框中心区域的有效深度中位数反投影得到的三维点
```

这样比只取检测框正中心一个像素更稳定，因为单个像素的深度可能有噪声或无效值。

## 11. 第八步：坐标精度测试

训练完成并能实时运行后，不要马上认为坐标准确，必须做测试。

建议测试方法：

1. 把一个明显的菜盘或替代物放在相机前方固定位置。
2. 用尺子量相机到目标的大概距离。
3. 看程序输出的 `Z` 是否接近真实距离。
4. 把目标分别放到画面左边、右边、中间，观察 `X` 是否变化合理。
5. 把目标放高一点、低一点，观察 `Y` 是否变化合理。

如果 `Z` 偏差很大，先检查：

- D435 是否正常输出深度。
- 目标是否太近或太远。
- 目标表面是否反光、透明、黑色或纹理太弱。
- 彩色和深度是否已经对齐。
- 检测框是否框住了背景。

## 12. 常见问题

### 问题 1：prepare_dataset.py 提示标签缺失

原因：

```text
raw_d435/images 里有图片，但 raw_d435/labels 里没有同名 .txt
```

解决：

继续标注，确保每张图片都有对应标签。

### 问题 2：训练时报 data.yaml 路径错误

检查文件：

```text
dataset/dish/data.yaml
```

里面的 `path` 应该是：

```yaml
path: /home/peng/yolov8_project/path01_vision/dataset/dish
```

### 问题 3：实时脚本提示找不到模型

说明这里没有模型：

```text
models/best.pt
```

先完成训练，并执行：

```bash
cp -f runs/dish_detect/weights/best.pt models/best.pt
```

### 问题 4：能识别，但是没有 XYZ 坐标

可能原因：

- 深度图中对应区域没有有效深度。
- 目标太近或太远。
- D435 没有正常打开深度流。
- 检测框中心区域落在背景或盘子边缘。

可以调整相机距离、光照和目标摆放位置再试。

### 问题 5：模型识别不稳定

可能原因：

- 图片数量太少。
- 标注框不一致。
- 采集场景太单一。
- 菜的外观变化大。
- 背景干扰太强。

解决方式：

- 增加图片数量。
- 补充不同角度、距离、光照、背景。
- 标注时尽量框住完整目标，标准保持一致。
- 重新运行 `prepare_dataset.py` 和 `train.py`。

## 13. 每次重新训练的固定流程

以后每次新增图片和标注后，都按这个流程重新来：

```bash
conda activate admittance_env
cd /home/peng/yolov8_project/path01_vision
python scripts/prepare_dataset.py
python scripts/train.py
cp -f runs/dish_detect/weights/best.pt models/best.pt
python scripts/realsense_dish_pose.py
```

## 14. 当前最应该做什么

现在最应该做的是：

```text
标注 raw_d435/images 里的 120 张图片
```

标注完成前，不建议急着训练。因为 YOLOv8 训练必须依赖图片对应的 `.txt` 标签文件。

第一版建议目标：

1. 先识别 `hongshaorou`、`xihongshi_chaojidan`、`baochao_qingcai` 这 3 个类别。
2. 训练出 `best.pt`。
3. 让实时脚本能稳定框出菜。
4. 让窗口能显示合理的 `XYZ` 坐标。
5. 等这 3 类稳定后，再追加更多菜名类别。
