# camera-server

## 预先准备仓库结构

在环境已经准备好的前提下，仓库根目录至少需要是下面这样：

```text
camera-server/
├── 0-get_intrinsic.py
├── 1-handeye_capture_orbbec_charuco_e2h.py
├── 1-xarm_move_for_handeye.py
├── 2-handeye_solve_e2h_charuco.py
├── 3-capture_mask.py
├── 4-pose_server.py
├── object.txt
├── FoundationPose/
└── init_data/
    └── textured.obj
```

其中：

- `object.txt` 放在仓库根目录，内容示例：

  ```text
  target rubiks
  object_1 banana
  object_2 mug
  ```

- `FoundationPose/` 必须和 `4-pose_server.py` 同级。
- `init_data/textured.obj` 是目标物体 mesh。
- `3-capture_mask.py` 运行后会继续往 `init_data/` 里写模板文件。

---

## 最短执行顺序

先进入仓库根目录：

```bash
cd /path/to/camera-server
```

可选但常用：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
export no_proxy="localhost,127.0.0.1,::1,192.168.1.0/24,10.0.0.0/8,172.16.0.0/12"
export XARM_IP=192.168.1.196
export CALC_ID=1
```

### 1. 获取相机内参

```bash
python 0-get_intrinsic.py \
  --width 1280 --height 720 --fps 30 \
  --align disable \
  --out intrinsics_1280x720.json
```

生成：

- `intrinsics_1280x720.json`

### 2. 同时运行两个 1- 脚本采手眼数据

终端 A：控制 xArm

```bash
python3 1-xarm_move_for_handeye.py --ip "$XARM_IP" --home
```

终端 B：采图和记录数据集

```bash
python 1-handeye_capture_orbbec_charuco_e2h.py \
  --width 1280 --height 720 --fps 30 \
  --align-mode disable \
  --intrinsics-json ./intrinsics_1280x720.json \
  --xarm-ip "$XARM_IP" \
  --save-dir ./handeye_images_1280x720 \
  --dataset ./dataset_1280x720_${CALC_ID}.jsonl
```

生成：

- `handeye_images_1280x720/`
- `dataset_1280x720_${CALC_ID}.jsonl`

### 3. 计算手眼外参

```bash
python 2-handeye_solve_e2h_charuco.py \
  --dataset ./dataset_1280x720_${CALC_ID}.jsonl \
  --out ./extrinsics_1280x720_recompute_${CALC_ID}.json \
  --recompute-tct \
  --ransac-thresh-px 3.0
```

生成：

- `extrinsics_1280x720_recompute_${CALC_ID}.json`

### 4. 采模板 / mask

```bash
python 3-capture_mask.py
```

运行后在交互界面里输入，例如：

```text
target 8
```

或：

```text
name rubiks 8
```

生成到：

- `init_data/<name>_color_{k}.png`
- `init_data/<name>_mask_{k}.png`
- `init_data/<name>_depth_{k}.npy`
- `init_data/<name>_point_{k}.json`

### 5. 启动 server

```bash
POSE_EXTRINSICS_JSON=./extrinsics_1280x720_recompute_${CALC_ID}.json \
POSE_WIDTH=1280 POSE_HEIGHT=720 POSE_FPS=30 \
POSE_ALIGN_MODE=hw \
POSE_SAM_DEVICE=0 \
POSE_SERVER_GUI=1 \
POSE_HOLD_TTL_SEC=5 \
python 4-pose_server.py
```

---

## 跑通后至少应有这些关键文件

```text
camera-server/
├── intrinsics_1280x720.json
├── dataset_1280x720_1.jsonl
├── extrinsics_1280x720_recompute_1.json
├── object.txt
├── FoundationPose/
├── handeye_images_1280x720/
└── init_data/
    ├── textured.obj
    ├── rubiks_color_1.png
    ├── rubiks_mask_1.png
    └── ...
```
