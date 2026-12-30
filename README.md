# 基于越疆dobot Magician E6机械臂和D435i深度相机所开发的自动手眼标定并物块抓取项目

*联系人：lzq*  

*联系方式：qq:2935244458*

# 项目目录

```text
主目录/
├── auto_stack.py             抓取叠放主程序
├── tool/
│   └── auto_calibration.py   自动手眼标定程序
│
├── vision/
├── calibration/
├── coordinate.py
├── planner.py
├── stacking.py
│
├── camera/
├── robot/
│
├── config.yaml
├── utils.py
├── data/
│   └── xy/
│       ├── results/          合格运行文件
│       └── reports/          本轮采集和验证证据
├── logs/
│   ├── grab.log
│   └── calibration.log
├── tests/
├── requirements.txt
├── README.md
```

项目只要采用分层解耦设计，分为三层：

​	驱动层：camera/  ，robot/ ，用于驱动相机和机械臂

​	算法层：vision/  ，calibration/  ，用于视觉算法和路径规划

​	应用层:auto_stack.py 抓取叠放任务，tool/auto_calibration.py 自动标定工具

config.yaml为配置文件，一般不用改。



# 使用说明

*使用前提前安装好包 requirements.txt*

## 1.手眼标定

摆放合适位置（个人数据x:261y:-81.3 z:330 RX:180 Ry:0 Rz:180）运行tool/auto_calibration.py 将机械臂按照ui界面放置标定板，点击开始自动标定，标定完成后终端输出保存，即完成

## 2.抓取任务

运行 `auto_stack.py`，点击图像窗按键。`p` 静止预览，`r` 重连，`q` 退出，`s` 启动搬运，`Esc` 请求停止。同一相机更新 XY 标定或调整速度、净空、提升高度、吸放等待时间后，重启即沿用 `config.yaml` 中有效的接触 Z、补偿和半径。需要重记 Z 时按 `c` 再按 `y`，补偿归零。

首次连接和按 `o` 时，程序会先核对接触 Z 和原点高度，记录失败保留旧原点。按 `h` 核对起点和原点，保持静止，确认空载和整条路线净空后再按 `y`。若起点发生变化，请重新按 `h` 核对。搬运和回原点都会触发真实运动。详见[使用说明](使用说明.md)。





***项目仍在优化中，如有问题请联系本人加以指正***
