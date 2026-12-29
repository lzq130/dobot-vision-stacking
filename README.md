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



#使用说明

*使用前提前安装好包 requirements.txt*

## 1.手眼标定

摆放合适位置（个人数据x:261y:-81.3 z:330 RX:180 Ry:0 Rz:180）运行tool/auto_calibration.py 将机械臂按照ui界面放置标定板，点击开始自动标定，标定完成后终端输出保存，即完成

## 2.抓取任务

运行任务按照终端输出p 静止预览 | r 重连 | q 退出 | s 启动，新标定文件需要示教Z轴，可按照终端输出要求示教，也可直接用config.yaml的数据，按照终端提示不更改数据 输入即可，如Z轴小偏差可修正config.yaml的z轴补偿数据，较大的话推荐重新校准Z轴





***项目仍在优化中，如有问题请联系本人加以指正***