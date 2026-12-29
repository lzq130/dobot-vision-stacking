from vision.coordinate import require


def suction(robot, on):
    cfg = robot.cfg
    level = cfg["active"] if on else 1 - cfg["active"]
    robot.queued(f"ToolDO({cfg['output']},{level})", timeout=4)
    # 回读仅确认输出端子，不能作为真空或抓取凭证。
    require(robot.output() == on, "末端输出回读不一致")
    robot.delay(cfg["suction_s"] if on else cfg["release_s"])
