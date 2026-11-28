# 课程资料

来源：课程平台发布的项目公告（Project Announcement）和 Track 1 资料包（`track1_details.zip`）。

| 文件 | 内容 |
|---|---|
| [`project_announcement.pdf`](project_announcement.pdf) | 项目公告：两个 track、里程碑和分值、中期报告 / 课堂展示 / 期末报告要求、Track 1 任务与评分、提交方式 |
| [`track1_realworld_details.pdf`](track1_realworld_details.pdf) | Track 1 真机细节：场景尺寸、三个任务、相机参数、控制模式、评测接口、评测主机、数据集 |
| [`midterm_requirements_screenshot.png`](midterm_requirements_screenshot.png) | 课程平台上中期报告要求的截图 |
| [`track1_reference_scripts/`](track1_reference_scripts/) | 助教提供的参考脚本、SO-101 URDF 和网格、相机标定数据、示例图像 |

要求的中文摘要和核对清单见 [`../CHECKLIST.md`](../CHECKLIST.md)。

## 与原件的差异

- `project_announcement.pdf` 屏蔽了两处，用灰色 `[redacted]` 框标出：
  - 第 1 页：组队报名表（腾讯文档）链接。
  - 第 5 页：助教姓名和邮箱。

  这两处的文字和超链接都已从 PDF 中删除，其余内容未改动。需要联系助教时请用课程平台或原件。
- 其他文件与原件相同。

## 参考脚本速览

| 脚本 | 作用 |
|---|---|
| `scripts/robot.py` | 在 SAPIEN 里加载 SO-101 URDF，并把腕部相机挂到 `camera_link` 上 |
| `scripts/front_camera.py` | 前置相机仿真示例 |
| `scripts/calibration.py` | 用棋盘格图像估计相机内参 |
| `scripts/undistort.py`、`scripts/distort.py` | 给真实图像去畸变；给仿真图像加上真实相机的畸变 |
| `scripts/dummy_eval.py` | 评测接口示例（`get_action` / `reset`）和观测、动作空间定义 |

依赖见 `track1_reference_scripts/requirements.txt`：sapien、mplib、tyro、numpy、opencv-python、Pillow、gymnasium。
